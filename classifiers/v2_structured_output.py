r"""
Variant 2: Structured Output Classification

Applies classifier-recommendations.md §4:
  - Replaces tool calling with a JSON schema enum (structured output)
  - Eliminates all 4 tool definitions from the classify prompt (~200 tokens saved)
  - CFG-enforced enum — the model can only output one of the 4 action values
  - System prompt must explain action semantics (since tool descriptions are gone)

Expected impact: ~60% token reduction on classify calls (~330 → ~100–130 tokens).
Trade-off: less extensible — adding a new action requires editing both the enum and prompt.

Requires Responses API (structured output uses `text.format`).
Chat Completions API uses a different `response_format` parameter — not implemented here.

Run standalone:
  python -m variants.v2_structured_output --model gpt-5 "Write me a sales pitch"

Via test harness:
  python test_sales_rep_agent.py --variant v2_structured_output
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sales_rep_agent import AgentConfig, AgentRunner, _State, RunResult, print_run_stats

# ── Classification Schema ────────────────────────────────────────────────────
# Strict JSON schema with enum — model can ONLY output one of these values.

_CLASSIFICATION_SCHEMA = {
    "type": "json_schema",
    "name": "classification",
    "schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "get_sales_statistics",
                    "get_quarter_data",
                    "compare_quarters",
                    "deep_analysis",
                ],
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    },
    "strict": True,
}

# System prompt must describe when to use each action (since tool descriptions
# are no longer in the prompt). Kept as concise as possible.
_CLASSIFY_SYSTEM_PROMPT = (
    "Classify the user request into exactly one action.\n"
    "- get_sales_statistics: percentile, summary, or trend queries\n"
    "- get_quarter_data: data for a specific quarter\n"
    "- compare_quarters: compare two quarters\n"
    "- deep_analysis: complex reasoning, strategy, creative writing, or anything else"
)


# ── Variant Runner ───────────────────────────────────────────────────────────

class StructuredOutputRunner(AgentRunner):
    """V2: Structured output enum — no tool definitions in classify call."""

    VARIANT = "v2_structured_output"

    def _analyze_request(self, state: _State) -> _State:
        """Classify via structured JSON output instead of tool calling."""
        self._log_app(f"NODE analyze_request [v2_structured_output]: iteration={state['iterations']}")

        if self.config.api != "responses":
            state["action"] = "error"
            state["result"] = "V2 structured output variant requires --api responses (not chat)."
            self._log_app("  -> error: requires Responses API")
            return state

        if not state["user_input"] or len(state["user_input"].strip()) < 3:
            state["action"] = "error"
            state["result"] = "Input too short. Ask a question about sales data."
            self._log_app("  -> action=error (input too short)")
            return state

        response = self._call_llm(
            purpose="classify",
            model=self.config.classify_model,
            input=[
                {"role": "system", "content": _CLASSIFY_SYSTEM_PROMPT},
                {"role": "user", "content": state["user_input"]},
            ],
            text={"format": _CLASSIFICATION_SCHEMA},
            # Must leave room for:
            #   - Hidden reasoning tokens (gpt-5-mini exhausts 50-token budgets silently)
            #   - Actual JSON output: {"action":"calculate_percentiles"} = ~15 tokens
            #   Total: set to 150 to avoid status=incomplete on hidden reasoning usage
            max_output_tokens=150,
            reasoning={"effort": "low"},
        )

        # Parse the JSON response — model output is enforced to match the schema
        raw_text = self._extract_text(response)
        try:
            parsed = json.loads(raw_text)
            action = parsed.get("action", "deep_analysis")
        except (json.JSONDecodeError, TypeError):
            action = "deep_analysis"
            self._log_app(f"  WARNING: failed to parse JSON '{raw_text}', falling back to deep_analysis")

        valid_actions = {"get_sales_statistics", "get_quarter_data", "compare_quarters", "deep_analysis"}
        if action not in valid_actions:
            self._log_app(f"  WARNING: unknown action '{action}', falling back to deep_analysis")
            action = "deep_analysis"

        state["action"] = action
        self._log_app(f"  Classified as: {action} (raw: {raw_text})")
        self._log_app(f"  -> action={state['action']}")
        return state


def build_agent(config: AgentConfig) -> StructuredOutputRunner:
    """Create a V2 variant agent runner."""
    return StructuredOutputRunner(config)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import argparse

    from sales_rep_agent import DEFAULT_ENDPOINT

    parser = argparse.ArgumentParser(description="V2: Structured Output Classifier")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--model", default="gpt-5")
    parser.add_argument("--classify-model", default="gpt-4.1-mini")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--endpoint", default=os.getenv("AZURE_AI_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("user_input", nargs="?",
                        default="Show me the percentiles for sales performance")
    args = parser.parse_args()

    config = AgentConfig(
        model=args.model, classify_model=args.classify_model,
        api="responses",  # V2 requires Responses API
        endpoint=args.endpoint,
        debug=args.debug, stream=args.stream,
    )

    print(f"[V2 Structured Output]  model={config.model}  classify={config.classify_model}")
    agent = build_agent(config)
    try:
        results: list[RunResult] = []
        for i in range(max(1, args.runs)):
            r = agent.run_once(args.user_input, i)
            results.append(r)
            if r.error:
                print(f"  \u2717 {r.error}")
            elif args.runs == 1:
                print(f"Result: {r.output}")
            else:
                tok = sum(m.total_tokens for m in r.call_metrics)
                print(f"  \u2713 {r.elapsed_s}s  {tok} tokens")
        if args.runs > 1:
            print_run_stats(results)
    finally:
        agent.close()
