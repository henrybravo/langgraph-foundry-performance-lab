r"""
Variant 3: Confidence-Based Routing

Applies classifier-recommendations.md §5:
  - Single "classify" tool with two parameters: action (enum) + confidence (0.0–1.0)
  - Falls back to deep_analysis when confidence < CONFIDENCE_THRESHOLD
  - Prevents misroutes on ambiguous queries by letting the model express uncertainty

Expected impact: slightly more output tokens (~30–40 for argument JSON vs ~15 for
a bare function call), but improved routing accuracy on edge cases. The confidence
score provides an observable signal for monitoring and debugging in production.

Run standalone:
  python -m variants.v3_confidence_routing --model gpt-5 "Write me a sales pitch"

Via test harness:
  python test_sales_rep_agent.py --variant v3_confidence_routing
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sales_rep_agent import AgentConfig, AgentRunner, _State, RunResult, print_run_stats

# ── Configuration ────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.7

# Single classify tool — model picks action + confidence in one call
_CLASSIFY_TOOL = {
    "type": "function",
    "name": "classify",
    "description": "Route the user request to the best action.",
    "parameters": {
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
                "description": "The action that best matches the request.",
            },
            "confidence": {
                "type": "number",
                "description": "Confidence in the choice, 0.0 to 1.0.",
            },
        },
        "required": ["action", "confidence"],
        "additionalProperties": False,
    },
    "strict": True,
}


# ── Variant Runner ───────────────────────────────────────────────────────────

class ConfidenceRoutingRunner(AgentRunner):
    """V3: Single classify tool with confidence score for fallback routing."""

    VARIANT = "v3_confidence_routing"

    def _tools_for_api(self) -> list[dict]:
        """Return the single classify tool (not the 4 separate tools)."""
        if self.config.api == "chat":
            return [{"type": "function", "function": {
                "name": _CLASSIFY_TOOL["name"],
                "description": _CLASSIFY_TOOL["description"],
                "parameters": _CLASSIFY_TOOL["parameters"],
            }}]
        return [_CLASSIFY_TOOL]

    def _analyze_request(self, state: _State) -> _State:
        """Classify via single tool with action + confidence; fallback on low confidence."""
        self._log_app(f"NODE analyze_request [v3_confidence]: iteration={state['iterations']}")

        if not state["user_input"] or len(state["user_input"].strip()) < 3:
            state["action"] = "error"
            state["result"] = "Input too short. Ask a question about sales data."
            self._log_app("  -> action=error (input too short)")
            return state

        response = self._call_llm(
            purpose="classify",
            model=self.config.classify_model,
            input=[
                # Must describe each action — without this, the model pattern-matches
                # on keywords instead of semantics (e.g. "sales pitch" → summarize_sales).
                # Confidence gate only catches ambiguous queries, not confident misroutes.
                {"role": "system", "content": (
                    "You are a request router. Select the best action with your confidence (0.0–1.0).\n"
                    "- get_sales_statistics: percentile, summary, or trend queries\n"
                    "- get_quarter_data: data for a specific quarter\n"
                    "- compare_quarters: compare two quarters\n"
                    "- deep_analysis: complex reasoning, strategy, creative writing "
                    "(pitches, forecasts, narratives), or anything beyond simple data lookups"
                )},
                {"role": "user", "content": state["user_input"]},
            ],
            tools=self._tools_for_api(),
            tool_choice="required",
            parallel_tool_calls=False,
            reasoning={"effort": "low"},
            # gpt-4.1-mini is non-reasoning: no reasoning block overhead.
            # Args JSON {"action":"...","confidence":0.95} ≈ 20 tokens. 100 is ample.
            max_output_tokens=100,
        )

        tool_calls = self._extract_tool_calls(response)
        action = "deep_analysis"
        confidence = 0.0

        if tool_calls:
            raw_args = tool_calls[0].get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                action = args.get("action", "deep_analysis")
                confidence = float(args.get("confidence", 0.0))
            except (json.JSONDecodeError, TypeError, ValueError):
                self._log_app(f"  WARNING: failed to parse arguments '{raw_args}'")

        # Confidence gate — fall back to deep_analysis for uncertain routes
        if confidence < CONFIDENCE_THRESHOLD:
            self._log_app(
                f"  Low confidence ({confidence:.2f} < {CONFIDENCE_THRESHOLD}) "
                f"for '{action}' — falling back to deep_analysis"
            )
            action = "deep_analysis"

        valid_actions = {"get_sales_statistics", "get_quarter_data", "compare_quarters", "deep_analysis"}
        if action not in valid_actions:
            self._log_app(f"  WARNING: unknown action '{action}', falling back to deep_analysis")
            action = "deep_analysis"

        state["action"] = action
        self._log_app(f"  Classified as: {action} (confidence={confidence:.2f})")
        self._log_app(f"  -> action={state['action']}")
        return state


def build_agent(config: AgentConfig) -> ConfidenceRoutingRunner:
    """Create a V3 variant agent runner."""
    return ConfidenceRoutingRunner(config)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import argparse

    from sales_rep_agent import DEFAULT_ENDPOINT

    parser = argparse.ArgumentParser(description="V3: Confidence-Based Routing Classifier")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--api", choices=["responses", "chat"], default="responses")
    parser.add_argument("--model", default="gpt-5")
    parser.add_argument("--classify-model", default="gpt-4.1-mini")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--endpoint", default=os.getenv("AZURE_AI_ENDPOINT", DEFAULT_ENDPOINT))
    parser.add_argument("user_input", nargs="?",
                        default="Show me the percentiles for sales performance")
    args = parser.parse_args()

    config = AgentConfig(
        model=args.model, classify_model=args.classify_model,
        api=args.api, endpoint=args.endpoint,
        debug=args.debug, stream=args.stream,
    )

    print(f"[V3 Confidence Routing]  model={config.model}  classify={config.classify_model}  "
          f"threshold={CONFIDENCE_THRESHOLD}")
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
