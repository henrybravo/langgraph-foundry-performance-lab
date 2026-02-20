r"""
Variant 1: Optimized Tool Calling

Applies classifier-recommendations.md §1–3:
  1. Minimal system prompt — no redundant tool-description echo
  2. Shorter tool descriptions — tighter wording, same semantics
  3. max_output_tokens lowered from 200 → 50

Expected impact: ~25% token reduction on classify calls (~330 → ~240–250 tokens)
while preserving the extensible tool-calling architecture.

Run standalone:
  python -m variants.v1_optimized_tool_calling --model gpt-5 "Show me sales trends"

Via test harness:
  python test_sales_rep_agent.py --variant v1_optimized_tool_calling
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sales_rep_agent import AgentConfig, AgentRunner, _State, RunResult, print_run_stats

# ── Shortened tool descriptions ──────────────────────────────────────────────
# Same tool names so routing + execution are unchanged; only descriptions differ.

_TOOL_DEFINITIONS_V1 = [
    {
        "type": "function",
        "name": "get_sales_statistics",
        "description": "Return percentiles, summary, or trend of sales data",
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "enum": ["percentiles", "summary", "trend"],
                    "description": "The statistic to compute",
                },
            },
            "required": ["metric"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_quarter_data",
        "description": "Get sales for a specific quarter",
        "parameters": {
            "type": "object",
            "properties": {
                "quarter": {
                    "type": "integer",
                    "description": "Quarter number (1–10)",
                },
            },
            "required": ["quarter"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "compare_quarters",
        "description": "Compare sales between two quarters",
        "parameters": {
            "type": "object",
            "properties": {
                "from_quarter": {
                    "type": "integer",
                    "description": "Starting quarter (1–10)",
                },
                "to_quarter": {
                    "type": "integer",
                    "description": "Ending quarter (1–10)",
                },
            },
            "required": ["from_quarter", "to_quarter"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "deep_analysis",
        "description": "Complex reasoning, strategy, or anything beyond simple data lookups",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
]


# ── Variant Runner ───────────────────────────────────────────────────────────

class OptimizedToolCallingRunner(AgentRunner):
    """V1: Trimmed system prompt + shorter descriptions + lower max_output_tokens."""

    VARIANT = "v1_optimized_tool_calling"

    def _tools_for_api(self) -> list[dict]:
        """Return shortened tool definitions instead of the baseline ones."""
        if self.config.api == "chat":
            return [
                {"type": "function", "function": {
                    "name": t["name"], "description": t["description"],
                    "parameters": t["parameters"],
                }}
                for t in _TOOL_DEFINITIONS_V1
            ]
        return _TOOL_DEFINITIONS_V1

    def _analyze_request(self, state: _State) -> _State:
        """Classify via tool calling — minimal prompt, short descriptions, tight budget."""
        self._log_app(f"NODE analyze_request [v1_optimized]: iteration={state['iterations']}")

        if not state["user_input"] or len(state["user_input"].strip()) < 3:
            state["action"] = "error"
            state["result"] = "Input too short. Ask a question about sales data."
            self._log_app("  -> action=error (input too short)")
            return state

        response = self._call_llm(
            purpose="classify",
            model=self.config.classify_model,
            input=[
                # §1: Minimal system prompt — tool descriptions carry the semantics
                {"role": "system", "content": "You are a request router. Select exactly one tool."},
                {"role": "user", "content": state["user_input"]},
            ],
            tools=self._tools_for_api(),       # §2: shorter descriptions
            tool_choice="required",
            parallel_tool_calls=False,
            reasoning={"effort": "low"},
            # §3: Lower than baseline (200) but must leave room for:
            #   - Reasoning block overhead: ~9 tokens (always emitted by Responses API)
            #   - Function call object (call_id, id, name, arguments, type): ~40-50 tokens
            #   Total minimum needed: ~50-60 → use 150 for safety
            max_output_tokens=150,
        )

        tool_calls = self._extract_tool_calls(response)
        if tool_calls:
            state["action"] = tool_calls[0]["name"]
            self._log_app(f"  Tool selected: {tool_calls[0]['name']}")
        else:
            state["action"] = "deep_analysis"
            self._log_app("  No tool call, falling back to deep_analysis")

        self._log_app(f"  -> action={state['action']}")
        return state


def build_agent(config: AgentConfig) -> OptimizedToolCallingRunner:
    """Create a V1 variant agent runner."""
    return OptimizedToolCallingRunner(config)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import argparse

    from sales_rep_agent import DEFAULT_ENDPOINT

    parser = argparse.ArgumentParser(description="V1: Optimized Tool Calling Classifier")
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

    print(f"[V1 Optimized Tool Calling]  model={config.model}  classify={config.classify_model}")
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
