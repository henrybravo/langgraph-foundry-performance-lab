r"""
Sales Rep Agent — Performance Lab

A LangGraph agent with native tool calling, two-model routing, and per-call
instrumentation for benchmarking Azure AI Foundry model latency and token usage.
Supports both Azure OpenAI Responses API and Chat Completions API.

Importable as a library:
    from sales_rep_agent import AgentConfig, build_agent
    agent = build_agent(AgentConfig(model="gpt-4.1", api_key="..."))
    result = agent.run_once("What is the sales summary?")

Or run as a CLI:
    python sales_rep_agent.py --model gpt-5 "What is the sales trend?"
    python sales_rep_agent.py --api chat --model Phi-4 "Show me the sales summary"
    python sales_rep_agent.py --runs 10 --stream "What is the sales summary?"

See README.md for full usage documentation.
"""
import os
import json
import time
import argparse
import traceback
from datetime import datetime
from dataclasses import dataclass
from typing import TypedDict
from dotenv import load_dotenv
from openai import OpenAI, APIError
from langgraph.graph import StateGraph, END
import numpy as np

load_dotenv()

from config import (
    TOOL_DEFINITIONS, LOCAL_TOOLS, TOOL_FUNCTIONS,
    build_deep_analysis_context,
)

# ─── Constants ────────────────────────────────────────────────────────────────

DEFAULT_ENDPOINT = "https://<your-resource>.services.ai.azure.com/"

_TTFT_EVENT_TYPES = frozenset({
    "response.output_text.delta",
    "response.function_call_arguments.delta",
    "response.output_item.added",
})

# Models that support the `reasoning` parameter (o-series and gpt-5 family).
_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5")

# Statuses that indicate a successful completion across both API surfaces.
# Responses API: "completed"
# Chat Completions API: "stop" (text), "tool_calls" (function call selected)
_OK_STATUSES = frozenset({"completed", "stop", "tool_calls"})

# ─── Data Classes (importable) ───────────────────────────────────────────────


@dataclass
class CallMetrics:
    purpose: str
    model: str
    elapsed_s: float
    ttft_s: float | None
    status: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    total_tokens: int


@dataclass
class RunResult:
    run_idx: int
    output: str
    elapsed_s: float
    call_metrics: list[CallMetrics]
    error: str | None = None


@dataclass
class AgentConfig:
    """Configuration for an agent runner. All fields have sensible defaults."""
    model: str = "gpt-5"
    classify_model: str = "gpt-4.1-mini"
    api: str = "responses"       # "responses" or "chat"
    endpoint: str = ""
    api_key: str = ""
    debug: bool = False
    stream: bool = False
    max_iterations: int = 1

    def __post_init__(self):
        self.max_iterations = max(1, min(self.max_iterations, 3))
        if self.api not in ("responses", "chat"):
            raise ValueError(f"Invalid api={self.api!r}. Choose 'responses' or 'chat'.")
        if not self.model.strip():
            raise ValueError("model must not be empty.")
        if not self.classify_model.strip():
            raise ValueError("classify_model must not be empty.")
        if not self.endpoint:
            self.endpoint = os.getenv("AZURE_AI_ENDPOINT", DEFAULT_ENDPOINT)
        if not self.endpoint.endswith("/"):
            self.endpoint += "/"
        if "<" in self.endpoint and ">" in self.endpoint:
            raise ValueError(
                f"Endpoint looks like a placeholder: {self.endpoint!r}\n"
                "Set AZURE_AI_ENDPOINT in your .env or pass endpoint= explicitly."
            )
        if not self.api_key:
            self.api_key = os.getenv("AZURE_AI_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        if self.classify_model == self.model:
            print(
                f"WARNING: classify_model and model are both {self.model!r}. "
                "You get no routing cost benefit when both models are identical."
            )


# ─── Agent State ──────────────────────────────────────────────────────────────

class _State(TypedDict):
    user_input: str
    action: str
    tool_args: dict
    result: str
    response: str
    iterations: int


# ─── Agent Runner ─────────────────────────────────────────────────────────────

class AgentRunner:
    """Encapsulates the LangGraph agent, OpenAI client, and instrumentation.

    Create via build_agent(config) or directly: AgentRunner(AgentConfig(...)).
    Call run_once(question) to execute one agent invocation.
    Call close() when done (or use as a context manager).
    """

    def __init__(self, config: AgentConfig):
        if not config.api_key:
            raise SystemExit("Missing API key. Set AZURE_AI_API_KEY or OPENAI_API_KEY.")
        self.config = config
        self.client = OpenAI(
            base_url=f"{config.endpoint}openai/v1/",
            api_key=config.api_key,
        )
        self._run_call_metrics: list[CallMetrics] = []
        self._warned_reasoning_classify: bool = False
        self._debug_json_fh = None
        self._debug_app_fh = None
        self._app = self._build_graph()
        if config.debug:
            self._setup_logging()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ─── Debug Logging ────────────────────────────────────────────────────

    def _setup_logging(self):
        logs_dir = "logs"
        os.makedirs(logs_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H-%M-%S")
        cfg = self.config
        json_path = os.path.join(logs_dir, f"agent-{cfg.classify_model}-{cfg.model}-{ts}.jsonl")
        log_path = os.path.join(logs_dir, f"agent-{cfg.classify_model}-{cfg.model}-{ts}.log")
        print(f"Debug mode enabled.")
        print(f"  API stream log : {json_path}")
        print(f"  Application log: {log_path}")
        self._debug_json_fh = open(json_path, "w", encoding="utf-8")
        self._debug_app_fh = open(log_path, "w", encoding="utf-8")
        for line in [
            f"=== Sales Rep Agent started ===",
            f"Reason model: {cfg.model}",
            f"Classify model: {cfg.classify_model}",
            f"API: {cfg.api}",
            f"Endpoint: {cfg.endpoint}",
            f"Stream: {cfg.stream}",
        ]:
            self._debug_app_fh.write(f"[{datetime.now().isoformat()}] {line}\n")
        self._debug_app_fh.flush()

    def _log_api(self, payload: str) -> None:
        if self._debug_json_fh:
            self._debug_json_fh.write(payload + "\n")
            self._debug_json_fh.flush()

    def _log_app(self, message: str) -> None:
        if self._debug_app_fh:
            self._debug_app_fh.write(f"[{datetime.now().isoformat()}] {message}\n")
            self._debug_app_fh.flush()

    # ─── LLM Call Wrapper ─────────────────────────────────────────────────

    def _call_llm(self, *, purpose: str, **kwargs):
        """Unified LLM call with timing, token extraction, and error handling."""
        model = kwargs.get("model", "")
        if "reasoning" in kwargs and not any(model.startswith(p) for p in _REASONING_MODEL_PREFIXES):
            kwargs.pop("reasoning")
            self._log_app(f"  NOTE: stripped 'reasoning' param (model={model} is not a reasoning model)")

        if purpose == "classify" and any(model.startswith(p) for p in _REASONING_MODEL_PREFIXES):
            if not self._warned_reasoning_classify:
                self._warned_reasoning_classify = True
                self._log_app(
                    f"  ADVISORY: classify_model={model!r} is a reasoning model — reasoning overhead "
                    "adds ~150 extra output tokens per classify call. "
                    "Consider gpt-4.1-mini or gpt-4.1-nano for classification."
                )

        start = time.perf_counter()
        ttft = None

        try:
            if self.config.api == "chat":
                response = self._call_chat(purpose, start, kwargs)
            else:
                response, ttft = self._call_responses(purpose, start, kwargs)
        except APIError as e:
            elapsed = time.perf_counter() - start
            self._log_app(f"  LLM ERROR [{purpose}]: {type(e).__name__}: {e} ({elapsed:.3f}s)")
            raise

        elapsed = time.perf_counter() - start
        in_tok, out_tok, reason_tok, cached_tok, total_tok, had_usage = self._extract_usage(response)
        if not had_usage:
            self._log_app(f"  WARNING: API returned no usage data for [{purpose}] — token metrics will be 0")

        metrics = CallMetrics(
            purpose=purpose,
            model=self._extract_model(response),
            elapsed_s=round(elapsed, 3),
            ttft_s=round(ttft, 3) if ttft is not None else None,
            status=self._extract_status(response),
            input_tokens=in_tok, output_tokens=out_tok,
            reasoning_tokens=reason_tok, cached_tokens=cached_tok,
            total_tokens=total_tok,
        )
        self._run_call_metrics.append(metrics)

        ttft_str = f" ttft={metrics.ttft_s}s" if metrics.ttft_s is not None else ""
        self._log_app(
            f"  METRICS [{purpose}]: model={metrics.model} elapsed={metrics.elapsed_s}s{ttft_str} "
            f"tokens={{in={in_tok}, out={out_tok}, reasoning={reason_tok}, "
            f"cached={cached_tok}, total={total_tok}}} status={metrics.status}"
        )
        self._log_api(json.dumps(json.loads(response.model_dump_json()), separators=(',', ':')))
        return response

    def _call_responses(self, purpose, start, kwargs):
        """Call the Responses API (Azure OpenAI GPT models)."""
        ttft = None
        if self.config.stream:
            event_stream = self.client.responses.create(**kwargs, stream=True)
            response = None
            for event in event_stream:
                etype = getattr(event, "type", None)
                if ttft is None and etype in _TTFT_EVENT_TYPES:
                    ttft = time.perf_counter() - start
                if etype == "response.completed":
                    response = getattr(event, "response", None)
            if response is None:
                raise RuntimeError(f"Stream [{purpose}] ended without response.completed event")
        else:
            response = self.client.responses.create(**kwargs)
        return response, ttft

    def _call_chat(self, purpose, start, kwargs):
        """Call the Chat Completions API (works with all Azure AI Foundry models)."""
        messages = kwargs.pop("input", kwargs.pop("messages", []))
        max_tokens = kwargs.pop("max_output_tokens", None)
        kwargs.pop("reasoning", None)
        kwargs.pop("parallel_tool_calls", None)

        tool_choice = kwargs.pop("tool_choice", None)
        if tool_choice == "required":
            tool_choice = "auto"

        chat_kwargs = {k: v for k, v in kwargs.items() if k in {
            "model", "tools", "temperature", "top_p", "stop", "seed",
        }}
        chat_kwargs["messages"] = messages
        if max_tokens:
            chat_kwargs["max_tokens"] = max_tokens
        if tool_choice and kwargs.get("tools"):
            chat_kwargs["tool_choice"] = tool_choice

        # Chat Completions doesn't provide full token usage in streaming mode,
        # so we always use the non-streaming path for reliable metrics.
        response = self.client.chat.completions.create(**chat_kwargs)
        return response

    # ─── Response Extraction (static — work with both API surfaces) ───────

    @staticmethod
    def _extract_usage(response):
        usage = getattr(response, "usage", None)
        if not usage:
            return 0, 0, 0, 0, 0, False
        in_tok = getattr(usage, "input_tokens", 0) or getattr(usage, "prompt_tokens", 0) or 0
        out_tok = getattr(usage, "output_tokens", 0) or getattr(usage, "completion_tokens", 0) or 0
        total_tok = getattr(usage, "total_tokens", 0) or (in_tok + out_tok)
        reason_tok = 0
        cached_tok = 0
        for attr in ("output_tokens_details", "completion_tokens_details"):
            details = getattr(usage, attr, None)
            if details and hasattr(details, "reasoning_tokens"):
                reason_tok = details.reasoning_tokens or 0
        for attr in ("input_tokens_details", "prompt_tokens_details"):
            details = getattr(usage, attr, None)
            if details and hasattr(details, "cached_tokens"):
                cached_tok = details.cached_tokens or 0
        return in_tok, out_tok, reason_tok, cached_tok, total_tok, True

    @staticmethod
    def _extract_model(response) -> str:
        return getattr(response, "model", "unknown")

    @staticmethod
    def _extract_status(response) -> str:
        status = getattr(response, "status", None)
        if status:
            return status
        choices = getattr(response, "choices", [])
        if choices:
            return getattr(choices[0], "finish_reason", "unknown")
        return "unknown"

    @staticmethod
    def _extract_tool_calls(response) -> list[dict]:
        output = getattr(response, "output", None)
        if output:
            return [
                {"name": block.name, "arguments": getattr(block, "arguments", "")}
                for block in output if getattr(block, "type", None) == "function_call"
            ]
        choices = getattr(response, "choices", [])
        if choices:
            msg = getattr(choices[0], "message", None)
            tc = getattr(msg, "tool_calls", None) if msg else None
            if tc:
                return [
                    {"name": call.function.name, "arguments": call.function.arguments}
                    for call in tc
                ]
        return []

    @staticmethod
    def _extract_text(response) -> str:
        text = getattr(response, "output_text", None)
        if text is not None:
            return text.strip()
        choices = getattr(response, "choices", [])
        if choices:
            msg = getattr(choices[0], "message", None)
            content = getattr(msg, "content", None) if msg else None
            if content:
                return content.strip()
        return ""

    # ─── Tool Formatting ──────────────────────────────────────────────────

    def _tools_for_api(self) -> list[dict]:
        if self.config.api == "chat":
            return [
                {"type": "function", "function": {
                    "name": t["name"], "description": t["description"],
                    "parameters": t["parameters"],
                }}
                for t in TOOL_DEFINITIONS
            ]
        return TOOL_DEFINITIONS

    # ─── Graph Nodes ──────────────────────────────────────────────────────

    def _analyze_request(self, state: _State) -> _State:
        """Classify the user's request via native tool calling."""
        self._log_app(f"NODE analyze_request: iteration={state['iterations']}")

        if not state["user_input"] or len(state["user_input"].strip()) < 3:
            state["action"] = "error"
            state["result"] = "Input too short. Ask a question about sales data."
            self._log_app(f"  -> action=error (input too short)")
            return state

        if len(state["user_input"]) > 4_000:
            self._log_app(
                f"  WARNING: input is {len(state['user_input'])} chars — "
                "large classify prompt may inflate costs"
            )

        response = self._call_llm(
            purpose="classify",
            model=self.config.classify_model,
            input=[
                {"role": "system", "content": (
                    "You are a sales data router. You have 10 quarters of sales data and tools.\n"
                    "Select exactly ONE tool for the user's request. Extract any parameters from the query."
                )},
                {"role": "user", "content": state["user_input"]}
            ],
            tools=self._tools_for_api(),
            tool_choice="required",
            parallel_tool_calls=False,
            reasoning={"effort": "low"},
            max_output_tokens=200,
        )

        status = self._extract_status(response)
        if status not in _OK_STATUSES:
            self._log_app(f"  WARNING: classify response incomplete (status={status})")

        tool_calls = self._extract_tool_calls(response)
        if len(tool_calls) > 1:
            self._log_app(f"  WARNING: {len(tool_calls)} tool calls, using first. All: {[tc['name'] for tc in tool_calls]}")

        if tool_calls:
            state["action"] = tool_calls[0]["name"]
            raw_args = tool_calls[0].get("arguments", "{}")
            try:
                state["tool_args"] = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (json.JSONDecodeError, TypeError):
                state["tool_args"] = {}
            self._log_app(f"  Tool selected: {tool_calls[0]['name']} (args: {state['tool_args']})")
        else:
            state["action"] = "deep_analysis"
            state["tool_args"] = {}
            self._log_app(f"  No tool call returned, falling back to deep_analysis")

        self._log_app(f"  -> action={state['action']}")
        return state

    def _execute_tool(self, state: _State) -> _State:
        """Execute local tools (fast, no LLM call needed).
        Tool functions return dicts; we JSON-serialize for the state string."""
        self._log_app(f"NODE execute_tool: action={state['action']} args={state.get('tool_args', {})}")
        fn = TOOL_FUNCTIONS.get(state["action"])
        if fn:
            args = state.get("tool_args", {}) or {}
            result = fn(**args)
            state["result"] = json.dumps(result) if isinstance(result, dict) else str(result)
        else:
            state["result"] = "Unknown tool."
        self._log_app(f"  -> result: {state['result']}")
        return state

    def _deep_analysis_node(self, state: _State) -> _State:
        """Complex reasoning via the powerful model (only invoked for hard tasks)."""
        self._log_app(f"NODE deep_analysis")
        sales_context = build_deep_analysis_context()

        response = self._call_llm(
            purpose="reason",
            model=self.config.model,
            input=[
                {"role": "system", "content": (
                    f"You are a senior sales analyst. Here is your data:\n{sales_context}\n\n"
                    "Provide insightful, actionable analysis. Be concise but thorough."
                )},
                {"role": "user", "content": state["user_input"]}
            ],
            max_output_tokens=4000,
        )

        status = self._extract_status(response)
        if status not in _OK_STATUSES:
            reason_str = "unknown"
            if hasattr(response, "incomplete_details") and response.incomplete_details:
                reason_str = getattr(response.incomplete_details, "reason", "unknown")
            self._log_app(f"  WARNING: deep_analysis incomplete (status={status}, reason={reason_str})")
            if not self._extract_text(response):
                state["result"] = (
                    f"[Analysis incomplete: {reason_str}. The model used its token budget on reasoning. "
                    "Try a simpler question or increase max_output_tokens.]"
                )
                state["response"] = state["result"]
                self._log_app(f"  -> empty response, returning error message")
                return state

        state["result"] = self._extract_text(response)
        state["response"] = state["result"]
        self._log_app(f"  -> response: {state['result'][:100]}...")
        return state

    def _ask_followup(self, state: _State) -> _State:
        """Deterministic followup — checks iteration count, no LLM self-talk."""
        state["iterations"] += 1
        self._log_app(f"NODE ask_followup: iteration={state['iterations']}")
        if state["iterations"] < self.config.max_iterations:
            state["action"] = "continue"
            self._log_app(f"  -> continuing (iteration {state['iterations']}/{self.config.max_iterations})")
        else:
            state["action"] = "end"
            self._log_app(f"  -> done (reached max iterations {self.config.max_iterations})")
        return state

    def _route_decision(self, state: _State) -> str:
        action = state["action"]
        if action in LOCAL_TOOLS:
            target = "execute"
        elif action == "deep_analysis":
            target = "reason"
        elif action == "continue":
            target = "analyze"
        else:
            target = END
        self._log_app(f"ROUTING: action='{action}' -> {target}")
        return target

    # ─── Graph Building ───────────────────────────────────────────────────

    def _build_graph(self):
        graph = StateGraph(_State)
        graph.add_node("analyze", self._analyze_request)
        graph.add_node("execute", self._execute_tool)
        graph.add_node("reason", self._deep_analysis_node)
        graph.add_node("followup", self._ask_followup)
        graph.set_entry_point("analyze")
        graph.add_conditional_edges(
            "analyze", self._route_decision,
            {"execute": "execute", "reason": "reason", END: END})
        graph.add_edge("execute", "followup")
        graph.add_edge("reason", "followup")
        graph.add_conditional_edges(
            "followup", self._route_decision,
            {"analyze": "analyze", END: END})
        return graph.compile()

    # ─── Public API ───────────────────────────────────────────────────────

    def run_once(self, question: str, run_idx: int = 0) -> RunResult:
        """Execute one full agent invocation. Returns RunResult with metrics."""
        self._run_call_metrics.clear()
        self._log_app(f"\n{'='*60}\n[RUN {run_idx + 1}] Input: {question}\n{'='*60}")

        start = time.perf_counter()
        try:
            result = self._app.invoke({
                "user_input": question,
                "action": "",
                "tool_args": {},
                "result": "",
                "response": "",
                "iterations": 0,
            })
            elapsed = time.perf_counter() - start
            output = result["response"] if result["response"] else result["result"]
            self._log_app(
                f"FINISHED: result='{result['result'][:100]}' "
                f"response='{result.get('response', '')[:100]}' "
                f"iterations={result['iterations']}"
            )
            return RunResult(run_idx, output, round(elapsed, 3), list(self._run_call_metrics))
        except APIError as e:
            elapsed = time.perf_counter() - start
            self._log_app(f"RUN FAILED (API): {type(e).__name__}: {e}")
            return RunResult(run_idx, "", round(elapsed, 3), list(self._run_call_metrics),
                             error=f"{type(e).__name__}: {e}")
        except Exception:
            elapsed = time.perf_counter() - start
            self._log_api(traceback.format_exc())
            self._log_app(f"UNHANDLED ERROR: {traceback.format_exc()}")
            raise

    def close(self):
        """Close debug log file handles."""
        if self._debug_json_fh:
            self._debug_json_fh.close()
            self._debug_json_fh = None
        if self._debug_app_fh:
            self._debug_app_fh.close()
            self._debug_app_fh = None


def build_agent(config: AgentConfig) -> AgentRunner:
    """Create and return an AgentRunner from the given configuration."""
    return AgentRunner(config)


# ─── Run Statistics (standalone — used by CLI and importable by harness) ──────

def print_run_stats(results: list[RunResult]) -> None:
    """Print latency and token statistics across multiple runs."""
    successful = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]

    print(f"\n{'='*72}")
    print(f"BENCHMARK RESULTS ({len(successful)}/{len(results)} successful)")
    print(f"{'='*72}")

    if not successful:
        print("All runs failed.")
        return

    def fmt(label: str, values: list[float], unit: str = "") -> str:
        arr = np.array(values)
        return (
            f"  {label}: mean={np.mean(arr):.3f}{unit}  median={np.median(arr):.3f}{unit}  "
            f"p95={np.percentile(arr, 95):.3f}{unit}  stdev={np.std(arr):.3f}{unit}  "
            f"min={np.min(arr):.3f}{unit}  max={np.max(arr):.3f}{unit}"
        )

    latencies = [r.elapsed_s for r in successful]
    total_toks = [float(sum(m.total_tokens for m in r.call_metrics)) for r in successful]
    input_toks = [float(sum(m.input_tokens for m in r.call_metrics)) for r in successful]
    output_toks = [float(sum(m.output_tokens for m in r.call_metrics)) for r in successful]
    reason_toks = [float(sum(m.reasoning_tokens for m in r.call_metrics)) for r in successful]
    calls_per = [float(len(r.call_metrics)) for r in successful]
    ttfts = [m.ttft_s for r in successful for m in r.call_metrics if m.ttft_s is not None]

    print(f"\nLatency (end-to-end):")
    print(fmt("E2E   ", latencies, "s"))

    if ttfts:
        print(f"\nTime to First Token (TTFT):")
        print(fmt("TTFT  ", ttfts, "s"))

    print(f"\nTokens (per run):")
    print(fmt("Total ", total_toks))
    print(fmt("Input ", input_toks))
    print(fmt("Output", output_toks))
    print(fmt("Reason", reason_toks))

    print(f"\nAPI Calls (per run):")
    print(fmt("Calls ", calls_per))

    call_by_purpose: dict[str, list[CallMetrics]] = {}
    for r in successful:
        for m in r.call_metrics:
            call_by_purpose.setdefault(m.purpose, []).append(m)

    if len(call_by_purpose) > 1:
        print(f"\nPer-Call Breakdown:")
        for purpose, metrics_list in sorted(call_by_purpose.items()):
            elaps = [m.elapsed_s for m in metrics_list]
            toks = [float(m.total_tokens) for m in metrics_list]
            tts = [m.ttft_s for m in metrics_list if m.ttft_s is not None]
            print(f"\n  [{purpose}] (n={len(metrics_list)}, model={metrics_list[0].model})")
            print(f"  {fmt('Latency', elaps, 's')}")
            print(f"  {fmt('Tokens ', toks)}")
            if tts:
                print(f"  {fmt('TTFT   ', tts, 's')}")

    if total_toks:
        avg_tok = np.mean(total_toks)
        if avg_tok > 0:
            capacity = int(400_000 / avg_tok)
            print(f"\nCapacity at 400K TPM: ~{capacity} runs/min (avg {avg_tok:.0f} tokens/run)")

    if failed:
        print(f"\nFailed runs ({len(failed)}):")
        for r in failed:
            print(f"  Run {r.run_idx + 1}: {r.error}")

    print(f"{'='*72}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sales Rep Agent — Performance Lab")
    parser.add_argument("--version", action="version", version="%(prog)s 1.0.0")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode with API response logging")
    parser.add_argument("--stream", action="store_true", help="Enable streaming to measure TTFT")
    parser.add_argument("--api", choices=["responses", "chat"], default="responses",
                        help="API surface: 'responses' (Azure OpenAI GPT) or 'chat' (all models)")
    parser.add_argument("--model", default="gpt-5",
                        help="Deployment name for reasoning/analysis")
    parser.add_argument("--classify-model", default="gpt-4.1-mini",
                        help="Deployment name for classification/routing (non-reasoning preferred, e.g. gpt-4.1-mini, gpt-4.1-nano)")
    parser.add_argument("--max-iterations", type=int, default=1,
                        help="Max followup loop iterations (default: 1, max: 3)")
    parser.add_argument("--runs", type=int, default=1,
                        help="Run N times for latency statistics (default: 1)")
    parser.add_argument("--endpoint", default=os.getenv("AZURE_AI_ENDPOINT", DEFAULT_ENDPOINT),
                        help="Azure AI endpoint URL (default: $AZURE_AI_ENDPOINT)")
    parser.add_argument("user_input", nargs="?",
                        default="Show me the percentiles for sales performance",
                        help="Sales analysis question")
    args = parser.parse_args()

    config = AgentConfig(
        model=args.model,
        classify_model=args.classify_model,
        api=args.api,
        endpoint=args.endpoint,
        debug=args.debug,
        stream=args.stream,
        max_iterations=args.max_iterations,
    )

    print(f"Reason model: {config.model}")
    print(f"Classify model: {config.classify_model}")
    print(f"API: {config.api}")
    if config.endpoint != DEFAULT_ENDPOINT:
        print(f"Endpoint: {config.endpoint}")

    agent = build_agent(config)
    try:
        num_runs = max(1, args.runs)
        results: list[RunResult] = []
        for i in range(num_runs):
            if num_runs > 1:
                print(f"\n--- Run {i + 1}/{num_runs} ---")
            run_result = agent.run_once(args.user_input, i)
            results.append(run_result)

            if run_result.error:
                print(f"  \u2717 Failed: {run_result.error}")
            elif num_runs == 1:
                print(f"Final result: {run_result.output}")
            else:
                total_tok = sum(m.total_tokens for m in run_result.call_metrics)
                ttft_vals = [m.ttft_s for m in run_result.call_metrics if m.ttft_s is not None]
                ttft_str = f"  ttft={min(ttft_vals):.3f}s" if ttft_vals else ""
                print(f"  \u2713 {run_result.elapsed_s}s  {total_tok} tokens  "
                      f"{len(run_result.call_metrics)} calls{ttft_str}")

        if num_runs > 1:
            print_run_stats(results)
    finally:
        agent.close()
