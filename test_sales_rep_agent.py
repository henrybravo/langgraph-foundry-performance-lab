r"""
Test & Analytics Script for Sales Rep Agent — Performance Lab

Runs the agent N times per test case in-process (no subprocess), collects
per-call metrics directly from the agent, computes latency distributions
(p50/p95/p99), and generates Markdown + JSON reports.

Key design:
- Direct import:     calls agent.run_once() — no subprocess, no log parsing
- --runs-per-case N: statistical rigor (default 10)
- --variant:         benchmark classifier variants (see variants/ directory)
- Caching validation: --cache-test runs same prompt twice to check cached_tokens
- LLM analysis:      opt-in via --generate-analysis (marked DRAFT)
- Delay between runs: --delay S (default 1.0s) to avoid rate-limit skew
- JSON output:       --json emits structured results alongside markdown

Setup:
  pip install -r requirements.txt

Usage:
  python test_sales_rep_agent.py
  python test_sales_rep_agent.py --runs-per-case 20
  python test_sales_rep_agent.py --variant v1_optimized_tool_calling
  python test_sales_rep_agent.py --variant v2_structured_output --runs-per-case 10
  python test_sales_rep_agent.py --variant v3_confidence_routing --json
  python test_sales_rep_agent.py --model gpt-5 --classify-model gpt-5-mini --cache-test

Output:
  - Console summary with p50/p95/p99 latency per test case
  - test-results/<model>-performance-report-<timestamp>.md
  - test-results/<model>-performance-report-<timestamp>.json  (with --json)
"""
import os
import json
import time
import sys
import argparse
from datetime import datetime
from dataclasses import dataclass, field, asdict

import numpy as np

from sales_rep_agent import AgentConfig, CallMetrics
from classifiers import VARIANT_CHOICES

# ─── CLI ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Sales Rep Agent — Performance Test Harness")
parser.add_argument("--model", default="gpt-5",
                    help="Deployment name for reasoning/analysis (e.g. gpt-5, gpt-4.1, Phi-4)")
parser.add_argument("--classify-model", default="gpt-4.1-mini",
                    help="Deployment name for classification/routing (e.g. gpt-4.1-mini, gpt-5-mini)")
parser.add_argument("--api", choices=["responses", "chat"], default="responses",
                    help="API surface: 'responses' (Azure OpenAI GPT) or 'chat' (all models)")
parser.add_argument("--variant", choices=VARIANT_CHOICES, default=None,
                    help="Classifier variant to benchmark (default: baseline). "
                         "See variants/ directory and classifier-recommendations.md")
parser.add_argument("--runs-per-case", type=int, default=10,
                    help="Number of runs per test case for statistical rigor (default: 10)")
parser.add_argument("--delay", type=float, default=1.0,
                    help="Seconds to wait between runs to avoid rate-limit skew (default: 1.0)")
parser.add_argument("--cache-test", action="store_true",
                    help="Run same prompt twice in sequence to validate prompt caching")
parser.add_argument("--generate-analysis", action="store_true",
                    help="Use LLM to generate analysis (marked DRAFT — human review required)")
parser.add_argument("--json", action="store_true", dest="json_output",
                    help="Emit structured JSON results alongside markdown report")
parser.add_argument("--endpoint", default=os.getenv("AZURE_AI_ENDPOINT",
                    "https://<your-resource>.services.ai.azure.com/"),
                    help="Azure AI endpoint URL")
args = parser.parse_args()

# ─── Dynamic variant import ──────────────────────────────────────────────────

if args.variant:
    import importlib
    _variant_mod = importlib.import_module(f"classifiers.{args.variant}")
    build_agent = _variant_mod.build_agent
    variant_label = args.variant
else:
    from sales_rep_agent import build_agent
    variant_label = "baseline"

args.runs_per_case = max(1, args.runs_per_case)
args.delay = max(0, args.delay)

deployment = args.model
classify_model = args.classify_model
endpoint = args.endpoint
api_key = os.getenv("AZURE_AI_API_KEY") or os.getenv("OPENAI_API_KEY")

if not api_key:
    raise SystemExit("Missing API key. Set AZURE_AI_API_KEY or OPENAI_API_KEY before running.")

# ─── Test Cases ───────────────────────────────────────────────────────────────

TEST_CASES = [
    "Show me the percentiles for sales performance",
    "What were the sales in 2024 Q3?",
    "Compare 2022 Q1 to 2025 Q4",
    "Write a brief sales pitch highlighting our growth story for an investor meeting",
]

RESULTS_DIR = "test-results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─── Agent Setup (single instance, reused across all runs) ───────────────────

agent_config = AgentConfig(
    model=deployment,
    classify_model=classify_model,
    api=args.api,
    endpoint=endpoint,
    api_key=api_key,
    debug=True,       # enable logging for post-run analysis
    stream=False,
)
agent = build_agent(agent_config)

# ─── Data Structures ─────────────────────────────────────────────────────────


@dataclass
class RunMetrics:
    """Metrics for a single agent invocation (wraps RunResult from the agent)."""
    run_idx: int
    question: str
    elapsed_s: float
    call_metrics: list[CallMetrics] = field(default_factory=list)
    success: bool = True
    error: str | None = None

    @property
    def total_api_latency_s(self) -> float:
        """Sum of per-call wall-clock times (API round-trip, no graph overhead)."""
        return round(sum(c.elapsed_s for c in self.call_metrics), 3)

    @property
    def total_input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.call_metrics)

    @property
    def total_output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.call_metrics)

    @property
    def total_reasoning_tokens(self) -> int:
        return sum(c.reasoning_tokens for c in self.call_metrics)

    @property
    def total_cached_tokens(self) -> int:
        return sum(c.cached_tokens for c in self.call_metrics)

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self.call_metrics)


@dataclass
class TestCaseStats:
    """Statistical summary for one test case across N runs."""
    question: str
    runs: int
    successes: int
    failures: int

    # API latency (sum of per-call wall-clock — primary metric)
    api_latency_p50: float | None = None
    api_latency_p95: float | None = None
    api_latency_p99: float | None = None
    api_latency_mean: float | None = None
    api_latency_stdev: float | None = None

    # End-to-end (includes graph overhead — secondary)
    e2e_p50: float | None = None
    e2e_p95: float | None = None
    e2e_p99: float | None = None
    e2e_mean: float | None = None
    e2e_stdev: float | None = None

    # Token stats (mean ± stdev) — ALL calls combined
    tokens_total_mean: float | None = None
    tokens_total_stdev: float | None = None
    tokens_input_mean: float | None = None
    tokens_output_mean: float | None = None
    tokens_reasoning_mean: float | None = None
    tokens_cached_mean: float | None = None

    # Per-purpose token breakdown (classify call vs reason call)
    classify_input_mean: float | None = None
    classify_output_mean: float | None = None
    classify_total_mean: float | None = None
    reason_input_mean: float | None = None
    reason_output_mean: float | None = None
    reason_total_mean: float | None = None

    # Metadata from first successful run
    model: str | None = None
    api_calls_per_run: float | None = None

    # Flags
    any_incomplete: bool = False


# ─── Test Runner ──────────────────────────────────────────────────────────────


def run_single_test(question: str, run_idx: int) -> RunMetrics:
    """Run the agent once in-process and return metrics."""
    result = agent.run_once(question, run_idx)
    return RunMetrics(
        run_idx=run_idx,
        question=question,
        elapsed_s=result.elapsed_s,
        call_metrics=result.call_metrics,
        success=result.error is None,
        error=result.error,
    )


def compute_stats(question: str, runs: list[RunMetrics]) -> TestCaseStats:
    """Compute statistical summary across multiple runs of the same test case."""
    successful = [r for r in runs if r.success]
    stats = TestCaseStats(
        question=question,
        runs=len(runs),
        successes=len(successful),
        failures=len(runs) - len(successful),
    )

    if not successful:
        return stats

    # API latency (sum of per-call times — primary metric)
    api_lats = np.array([r.total_api_latency_s for r in successful])
    stats.api_latency_p50 = round(float(np.percentile(api_lats, 50)), 3)
    stats.api_latency_p95 = round(float(np.percentile(api_lats, 95)), 3)
    stats.api_latency_p99 = round(float(np.percentile(api_lats, 99)), 3)
    stats.api_latency_mean = round(float(np.mean(api_lats)), 3)
    stats.api_latency_stdev = round(float(np.std(api_lats)), 3)

    # End-to-end (includes graph overhead)
    e2e = np.array([r.elapsed_s for r in successful])
    stats.e2e_p50 = round(float(np.percentile(e2e, 50)), 3)
    stats.e2e_p95 = round(float(np.percentile(e2e, 95)), 3)
    stats.e2e_p99 = round(float(np.percentile(e2e, 99)), 3)
    stats.e2e_mean = round(float(np.mean(e2e)), 3)
    stats.e2e_stdev = round(float(np.std(e2e)), 3)

    # Tokens
    totals = np.array([float(r.total_tokens) for r in successful])
    inputs_arr = np.array([float(r.total_input_tokens) for r in successful])
    outputs_arr = np.array([float(r.total_output_tokens) for r in successful])
    reasoning_arr = np.array([float(r.total_reasoning_tokens) for r in successful])
    cached_arr = np.array([float(r.total_cached_tokens) for r in successful])

    stats.tokens_total_mean = round(float(np.mean(totals)), 1)
    stats.tokens_total_stdev = round(float(np.std(totals)), 1)
    stats.tokens_input_mean = round(float(np.mean(inputs_arr)), 1)
    stats.tokens_output_mean = round(float(np.mean(outputs_arr)), 1)
    stats.tokens_reasoning_mean = round(float(np.mean(reasoning_arr)), 1)
    stats.tokens_cached_mean = round(float(np.mean(cached_arr)), 1)

    # Per-purpose breakdown: classify call vs reason call
    def _purpose_mean(purpose: str, attr: str) -> float | None:
        vals = [
            float(getattr(c, attr))
            for r in successful
            for c in r.call_metrics
            if c.purpose == purpose
        ]
        return round(float(np.mean(vals)), 1) if vals else None

    stats.classify_input_mean = _purpose_mean("classify", "input_tokens")
    stats.classify_output_mean = _purpose_mean("classify", "output_tokens")
    stats.classify_total_mean = _purpose_mean("classify", "total_tokens")
    stats.reason_input_mean = _purpose_mean("reason", "input_tokens")
    stats.reason_output_mean = _purpose_mean("reason", "output_tokens")
    stats.reason_total_mean = _purpose_mean("reason", "total_tokens")

    # API calls per run
    calls = np.array([float(len(r.call_metrics)) for r in successful])
    stats.api_calls_per_run = round(float(np.mean(calls)), 1)

    # Metadata from first successful run
    first = successful[0]
    if first.call_metrics:
        stats.model = first.call_metrics[0].model

    # Flags — check across both API surfaces:
    # Responses API returns "completed", Chat Completions returns "stop" or "tool_calls"
    _ok = {"completed", "stop", "tool_calls"}
    for r in successful:
        for c in r.call_metrics:
            if c.status not in _ok:
                stats.any_incomplete = True

    return stats


# ─── Cache Validation ─────────────────────────────────────────────────────────


@dataclass
class CacheTestResult:
    question: str
    run1_cached_tokens: int
    run2_cached_tokens: int
    caching_detected: bool


def run_cache_test(question: str) -> CacheTestResult:
    """Run the same prompt twice in quick succession and check if cached_tokens increases."""
    print(f"\n  [Cache Test] Running prompt twice: {question[:50]}...")

    r1 = run_single_test(question, 0)
    time.sleep(0.5)
    r2 = run_single_test(question, 1)

    cached1 = r1.total_cached_tokens if r1.success else 0
    cached2 = r2.total_cached_tokens if r2.success else 0

    result = CacheTestResult(
        question=question,
        run1_cached_tokens=cached1,
        run2_cached_tokens=cached2,
        caching_detected=cached2 > cached1,
    )

    if result.caching_detected:
        print(f"    \u2713 Caching detected: run1={cached1}, run2={cached2} cached tokens")
    else:
        print(f"    \u2717 No caching: run1={cached1}, run2={cached2} cached tokens")

    return result


# ─── Report Generation ────────────────────────────────────────────────────────


def _fmt(val: object) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        if val == int(val):          # whole-number float (e.g. token counts) → render as int
            return str(int(val))
        return f"{val:.3f}" if val < 100 else f"{val:.1f}"
    return str(val)


def _fmt_stat(mean: object, stdev: object) -> str:
    """Format mean, appending ±stdev only when stdev is meaningful (> 0)."""
    m = _fmt(mean)
    if stdev is None or not isinstance(stdev, float) or stdev == 0.0:
        return m
    return f"{m}\u00b1{_fmt(stdev)}"


def generate_markdown_report(
    all_stats: list[TestCaseStats],
    cache_results: list[CacheTestResult] | None,
    analysis_content: str | None,
) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_runs = sum(s.runs for s in all_stats)
    total_successes = sum(s.successes for s in all_stats)

    report = f"""# {deployment.upper()} Performance Analysis Report
Generated: {ts}

## Configuration
- Reason model: {deployment}
- Classify model: {classify_model}
- Classifier variant: {variant_label}
- API surface: {args.api}
- Endpoint: {endpoint}
- Runs per case: {args.runs_per_case}
- Delay between runs: {args.delay}s
- Total runs: {total_runs} ({total_successes} successful)

## API Latency (Sum of Per-Call Wall-Clock — Primary Metric)

Measures the total time spent in LLM API calls per agent invocation (excludes graph overhead).

| Test | Question | Runs | p50 (s) | p95 (s) | p99 (s) | Mean (s) | Stdev (s) |
|------|----------|------|---------|---------|---------|----------|-----------|
"""
    for i, s in enumerate(all_stats, 1):
        q = s.question[:45] + ("..." if len(s.question) > 45 else "")
        report += (
            f"| {i} | {q} | {s.successes}/{s.runs} "
            f"| {_fmt(s.api_latency_p50)} | {_fmt(s.api_latency_p95)} "
            f"| {_fmt(s.api_latency_p99)} | {_fmt(s.api_latency_mean)} "
            f"| {_fmt(s.api_latency_stdev)} |\n"
        )

    report += f"""
## End-to-End Latency (Includes Graph Overhead)

| Test | Question | p50 (s) | p95 (s) | p99 (s) | Mean (s) | Stdev (s) |
|------|----------|---------|---------|---------|----------|-----------|
"""
    for i, s in enumerate(all_stats, 1):
        q = s.question[:45] + ("..." if len(s.question) > 45 else "")
        report += (
            f"| {i} | {q} "
            f"| {_fmt(s.e2e_p50)} | {_fmt(s.e2e_p95)} "
            f"| {_fmt(s.e2e_p99)} | {_fmt(s.e2e_mean)} "
            f"| {_fmt(s.e2e_stdev)} |\n"
        )

    report += f"""
## Token Usage — Classify Call (Mean per Run)

The classify call routes each request. This is the primary target for token optimisation.
Tokens here reflect only the classifier LLM call, regardless of which tool was selected.

| Test | Question | Total | Input | Output | API Calls |
|------|----------|-------|-------|--------|-----------|
"""
    for i, s in enumerate(all_stats, 1):
        q = s.question[:45] + ("..." if len(s.question) > 45 else "")
        report += (
            f"| {i} | {q} "
            f"| {_fmt(s.classify_total_mean)} | {_fmt(s.classify_input_mean)} "
            f"| {_fmt(s.classify_output_mean)} | {_fmt(s.api_calls_per_run)} |\n"
        )

    report += f"""
## Token Usage — Reason Call (Mean per Run, deep_analysis only)

The reason call only fires for complex requests routed to `deep_analysis`.
Simple tool tests (percentiles, summary, trends) show N/A here — no LLM call is made.

| Test | Question | Total | Input | Output | Reasoning | Cached |
|------|----------|-------|-------|--------|-----------|--------|
"""
    for i, s in enumerate(all_stats, 1):
        q = s.question[:45] + ("..." if len(s.question) > 45 else "")
        report += (
            f"| {i} | {q} "
            f"| {_fmt(s.reason_total_mean)} | {_fmt(s.reason_input_mean)} "
            f"| {_fmt(s.reason_output_mean)} "
            f"| {_fmt(s.tokens_reasoning_mean)} | {_fmt(s.tokens_cached_mean)} |\n"
        )

    report += f"""
## Token Usage — All Calls Combined (Mean \u00b1 Stdev per Run)

Total tokens across all LLM calls in one agent invocation. For simple tool tests this
equals the classify call only. For deep_analysis tests this is classify + reason combined.

| Test | Question | Total | Input | Output | Reasoning | Cached |
|------|----------|-------|-------|--------|-----------|--------|
"""
    for i, s in enumerate(all_stats, 1):
        q = s.question[:45] + ("..." if len(s.question) > 45 else "")
        total_str = _fmt_stat(s.tokens_total_mean, s.tokens_total_stdev) if s.tokens_total_mean else "N/A"
        report += (
            f"| {i} | {q} | {total_str} "
            f"| {_fmt(s.tokens_input_mean)} | {_fmt(s.tokens_output_mean)} "
            f"| {_fmt(s.tokens_reasoning_mean)} | {_fmt(s.tokens_cached_mean)} |\n"
        )

    # Capacity estimate
    report += "\n## Capacity Estimate (400K TPM)\n\n"
    for i, s in enumerate(all_stats, 1):
        if s.tokens_total_mean and s.tokens_total_mean > 0:
            cap = int(400_000 / s.tokens_total_mean)
            report += f"- Test {i}: ~{cap} runs/min ({s.tokens_total_mean:.0f} tokens/run avg)\n"

    # Cache test results
    if cache_results:
        report += "\n## Prompt Caching Validation\n\n"
        report += "| Question | Run 1 Cached | Run 2 Cached | Caching Active? |\n"
        report += "|----------|-------------|-------------|----------------|\n"
        for cr in cache_results:
            q = cr.question[:45] + ("..." if len(cr.question) > 45 else "")
            status = "\u2713 Yes" if cr.caching_detected else "\u2717 No"
            report += f"| {q} | {cr.run1_cached_tokens} | {cr.run2_cached_tokens} | {status} |\n"
        report += "\n"

    # LLM Analysis
    if analysis_content:
        report += f"""
## Performance Analysis & Guidance

> **\u26a0 DRAFT — LLM-generated analysis. Human review required before sharing externally.**

{analysis_content}
"""

    report += f"""
---
*Report generated by test_sales_rep_agent.py | N={args.runs_per_case} runs/case*
"""
    return report


def generate_json_output(
    all_stats: list[TestCaseStats],
    cache_results: list[CacheTestResult] | None,
) -> dict:
    return {
        "generated_at": datetime.now().isoformat(),
        "config": {
            "model": deployment,
            "classify_model": classify_model,
            "variant": variant_label,
            "api": args.api,
            "endpoint": endpoint,
            "runs_per_case": args.runs_per_case,
            "delay_s": args.delay,
        },
        "test_cases": [
            {
                "test_num": i + 1,
                "question": s.question,
                "runs": s.runs,
                "successes": s.successes,
                "api_latency": {
                    "p50": s.api_latency_p50,
                    "p95": s.api_latency_p95,
                    "p99": s.api_latency_p99,
                    "mean": s.api_latency_mean,
                    "stdev": s.api_latency_stdev,
                },
                "e2e": {
                    "p50": s.e2e_p50,
                    "p95": s.e2e_p95,
                    "p99": s.e2e_p99,
                    "mean": s.e2e_mean,
                    "stdev": s.e2e_stdev,
                },
                "tokens": {
                    "total_mean": s.tokens_total_mean,
                    "total_stdev": s.tokens_total_stdev,
                    "input_mean": s.tokens_input_mean,
                    "output_mean": s.tokens_output_mean,
                    "reasoning_mean": s.tokens_reasoning_mean,
                    "cached_mean": s.tokens_cached_mean,
                    "classify": {
                        "total_mean": s.classify_total_mean,
                        "input_mean": s.classify_input_mean,
                        "output_mean": s.classify_output_mean,
                    },
                    "reason": {
                        "total_mean": s.reason_total_mean,
                        "input_mean": s.reason_input_mean,
                        "output_mean": s.reason_output_mean,
                    },
                },
                "api_calls_per_run": s.api_calls_per_run,
                "model": s.model,
                "flags": {
                    "any_incomplete": s.any_incomplete,
                },
            }
            for i, s in enumerate(all_stats)
        ],
        "cache_test": [asdict(cr) for cr in cache_results] if cache_results else None,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

print("=" * 80)
print(f"SALES REP AGENT - {deployment.upper()} PERFORMANCE ANALYSIS")
print("=" * 80)
print(f"Model: {deployment}")
print(f"Classify model: {classify_model}")
print(f"Classifier variant: {variant_label}")
print(f"API: {args.api}")
print(f"Endpoint: {endpoint}")
print(f"Runs per case: {args.runs_per_case}")
print(f"Delay between runs: {args.delay}s")
print(f"Cache test: {args.cache_test}")
print(f"Generate analysis: {args.generate_analysis}")
print(f"Python: {sys.executable}")
print(f"\nRunning {len(TEST_CASES)} test cases \u00d7 {args.runs_per_case} runs = "
      f"{len(TEST_CASES) * args.runs_per_case} total runs...")
print(f"Results will be saved to: {RESULTS_DIR}/\n")

all_stats: list[TestCaseStats] = []
all_runs: dict[str, list[RunMetrics]] = {}

try:
    for case_idx, question in enumerate(TEST_CASES, 1):
        print(f"\n{'\u2500'*72}")
        print(f"[Test {case_idx}/{len(TEST_CASES)}] {question}")
        print(f"{'\u2500'*72}")

        runs: list[RunMetrics] = []
        for run_idx in range(args.runs_per_case):
            try:
                rm = run_single_test(question, run_idx)
            except Exception as exc:
                rm = RunMetrics(
                    run_idx=run_idx,
                    question=question,
                    elapsed_s=0.0,
                    success=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            runs.append(rm)

            if rm.success:
                print(f"  Run {run_idx + 1:>3}/{args.runs_per_case}: "
                      f"\u2713 {rm.elapsed_s}s e2e | api={rm.total_api_latency_s}s | "
                      f"{rm.total_tokens} tok | {len(rm.call_metrics)} calls")
            else:
                print(f"  Run {run_idx + 1:>3}/{args.runs_per_case}: \u2717 {rm.error}")

            if run_idx < args.runs_per_case - 1 and args.delay > 0:
                time.sleep(args.delay)

        stats = compute_stats(question, runs)
        all_stats.append(stats)
        all_runs[question] = runs

        # Print per-case summary
        print(f"\n  Summary ({stats.successes}/{stats.runs} successful):")
        if stats.api_latency_mean is not None:
            print(f"    API latency:     p50={_fmt(stats.api_latency_p50)}s  "
                  f"p95={_fmt(stats.api_latency_p95)}s  p99={_fmt(stats.api_latency_p99)}s  "
                  f"mean={_fmt_stat(stats.api_latency_mean, stats.api_latency_stdev)}s")
        if stats.e2e_mean is not None:
            print(f"    End-to-end:      p50={_fmt(stats.e2e_p50)}s  "
                  f"p95={_fmt(stats.e2e_p95)}s  mean={_fmt_stat(stats.e2e_mean, stats.e2e_stdev)}s")
        if stats.tokens_total_mean is not None:
            print(f"    Tokens (mean):   total={_fmt(stats.tokens_total_mean)}  "
                  f"input={_fmt(stats.tokens_input_mean)}  output={_fmt(stats.tokens_output_mean)}  "
                  f"reasoning={_fmt(stats.tokens_reasoning_mean)}  cached={_fmt(stats.tokens_cached_mean)}")

    # ─── Cache Test ───────────────────────────────────────────────────────

    cache_results: list[CacheTestResult] | None = None
    if args.cache_test:
        print(f"\n{'='*72}")
        print("PROMPT CACHING VALIDATION")
        print(f"{'='*72}")
        cache_results = []
        for question in TEST_CASES[:2]:
            cr = run_cache_test(question)
            cache_results.append(cr)
            time.sleep(args.delay)

    # ─── LLM Analysis (opt-in) ────────────────────────────────────────────

    analysis_content: str | None = None
    if args.generate_analysis:
        print(f"\n\nGenerating DRAFT analysis using {deployment}...")
        from openai import OpenAI as _OAI
        analysis_client = _OAI(base_url=f"{endpoint}openai/v1/", api_key=api_key)

        stats_summary = json.dumps([{
            "test": i + 1,
            "question": s.question,
            "runs": s.runs,
            "successes": s.successes,
            "api_latency": {"p50": s.api_latency_p50, "p95": s.api_latency_p95,
                            "mean": s.api_latency_mean, "stdev": s.api_latency_stdev},
            "tokens": {"total_mean": s.tokens_total_mean, "total_stdev": s.tokens_total_stdev,
                       "input_mean": s.tokens_input_mean, "output_mean": s.tokens_output_mean,
                       "reasoning_mean": s.tokens_reasoning_mean, "cached_mean": s.tokens_cached_mean},
            "api_calls_per_run": s.api_calls_per_run,
            "model": s.model,
            "any_incomplete": s.any_incomplete,
        } for i, s in enumerate(all_stats)], indent=2)

        analysis_prompt = f"""You are a performance optimization expert for Azure OpenAI.

Test configuration: {deployment} (reason) + {classify_model} (classify), N={args.runs_per_case} runs/case.
Agent uses two-model routing via native tool calling.

Statistical summary across {len(TEST_CASES)} test cases:
{stats_summary}

Provide concise analysis covering:
1. Latency distribution assessment (flag high variance or outliers)
2. Token efficiency (reasoning token ratio, caching opportunities)
3. Capacity estimate at 400K TPM (with caveats about PTU allocation)
4. Risk flags (incomplete responses, content filtering)

Ground every claim in the statistics. Do NOT present capacity estimates as precise \u2014
they are theoretical upper bounds that don't account for PTU allocation or queuing effects."""

        try:
            resp = analysis_client.responses.create(
                model=deployment,
                input=[
                    {"role": "system", "content": "You are a performance optimization expert for Azure OpenAI APIs."},
                    {"role": "user", "content": analysis_prompt},
                ],
            )
            analysis_content = resp.output_text
        except Exception as e:
            print(f"  \u26a0 Analysis generation failed: {e}")
            analysis_content = f"*Analysis generation failed: {e}*"

    # ─── Generate Reports ─────────────────────────────────────────────────

    timestamp = datetime.now().strftime("%Y%m%d-%H-%M-%S")
    variant_suffix = f"-{variant_label}" if variant_label != "baseline" else ""
    report_md = generate_markdown_report(all_stats, cache_results, analysis_content)
    md_path = f"{RESULTS_DIR}/{deployment}{variant_suffix}-performance-report-{timestamp}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"\n\u2713 Markdown report: {md_path}")

    if args.json_output:
        json_data = generate_json_output(all_stats, cache_results)
        json_path = f"{RESULTS_DIR}/{deployment}{variant_suffix}-performance-report-{timestamp}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, indent=2)
        print(f"\u2713 JSON report:     {json_path}")

    # ─── Final Summary ────────────────────────────────────────────────────

    print(f"\n{'='*72}")
    print("PERFORMANCE SUMMARY")
    print(f"{'='*72}")
    print(f"\nTest Cases: {len(TEST_CASES)} \u00d7 {args.runs_per_case} runs = "
          f"{sum(s.runs for s in all_stats)} total")
    print(f"Successful: {sum(s.successes for s in all_stats)}")
    print()

    print(f"{'Test':<6} {'API p50':>11} {'API p95':>11} {'Tokens (mean)':>14} {'Question'}")
    print(f"{'\u2500'*6} {'\u2500'*11} {'\u2500'*11} {'\u2500'*14} {'\u2500'*40}")
    for i, s in enumerate(all_stats, 1):
        q = s.question[:40] + ("..." if len(s.question) > 40 else "")
        lat50 = f"{s.api_latency_p50:.3f}s" if s.api_latency_p50 else "N/A"
        lat95 = f"{s.api_latency_p95:.3f}s" if s.api_latency_p95 else "N/A"
        tok = f"{s.tokens_total_mean:.0f}" if s.tokens_total_mean else "N/A"
        print(f"{i:<6} {lat50:>11} {lat95:>11} {tok:>14} {q}")

    # Warnings
    any_issues = False
    for s in all_stats:
        if s.any_incomplete:
            print(f"\n\u26a0 Test '{s.question[:40]}...': some responses had status != 'completed'")
            any_issues = True
        if s.failures > 0:
            print(f"\n\u26a0 Test '{s.question[:40]}...': {s.failures}/{s.runs} runs failed")
            any_issues = True

    if not any_issues:
        print("\n\u2713 No warnings \u2014 all runs completed successfully.")

    print(f"{'='*72}")

finally:
    agent.close()
