---
agent: QA Report
description: Generate a QA performance report from today's benchmark test runs
---

# Generate QA Performance Report

Generate a `qa-reports/QA-yyyymmdd-hhmmss.md` performance report from the latest benchmark test data in this workspace.

## Context

This project benchmarks a LangGraph agent with two-model routing (cheap classifier + expensive reasoner) across multiple Azure AI Foundry models. The agent has 4 tools: `get_sales_statistics`, `get_quarter_data`, `compare_quarters` (local, no LLM), and `deep_analysis` (invokes the reason model). Tools return structured JSON dicts. Dual API support: Responses API (`status: "completed"`) and Chat Completions API (`finish_reason: "stop"` or `"tool_calls"`).

## Steps

1. **Collect data** — scan `test-results/*-performance-report-*.md` for metrics tables, `logs/*.jsonl` for raw API responses (token usage, reasoning tokens, tool_choice, status), and `logs/*.log` for per-call latency timestamps and node flow
2. **Identify models** — extract model names and variants from filenames (e.g., `gpt-5-performance-report-*.md`, `DeepSeek-V3.2-v1_optimized-*.md`)
3. **Extract metrics** — per model: latency, input/output/reasoning tokens, routing accuracy (correct tool selected?), API calls per test
4. **Generate report** — write `qa-reports/QA-yyyymmdd-hhmmss.md` with: Executive Summary, Latency Analysis (cross-model table, per-call breakdown, best practices), Token Budget (consumption tables, capacity math at 400K TPM), Multi-Model Comparison (routing accuracy matrix, suitability matrix), Two-Model Routing Effectiveness, Appendix (data source links)
5. **Rules** — every number must come from actual workspace files; use `[filename](relative-path)` links; factual engineering tone; never fabricate data
