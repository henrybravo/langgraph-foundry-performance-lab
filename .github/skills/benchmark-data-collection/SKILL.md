---
name: benchmark-data-collection
description: Guide for collecting and parsing benchmark test data from performance reports, API logs, and application logs. Use this when generating QA reports or analyzing agent benchmark results.
---

# Benchmark Data Collection

Follow these steps to gather all evidence from the workspace before writing any QA report content.

## 1. Find performance reports

Search `test-results/` for ALL markdown reports matching `*-performance-report-*.md`. Read each report fully and extract:

- Test metrics table: elapsed time, API calls, completion tokens, reasoning tokens, tool_choice, reasoning_effort
- GPT-generated analysis sections
- Model name and variant from the filename pattern: `{model}-{variant}-performance-report-{timestamp}.md`
- Note: latest reports use two-model routing (4 test cases including deep_analysis); earlier reports used single-model runs (3 test cases)

## 2. Find raw API logs

Search `logs/` for `.jsonl` files. For each, extract per API call:

- `usage.output_tokens` and `usage.output_tokens_details.reasoning_tokens`
- `reasoning.effort` value (e.g., `"low"` vs `"medium"`)
- `tool_choice` value (`"required"` vs `"auto"`)
- `parallel_tool_calls` value
- Whether the response contains `"type": "function_call"` output blocks
- `status` and `incomplete_details` — flag any `"incomplete"` responses
- `usage.input_tokens`, `usage.input_tokens_details.cached_tokens`, `usage.total_tokens`
- Note: deep_analysis runs produce **2 response objects** per file (classify call + reason call)

## 3. Find application event logs

Search `logs/` for `.log` files. For each, extract:

- Timestamps for each LLM call start and completion (per-call latency)
- Node execution flow (analyze → execute/reason → followup)
- Which tool was selected and its arguments
- Any WARNING lines (incomplete responses, multiple tool calls)
- Total iterations per run

## 4. Read agent source code

Read `sales_rep_agent.py` and `config.py` to understand:

- `TOOL_DEFINITIONS` array (4 tool definitions with descriptions and parameters)
- Two-model routing: `classify_model` for tool selection, `reason_model` for deep_analysis
- `tool_choice="required"`, `parallel_tool_calls=False` on classify
- `max_output_tokens=200` on classify, `max_output_tokens=4000` on deep_analysis
- `_OK_STATUSES = {"completed", "stop", "tool_calls"}` for dual API support
- Graph topology: analyze → (execute OR reason) → followup → (analyze OR end)

## 5. Read test harness

Read `test_sales_rep_agent.py` to understand:

- 4 test cases: 3 local-tool + 1 deep_analysis
- `--model` and `--classify-model` passthrough to subprocess
- `--variant` for classifier variant selection
- Report generation and metric formatting
