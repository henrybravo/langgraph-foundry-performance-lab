---
name: two-model-routing-analysis
description: Guide for evaluating two-model routing architecture, routing accuracy, and API surface differences. Use this when analyzing tool-call routing, comparing Responses API vs Chat Completions API, or evaluating classifier model performance.
---

# Two-Model Routing Analysis

Use this skill when evaluating the agent's two-model routing architecture and API surface behavior.

## Architecture

The agent uses two-model routing via native tool calling:

- **Classify model** (e.g., `gpt-4.1-mini`): Picks one of 4 tools via the API `tools` parameter. Returns a `function_call` output block.
- **Reason model** (e.g., `gpt-5`, `Kimi-K2-Thinking`, `Phi-4-reasoning`): Only invoked for `deep_analysis` — complex reasoning, creative writing, strategy.
- **Local tools** (`get_sales_statistics`, `get_quarter_data`, `compare_quarters`): Execute in Python with no LLM call.

Key API parameters on classify: `tool_choice="required"`, `parallel_tool_calls=False`, `max_output_tokens=200`.

## Routing accuracy evaluation

For each test case, verify the correct tool was selected:

| Test | Expected Tool | Criteria |
|------|--------------|----------|
| Percentiles / statistics | `get_sales_statistics` | Statistical queries about sales data |
| Quarter-specific data | `get_quarter_data` | Queries about a specific time period |
| Compare quarters | `compare_quarters` | Comparison between two time periods |
| Creative / strategic | `deep_analysis` | Sales pitches, strategy, synthesis |

Flag misroutes (e.g., creative requests routed to `get_sales_statistics` instead of `deep_analysis`). Note which models/variants exhibit misroutes and whether they are consistent across runs.

## Responses API vs Chat Completions API

| Feature | Responses API | Chat Completions API |
|---------|--------------|---------------------|
| Native tool calling | `tools` → `function_call` output block | `tools` → `tool_calls` in message |
| Reasoning token visibility | Visible in `usage.output_tokens_details` | Often 0 (internal reasoning not exposed) |
| Reasoning effort control | `reasoning.effort` parameter supported | Stripped for non-reasoning classify models |
| Response structure | `output` blocks with `type` field | `choices[0].message` with `tool_calls` array |
| Status field | `status: "completed"` | `finish_reason: "stop"` or `"tool_calls"` |
| Token accounting | `input_tokens_details.cached_tokens` available | `usage` object, varies by provider |

The agent handles both surfaces with `_OK_STATUSES = {"completed", "stop", "tool_calls"}`.

## Key development fixes

Document the impact of these fixes when evaluating routing effectiveness:

1. **`tool_choice="required"`** → Forces tool selection, prevents text-only responses
2. **`parallel_tool_calls=False`** → Prevents multi-tool ambiguity on creative requests
3. **`max_output_tokens` 200→4000 for deep_analysis** → Reasoning tokens consume most of the budget
4. **Parameterized tools with clear descriptions** → Better routing accuracy via distinct tool signatures
5. **`_OK_STATUSES` set** → Handles both API surfaces without false "incomplete" warnings

## Model comparison for classification

When comparing classify model behavior across reason model configurations:

- Check reasoning token count on classify calls (should be 0 for non-reasoning classify models)
- Check output token count (typically 11–24 for tool selection)
- Flag any classify calls that produced text instead of tool calls (fallback scenarios)
- Note: the classify model (e.g., gpt-4.1-mini) is shared across all configurations
