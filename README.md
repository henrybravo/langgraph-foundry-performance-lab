
# LangGraph Agent Performance Lab AI Foundry

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3%2B-purple.svg)](https://github.com/langchain-ai/langgraph)
[![Azure AI Foundry](https://img.shields.io/badge/Azure%20AI-Foundry-0078D4.svg)](https://ai.azure.com/)
[![OpenAI SDK](https://img.shields.io/badge/OpenAI%20SDK-1.76%2B-412991.svg)](https://github.com/openai/openai-python)
[![Copilot Skills](https://img.shields.io/badge/Copilot-Agent%20%2B%20Skills-8957e5.svg)](https://docs.github.com/en/copilot/concepts/agents/about-agent-skills)

A LangGraph agent with two-model routing, native tool calling, and per-call instrumentation for benchmarking Azure AI Foundry model latency and token usage.

## Features

- **Two-model routing**: a cheap classifier picks a tool; an expensive model handles only complex reasoning tasks
- **Native tool calling**: the LLM reads tool descriptions and returns a `function_call` — no enum, no JSON schema, no keyword matching
- **Dual API support**: Azure OpenAI Responses API (`--api responses`) and Chat Completions API (`--api chat`)
- **Per-call instrumentation**: wall-clock latency, TTFT (streaming), input/output/reasoning/cached token breakdown
- **Statistical test harness**: N runs per test case with p50/p95/p99 latency distributions
- **Prompt caching validation**: `--cache-test` sends the same prompt twice to verify `cached_tokens`
- **Debug logging**: JSONL API response logs and timestamped application event logs
- **LLM-generated analysis**: opt-in report section that summarises findings (marked DRAFT)
- **Domain-agnostic config**: swap `config.py` to adapt the agent to any dataset and toolset
- **Structured tool outputs**: tools return JSON-serializable dicts (not strings) for composability; uses only stdlib (`statistics`) — no numpy dependency in tools

## Architecture

```mermaid
graph LR
    A[analyze] -->|local tool| B[execute]
    A -->|deep_analysis| C[reason]
    B --> D[followup]
    C --> D
    D -->|iterations remaining| A
    D -->|max iterations reached| E[END]
```

### Two-model routing pattern

| Role       | Default Model   | Why                                                           |
|------------|-----------------|---------------------------------------------------------------|
| Classify   | gpt-4.1-mini    | Non-reasoning, fast, cheap, Responses API compatible, routes via native tool calling |
| Reason     | gpt-5           | Handles `deep_analysis` — complex reasoning, 4K output budget |

The **classify** call uses `tool_choice="required"`, `parallel_tool_calls=False`, and `max_output_tokens=200`. Using a non-reasoning model (`gpt-4.1-mini`) avoids the reasoning output block overhead that reasoning models (gpt-5-mini, o-series) emit even with `effort="low"` — this overhead can exhaust low output budgets and cause silent fallbacks to `deep_analysis`. Local tools (`get_sales_statistics`, `get_quarter_data`, `compare_quarters`) execute in Python with no LLM call. Only `deep_analysis` invokes the reason model with `max_output_tokens=4000`.

Tools follow [OpenAI function calling best practices](https://developers.openai.com/api/docs/guides/function-calling): each has typed parameters with descriptions, enums for categorical values, and `additionalProperties: false` for strict schema enforcement.

## Supported Models

Any [Azure AI Foundry](https://ai.azure.com/catalog/models) deployment name works. The table below shows tested and recommended configurations.

### Reasoning models (emit reasoning tokens)

These models produce internal chain-of-thought reasoning tokens. Use them as the **reason** model for `deep_analysis`.

| Model | Provider | API Surface (`--api`) | Reasoning visibility | Notes |
|-------|----------|----------------------|---------------------|-------|
| gpt-5 | Azure OpenAI | `responses` | ✅ Visible via `reasoning_tokens` | **Default reason model**. Best quality + reasoning transparency |
| gpt-5-mini | Azure OpenAI | `responses` | ✅ Visible | Cheaper; note output block overhead on classify calls |
| o4-mini | Azure OpenAI | `responses` | ✅ Visible + reasoning summary | State-of-the-art code/science reasoning |
| o3 | Azure OpenAI | `responses` | ✅ Visible + reasoning summary | Full agentic tool use, multimodal |
| o3-mini | Azure OpenAI | `responses` | ✅ Visible | Faster/cheaper than o3 |
| o1 | Azure OpenAI | `responses` | ✅ Visible | First-gen reasoning model |
| Phi-4-reasoning | Microsoft | `chat` | ❌ Internal (`<think>` in text) | 14B params, competitive with 70B models |
| Phi-4-reasoning-plus | Microsoft | `chat` | ❌ Internal | RL-enhanced, ~50% longer reasoning traces |
| Phi-4-mini-reasoning | Microsoft | `chat` | ❌ Internal | Compact, resource-constrained environments |
| DeepSeek-R1 | DeepSeek | `chat` | ❌ Internal | 671B MoE, top-tier open-weight reasoning |
| Kimi-K2-Thinking | Moonshot AI | `chat` | ❌ Internal (0 via Chat API) | 1T MoE / 32B active, 256K context |

### Non-reasoning models (no reasoning tokens)

Use these as the **classify** model or for non-reasoning tasks.

| Model | Provider | API Surface (`--api`) | Recommended role |
|-------|----------|----------------------|-----------------|
| gpt-4.1-mini | Azure OpenAI | `responses` | **classify** (default) — fast, cheap, 0 reasoning tokens |
| gpt-4.1 | Azure OpenAI | `responses` | classify or reason (high quality, non-reasoning) |
| gpt-5-nano | Azure OpenAI | `responses` | classify (cheapest) |
| DeepSeek-V3.2 | DeepSeek | `chat` | reason (non-reasoning, fast) |
| Mistral-Large-2411 | Mistral AI | `chat` | reason |
| Llama-3.3-70B-Instruct | Meta | `chat` | reason |

Use `--api responses` for Azure OpenAI GPT/o-series models (supports `reasoning.effort`, `tool_choice`, `parallel_tool_calls`). Use `--api chat` for all other models via the Chat Completions API. See the [Azure AI Foundry Model Catalog](https://ai.azure.com/catalog/models) for the latest availability.

## Quick Start

```bash
git clone https://github.com/henrybravo/langgraph-foundry-performance-lab.git
cd langgraph-foundry-performance-lab
cp .env.example .env   # then fill in AZURE_AI_ENDPOINT and AZURE_AI_API_KEY
uv venv --python=3.12 .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
```

Run the agent:

```bash
python sales_rep_agent.py "What is the sales summary?"
```

## CLI Reference

### `sales_rep_agent.py`

```
python sales_rep_agent.py [OPTIONS] [QUESTION]
```

| Flag                  | Default                    | Description                                                                 |
|-----------------------|----------------------------|-----------------------------------------------------------------------------|
| `QUESTION`            | Percentile question        | Positional argument — the sales analysis question to ask                    |
| `--model`             | `gpt-5`                   | Deployment name for reasoning/analysis                                      |
| `--classify-model`    | `gpt-4.1-mini`            | Deployment name for classification/routing                                  |
| `--api`               | `responses`                | API surface: `responses` (Azure OpenAI GPT) or `chat` (all models)          |
| `--stream`            | off                        | Enable streaming to measure time to first token (TTFT)                      |
| `--debug`             | off                        | Log API responses (JSONL) and app events to `logs/`                         |
| `--runs`              | `1`                        | Run N times and print latency statistics                                    |
| `--max-iterations`    | `1`                        | Max followup loop iterations (1–3)                                          |
| `--endpoint`          | `$AZURE_AI_ENDPOINT`       | Azure AI endpoint URL                                                       |
| `--version`           |                            | Print version and exit                                                      |
| `--help`              | | |

### `test_sales_rep_agent.py`

```
python test_sales_rep_agent.py [OPTIONS]
```

| Flag                  | Default                    | Description                                                                 |
|-----------------------|----------------------------|-----------------------------------------------------------------------------|
| `--model`             | `gpt-5`                   | Deployment name for reasoning/analysis                                      |
| `--classify-model`    | `gpt-4.1-mini`            | Deployment name for classification/routing                                  |
| `--variant`           | baseline                   | Classifier variant: `v1_optimized_tool_calling`, `v2_structured_output`, `v3_confidence_routing` |
| `--runs-per-case`     | `10`                       | Number of runs per test case for statistical rigor                          |
| `--delay`             | `1.0`                      | Seconds between runs to avoid rate-limit skew                               |
| `--cache-test`        | off                        | Run same prompt twice to validate prompt caching (`cached_tokens`)          |
| `--generate-analysis` | off                        | Append LLM-generated analysis to the report (marked DRAFT)                  |
| `--json`              | off                        | Emit structured JSON results alongside the markdown report                  |
| `--endpoint`          | `$AZURE_AI_ENDPOINT`       | Azure AI endpoint URL                                                       |
| `--help`              | | |

## Understanding the Output

The agent and test harness report several metrics per API call:

| Metric              | Description                                                                                      |
|---------------------|--------------------------------------------------------------------------------------------------|
| **Server latency**  | Time between `created_at` and `completed_at` on the API response object. Excludes network overhead. This is the primary metric used for p50/p95/p99 distributions. |
| **Wall-clock time** | `time.perf_counter()` elapsed time around the full API call. Includes network round-trip and client overhead. Reported as "subprocess elapsed" in the test harness. |
| **TTFT**            | Time to first token — measured in streaming mode (`--stream`) as the interval from call start to the first output delta event. |
| **Reasoning tokens**| Tokens consumed by the model's internal chain-of-thought (GPT-5, o-series). Counted in `output_tokens` and deducted from the available `max_output_tokens` budget. |
| **Cached tokens**   | Input tokens served from the server-side prompt cache (`input_tokens_details.cached_tokens`). Reduces latency and cost on repeated prompts. |
| **Capacity estimate**| The test harness computes theoretical agent runs per minute at a given TPM budget based on average total tokens per test case. |

## Customising the Scenario

All domain-specific data lives in `config.py`. The agent code (`sales_rep_agent.py`) imports from it and requires no changes.

To adapt the lab to a different domain:

1. **Replace `SALES_DATA`** with your own dataset (list, dict, or any structure your tools consume).
2. **Replace the tool functions** (`get_sales_statistics`, `get_quarter_data`, `compare_quarters`) with your own logic. Functions receive keyword arguments matching their schema and return a JSON-serializable `dict` (the agent serialises it automatically).
3. **Update `TOOL_DEFINITIONS`** to describe your new tools. Follow [OpenAI function calling best practices](https://developers.openai.com/api/docs/guides/function-calling): include parameter descriptions, use enums for categorical values, and set `additionalProperties: false`.
4. **Update `build_deep_analysis_context()`** to format your data as the context string passed to the reasoning model.
5. **Update `LOCAL_TOOLS` and `TOOL_FUNCTIONS`** dicts to register your new functions.

The `deep_analysis` tool definition should remain as the catch-all for complex requests.

## Classifier Variants

The `variants/` directory contains alternative classifier implementations for benchmarking different routing strategies. Each variant subclasses `AgentRunner` and overrides only the `_analyze_request` method, so the rest of the agent (execution, reasoning, instrumentation) is identical — making comparisons fair.

| Variant | Strategy | Expected Token Impact | Trade-off |
|---------|----------|----------------------|-----------|
| **baseline** (default) | 4 tool definitions + verbose system prompt | ~330 tokens/classify | Most extensible |
| `v1_optimized_tool_calling` | Minimal prompt + shorter descriptions + max_output_tokens=50 | ~240–250 tokens (~25% ↓) | Same architecture, less guidance |
| `v2_structured_output` | JSON schema enum, no tool definitions | ~100–130 tokens (~60% ↓) | Responses API only; less extensible |
| `v3_confidence_routing` | Single classify tool with action + confidence score | ~350 tokens (slight ↑) | Better accuracy on ambiguous queries |

See [classifier-development.md](classifier-development.md) for a step-by-step guide to building the classifier (migrating from single-model to two-model routing, adding new actions, testing).

### Running variants

```bash
# Via the test harness (recommended — generates comparison reports)
python test_sales_rep_agent.py --variant v1_optimized_tool_calling
python test_sales_rep_agent.py --variant v2_structured_output
python test_sales_rep_agent.py --variant v3_confidence_routing

python test_sales_rep_agent.py --variant v1_optimized_tool_calling --model o4-mini
python test_sales_rep_agent.py --variant v2_structured_output --model o4-mini
python test_sales_rep_agent.py --variant v3_confidence_routing --model o4-mini

python test_sales_rep_agent.py --variant v1_optimized_tool_calling --api chat --model Llama-3.3-70B-Instruct
python test_sales_rep_agent.py --variant v2_structured_output --api chat --model Llama-3.3-70B-Instruct
python test_sales_rep_agent.py --variant v3_confidence_routing --model Llama-3.3-70B-Instruct

python test_sales_rep_agent.py --variant v1_optimized_tool_calling --api chat --model Kimi-K2-thinking
python test_sales_rep_agent.py --variant v2_structured_output --api chat --model Kimi-K2-thinking
python test_sales_rep_agent.py --variant v3_confidence_routing --model Kimi-K2-thinking

# Standalone
python -m variants.v1_optimized_tool_calling "Show me sales trends"
python -m variants.v2_structured_output --model gpt-5 "Write a sales pitch"
python -m variants.v3_confidence_routing --runs 5 "What is the summary?"
```

### Comparing results

Run the baseline and each variant with the same `--runs-per-case` and compare the
classify token counts and latency distributions in the generated reports under `test-results/`.

## Test Harness

`test_sales_rep_agent.py` runs the agent in-process across four predefined test cases:

1. `"Show me the percentiles for sales performance"` — triggers `get_sales_statistics(metric="percentiles")`
2. `"What were the sales in 2024 Q3?"` — triggers `get_quarter_data(quarter=11)`
3. `"Compare 2022 Q1 to 2025 Q4"` — triggers `compare_quarters(from_quarter=1, to_quarter=16)`
4. `"Write a brief sales pitch highlighting our growth story..."` — triggers `deep_analysis`

Each test case runs N times (controlled by `--runs-per-case`). The harness parses JSONL logs from each run, extracts per-call metrics, and computes statistical distributions.

### Key flags

- **`--runs-per-case N`**: Controls statistical rigor. Higher values produce more stable p50/p95/p99 estimates. Default is 10.
- **`--cache-test`**: Runs the same prompt twice in sequence per test case to verify that the second call shows non-zero `cached_tokens`, validating server-side prompt caching.
- **`--generate-analysis`**: Calls the LLM after metrics collection to produce a written summary of results. The output is appended to the report and marked DRAFT to indicate it requires human review.

### Output

Reports are written to `test-results/`:
- `<model>-performance-report-<timestamp>.md` — markdown report with metrics tables
- `<model>-performance-report-<timestamp>.json` — structured data (with `--json`)

## GitHub Copilot Integration

This project includes a custom Copilot agent, reusable skills, and a prompt file for generating QA performance reports. These work across VS Code and the Copilot CLI with different levels of support.

### What's included

| File | Type | Description |
|------|------|-------------|
| `.github/agents/qa-report.agent.md` | Custom agent | QA performance analyst — read-only analysis tools + report writing |
| `.github/skills/benchmark-data-collection/SKILL.md` | Skill | How to find/parse test reports, API logs, and app logs |
| `.github/skills/token-budget-analysis/SKILL.md` | Skill | Token consumption tables, capacity math, cost optimization |
| `.github/skills/two-model-routing-analysis/SKILL.md` | Skill | Two-model routing architecture, accuracy evaluation, API surface comparison |
| `.github/prompts/qa-report.prompt.md` | Prompt | Quick-start entry point for generating a QA report |

### VS Code usage

The **QA Report** agent appears in the Copilot Chat agents dropdown. Select it and ask:

```
Generate a QA report from today's test runs
```

The agent uses `search`, `codebase`, `fetch`, and `editFiles` tools. Skills are auto-loaded when relevant. After the report is generated, a **"Fix Issues Found"** handoff button switches to the default agent for implementing fixes.

You can also invoke it via the prompt file — open `.github/prompts/qa-report.prompt.md` in Chat, and the `agent: QA Report` frontmatter wires them together.

### Copilot CLI usage

In the CLI, custom agents (`.agent.md`) are not loaded, but **skills are auto-loaded** based on relevance. The prompt file works as a self-contained task description:

```
Generate a QA performance report from today's benchmark test runs in this workspace
```

The CLI will auto-load relevant skills (`benchmark-data-collection`, `token-budget-analysis`, `two-model-routing-analysis`) based on the task description, injecting domain knowledge into the context. You can also explicitly invoke a skill:

```
Use the /benchmark-data-collection skill to gather metrics from test-results/ and logs/
```

### Platform support matrix

| Feature | VS Code | Copilot CLI |
|---------|:-------:|:-----------:|
| Custom agent (`.agent.md`) | ✅ Agents dropdown | ❌ Not supported |
| Skills (`SKILL.md`) | ✅ Auto-loaded | ✅ Auto-loaded |
| Prompt file (`.prompt.md`) | ✅ `agent:` field wires to agent | ✅ Works standalone (skills provide context) |
| Handoffs | ✅ "Fix Issues Found" button | ❌ Not supported |
| `/skills list` | ❌ | ✅ List loaded skills |

For more information, see [About agent skills](https://docs.github.com/en/copilot/concepts/agents/about-agent-skills) and [Custom agents in VS Code](https://code.visualstudio.com/docs/copilot/customization/custom-agents).

## Related Projects

| Project | Description |
|---------|-------------|
| [LangSmith](https://github.com/langchain-ai/langsmith-sdk) | LangChain's tracing, evaluation, and monitoring platform for LLM applications — native LangGraph integration |
| [Langfuse](https://github.com/langfuse/langfuse) | Open-source LLM observability with tracing, prompt management, and evaluation scoring |
| [promptfoo](https://github.com/promptfoo/promptfoo) | Open-source LLM testing and red-teaming — batch A/B prompt evaluation with CI/CD integration |
| [BFCL](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | Berkeley Function Calling Leaderboard — the standard benchmark for LLM tool-use accuracy |
| [OpenAI Function Calling Best Practices](https://developers.openai.com/api/docs/guides/function-calling) | Official guide for tool definitions, schemas, and `tool_choice` — this lab follows these patterns |

## Contributing

Contributions are welcome. Open an issue to discuss bugs or feature ideas, or submit a pull request with your changes.

## License

This project is licensed under the [MIT License](LICENSE).
