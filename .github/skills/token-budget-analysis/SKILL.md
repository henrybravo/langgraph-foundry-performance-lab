---
name: token-budget-analysis
description: Guide for analyzing token consumption, cost differentials, and capacity planning at TPM limits. Use this when evaluating token budgets, cost optimization, or scaling agent workloads.
---

# Token Budget Analysis

Use this skill when analyzing token consumption and capacity planning for agent workloads.

## Token consumption table

Build a per-model, per-test-case table with columns:

| Test | Question | Input Tokens | Output Tokens | Reasoning Tokens | Total Tokens | API Calls |

Include totals and local-tool average rows. Separate models into distinct tables.

## Cost differential

Compare local-tool runs vs deep_analysis runs:

- Local-tool calls use ~200–300 total tokens (1 API call: classify only)
- Deep analysis uses ~1,400–2,500 total tokens (2 API calls: classify + reason)
- Calculate the **multiplier**: `deep_tokens / local_avg_tokens`
- Note: reasoning tokens dominate deep_analysis output (GPT-5 showed 90%+ reasoning tokens)

## Capacity math at 400K TPM

Calculate theoretical max agent runs/minute at 400,000 tokens per minute:

1. **Local-tool-only**: `400,000 / avg_local_tokens`
2. **Deep-analysis-only**: `400,000 / avg_deep_tokens`
3. **Mixed workload** (80% local / 20% deep): `400,000 / (0.8 × local_avg + 0.2 × deep_avg)`

Apply formula: `TPM_needed = (local_runs × avg_local_tokens + deep_runs × avg_deep_tokens) × safety_margin`

## Best practices for token optimization

Each recommendation must cite actual data from the benchmark:

1. **Route by complexity** — local-tool calls are 5–12× cheaper than deep_analysis
2. **Set per-request token budgets** — `max_output_tokens=200` classify, `max_output_tokens=4000` deep
3. **Limit iterations** — `--max-iterations 1` keeps runs to single graph cycle
4. **Enable prompt caching** — check `cached_tokens` in logs; estimate savings from repeated tool schemas
5. **Optimize input tokens** — v1_optimized reduces input by ~30–35% vs baseline
6. **Plan TPM budget with model mix** — use weighted formula with safety margin
7. **Implement rate limiting** — separate budgets per model, exponential backoff for 429s
8. **Monitor token ratios** — track reasoning token percentage; spikes indicate prompt issues
