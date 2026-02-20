"""
Classifier variants for benchmarking different routing strategies.

See classifier-recommendations.md for the analysis behind these variants.

  v1_optimized_tool_calling  — Minimal prompt + shorter tool descriptions (~25% token reduction)
  v2_structured_output       — JSON schema enum replaces tool definitions (~60% token reduction)
  v3_confidence_routing      — Single classify tool with confidence score for fallback routing

Usage via test harness:
  python test_sales_rep_agent.py --variant v1_optimized_tool_calling
  python test_sales_rep_agent.py --variant v2_structured_output
  python test_sales_rep_agent.py --variant v3_confidence_routing

Or run standalone:
  python -m variants.v1_optimized_tool_calling "Show me sales trends"
"""

VARIANT_CHOICES = [
    "v1_optimized_tool_calling",
    "v2_structured_output",
    "v3_confidence_routing",
]
