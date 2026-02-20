# Classifier Development Guide
## From Single-Model Agent to Two-Model Routing with LangGraph and Azure AI Foundry

> **Scope:** This guide walks you through building the classifier node at the heart of a two-model routing agent. It assumes you have a working LangGraph agent that uses one model for everything and want to add intelligent, cost-effective routing.
>
> **Related reading:**
> - [README.md](README.md) — project setup, CLI reference, supported models
> - [classifier-recommendations.md](classifier-recommendations.md) — token-by-token cost analysis of the classify prompt
> - [classifier-conclusions.md](classifier-conclusions.md) — empirical benchmark results comparing three classifier techniques

---

## Contents

- [Why Add a Classifier?](#why-add-a-classifier)
- [Single Agent with Routing vs Multiple Agents](#single-agent-with-routing-vs-multiple-agents)
  - [What "agent" actually means](#what-agent-actually-means)
  - [The cost comparison](#the-cost-comparison)
  - [The decision rule](#the-decision-rule)
  - [When multiple agents are the right answer](#when-multiple-agents-are-the-right-answer)
  - [When routing is the right answer (this project)](#when-routing-is-the-right-answer-this-project)
  - [Visual decision guide](#visual-decision-guide)
- [The LangGraph Mental Model](#the-langgraph-mental-model)
  - [State](#state)
  - [Nodes](#nodes)
  - [Edges](#edges)
- [Building the Graph: Step by Step](#building-the-graph-step-by-step)
  - [Step 1 — Define Your State](#step-1--define-your-state)
  - [Step 2 — Build the Classify Node](#step-2--build-the-classify-node)
  - [Step 3 — Build the Routing Function](#step-3--build-the-routing-function)
  - [Step 4 — Build the Remaining Nodes](#step-4--build-the-remaining-nodes)
  - [Step 5 — Wire the Graph](#step-5--wire-the-graph)
- [Choosing a Classification Technique](#choosing-a-classification-technique)
  - [Option A: Native Tool Calling (Baseline + V1)](#option-a-native-tool-calling-baseline--v1)
  - [Option B: Structured Output Enum (V2 — lowest token cost)](#option-b-structured-output-enum-v2--lowest-token-cost)
  - [Option C: Confidence Routing (V3 — best observability)](#option-c-confidence-routing-v3--best-observability)
- [Choosing a Classify Model](#choosing-a-classify-model)
  - [Reasoning models are not suitable for classification](#reasoning-models-are-not-suitable-for-classification)
  - [Recommended model hierarchy for classify](#recommended-model-hierarchy-for-classify)
- [Writing Defensive Classify Code](#writing-defensive-classify-code)
- [Migrating from a Single-Model Agent](#migrating-from-a-single-model-agent)
  - [Migration checklist](#migration-checklist)
- [Extending the Action Set](#extending-the-action-set)
- [Testing the Classifier](#testing-the-classifier)
- [Architecture Map of This Project](#architecture-map-of-this-project)
- [References](#references)

---

## Why Add a Classifier?

A single-model agent sends every user request to your most capable (and most expensive) model. That is correct for complex tasks. It is wasteful for everything else.

Consider a sales analytics agent where users ask a mix of:
- "What is the sales summary?" — a lookup, 1 function call, no reasoning needed
- "Write a sales pitch for our Q3 results for an investor meeting" — complex creative reasoning

If both go to `gpt-5`, you pay for 2,000–3,000 reasoning tokens on a request that could be answered in 130 tokens by a Python function. In this lab, that is a **23× cost difference** for the same user-facing result.

The two-model pattern fixes this:

```
Every request  →  classify (cheap, fast, ~130 tokens)
                       │
              ┌────────┴────────────────┐
              │                         │
     Simple tool (Python,           Complex task
     deterministic, 0 LLM tokens)  (expensive model,
                                    only when needed)
```

The classifier call cost is ~130 tokens every time. The expensive call fires only for genuinely complex tasks. If 80% of your traffic is simple queries, this pattern cuts your average per-request LLM cost by 80%.

---

## Single Agent with Routing vs Multiple Agents

A natural follow-up question when adding a classifier is: "Why not just have separate specialist agents — a summary agent, a trends agent, a pitch-writing agent?" This section explains when routing wins, when multiple agents win, and how to tell the difference.

### What "agent" actually means

The word is overloaded. In LangGraph specifically, a true agent has:
- Its own planning loop (can call tools, observe results, and decide what to do next)
- Its own context/state (not directly shared with the caller)
- At least one additional LLM call to act as the coordinator

A **routing node** in this project is not an agent — it is a Python function that writes a string to the state. An **execute node** is not an agent — it calls a Python function directly. Even the **reason node** is not an agent — it makes a single LLM call and returns. None of them have a planning loop.

This distinction matters for cost and complexity decisions.

### The cost comparison

| Approach | Calls per simple query | Calls per complex query | Extra overhead |
|----------|----------------------|------------------------|----------------|
| **Single agent + routing (this project)** | 1 (classify only) | 2 (classify + reason) | None — in-process |
| **Multi-agent with supervisor** | 2+ (supervisor LLM decides which agent to call, then the agent calls) | 3+ (supervisor + agent + possible sub-calls) | Network roundtrip, serialisation, separate context init per agent |

For a request like "What is the sales summary?", the routing approach costs ~130 tokens (one classify call, then a Python function). A supervisor-pattern multi-agent approach would cost a supervisor LLM call (~300–500 tokens) plus the summary agent's call (~300–500 tokens) — **5–8× more tokens for the same result**.

### The decision rule

> **Add a second agent when the work inside a node needs its own planning loop.**  
> Do not add an agent when the work is a single deterministic function or a single LLM call.

Concretely:

```
Does the node need to...                             Use
─────────────────────────────────────────────────────────────────────
Call a Python function (no LLM)?                  → execute node
Make a single LLM call and return the result?     → reason node (like this project)
Call tools, observe results, then decide again?   → add an agent / subgraph
Coordinate two or more independent sub-tasks?     → multi-agent supervisor
Run sub-tasks in parallel?                        → LangGraph Send() / map-reduce
```

### When multiple agents are the right answer

Multiple agents make sense when these conditions apply:

1. **The sub-task has its own tool-calling loop.** If your `deep_analysis` node needs to search the web, then read a document, then decide whether to search again — that is a planning loop and deserves its own agent/subgraph.

2. **Sub-tasks are genuinely independent and can run in parallel.** If a user asks "compare our sales to competitors and write a pitch", you could run a data-retrieval agent and a writing agent concurrently. LangGraph's `Send()` API supports this.

3. **Domain specialists need true context isolation.** A compliance agent that must never see raw PII, or a code execution agent with its own sandbox, benefits from process-level isolation that a separate agent provides.

4. **Different teams own different capabilities.** Multiple agents map cleanly to team boundaries in large organisations. A routing node in a shared codebase does not.

5. **You need independent retry and fault tolerance per workstream.** An agent can be retried independently of others. A node in a shared graph is harder to partially retry.

### When routing is the right answer (this project)

- The actions are **enumerable and stable** — you can list all of them at design time
- The "tools" are **deterministic Python functions** or **single LLM calls** with no planning loop
- Traffic is **latency-sensitive** — adding a supervisor LLM call adds 1–3s per request
- **Observability is centralised** — one graph trace per request, not a tree of agent traces to correlate
- **Cost matters** — every token in the supervisor call is pure overhead for the routing decision

This project's `deep_analysis` node is the boundary: it makes one LLM call with `max_output_tokens=4000`. If you found yourself needing `deep_analysis` to also search the web, retrieve documents, or call external APIs before answering — that is the signal to promote it from a node to a subgraph or a full agent.

### Visual decision guide

```
New capability needed?
       │
       ▼
Does it need to call tools and observe results
before deciding what to do next?
       │
   No  ├──────────────────────────────────────────► Add a node
       │                                             (Python function or single LLM call)
  Yes  ▼
Does it share context and state with the rest
of the current agent?
       │
  Yes  ├──────────────────────────────────────────► Add a subgraph
       │                                             (nested LangGraph StateGraph)
   No  ▼
Does it need process isolation or independent
fault tolerance?
       │
   No  ├──────────────────────────────────────────► Add a subgraph agent
       │                                             (compiled graph invoked as a node)
  Yes  ▼
        ► Add a separate agent
            (independent process, own state,
            communicate via API or message bus)
```

> **Reference:** [LangChain — Multi-agent architectures](https://docs.langchain.com/oss/python/langchain/multi-agent) | [LangGraph multi-agent patterns](https://deepwiki.com/langchain-ai/langgraph-101/6-multi-agent-patterns) | [LangGraph in practice — orchestrating multi-agent systems](https://bix-tech.com/langgraph-in-practice-orchestrating-multiagent-systems-and-distributed-ai-flows-at-scale/)

---

## The LangGraph Mental Model

Before writing code, understand the three primitives LangGraph gives you.

### State

The **state** is a `TypedDict` that flows between every node. It is the sole means of communication — nodes read from it and write to it. Keep it minimal: only the fields your nodes actually need.

```python
from typing import TypedDict

class State(TypedDict):
    user_input: str    # written once at entry
    action: str        # written by classify, read by route
    result: str        # written by execute or reason
    response: str      # final output to the user
    iterations: int    # loop counter
```

> **Reference:** [LangGraph — Use the Graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api) | [LangGraph State Architecture](https://deepwiki.com/langchain-ai/langgraph-gen-py/4-langgraph-state-architecture)

### Nodes

**Nodes** are plain Python functions (or methods) with signature `(state: State) -> State`. They receive the current state, do work, and return an updated state. They should not communicate with each other directly — only through the state.

```python
def classify_node(state: State) -> State:
    # reads state["user_input"]
    # writes state["action"]
    return state

def execute_node(state: State) -> State:
    # reads state["action"]
    # writes state["result"]
    return state
```

### Edges

**Edges** connect nodes. A **conditional edge** is a function that reads the state and returns the name of the next node to execute. This is where routing lives.

```python
def route(state: State) -> str:
    if state["action"] in {"get_sales_statistics", "get_quarter_data", "compare_quarters"}:
        return "execute"      # fast Python tool
    elif state["action"] == "deep_analysis":
        return "reason"       # expensive LLM
    else:
        return END            # error or unknown
```

> **Reference:** [LangGraph Graph API — conditional edges](https://docs.langchain.com/oss/python/langgraph/graph-api) | [LangGraph Routing Tutorial](https://aiproduct.engineer/tutorials/langgraph-tutorial-graph-configuration-and-routing-unit-23-exercise-8)

---

## Building the Graph: Step by Step

### Step 1 — Define Your State

Start with the minimum state shape. Every field you add is carried through every node, so keep it lean.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, END

class State(TypedDict):
    user_input: str
    action: str      # set by classify node, consumed by routing function
    result: str
    response: str
    iterations: int
```

The `action` field is the key output of the classifier. The routing function reads it to decide which node runs next.

### Step 2 — Build the Classify Node

The classify node makes one LLM call and writes `state["action"]`. It should do nothing else. Separation of concerns matters here — the classify node does not execute tools, it does not format responses, it only selects the next action.

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<your-resource>.services.ai.azure.com/openai/v1/",
    api_key=os.getenv("AZURE_AI_API_KEY"),
)

TOOL_DEFINITIONS = [
    {
        "type": "function", "name": "get_sales_statistics",
        "description": "Return a sales statistic: percentiles, summary, trend, or bundle",
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "enum": ["percentiles", "summary", "trend", "bundle"],
                    "description": "The statistic to compute",
                },
            },
            "required": ["metric"], "additionalProperties": False,
        },
        "strict": True,
    },
    # ... other tools (get_quarter_data, compare_quarters) ...
    {
        "type": "function", "name": "deep_analysis",
        "description": "Complex reasoning, strategy, or anything beyond simple data lookups",
        "parameters": {"type": "object", "properties": {}, "required": [],
                       "additionalProperties": False},
        "strict": True,
    },
]

def classify_node(state: State) -> State:
    response = client.responses.create(
        model="gpt-4.1-mini",         # non-reasoning, fast, cheap
        input=[
            {"role": "system", "content": "You are a request router. Select exactly one tool."},
            {"role": "user",   "content": state["user_input"]},
        ],
        tools=TOOL_DEFINITIONS,
        tool_choice="required",        # model MUST select a tool
        parallel_tool_calls=False,     # prevent multi-tool ambiguity
        max_output_tokens=150,
    )

    # Extract the selected tool name
    tool_calls = [
        block for block in response.output
        if getattr(block, "type", None) == "function_call"
    ]
    state["action"] = tool_calls[0].name if tool_calls else "deep_analysis"
    return state
```

**Why these parameters matter:**

| Parameter | Value | Why |
|-----------|-------|-----|
| `tool_choice="required"` | required | Forces the model to select a tool; prevents conversational text output that wastes tokens |
| `parallel_tool_calls=False` | False | Prevents the model returning `get_sales_statistics + get_quarter_data` when it should route to `deep_analysis` |
| `max_output_tokens=150` | 150 | A tool name + `{}` arguments costs ~50 tokens. 150 leaves headroom without padding the context |

> **Reference:** [Azure OpenAI — Function Calling](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/function-calling?view=foundry-classic) | [Azure AI Foundry — Tool Best Practices](https://learn.microsoft.com/en-us/azure/ai-foundry/agents/concepts/tool-best-practice?view=foundry)

### Step 3 — Build the Routing Function

The routing function is a pure Python function — no LLM call, no I/O. It reads `state["action"]` and returns the name of the next node.

```python
LOCAL_TOOLS = {"get_sales_statistics", "get_quarter_data", "compare_quarters"}

def route(state: State) -> str:
    action = state["action"]
    if action in LOCAL_TOOLS:
        return "execute"
    if action == "deep_analysis":
        return "reason"
    return END
```

This function is passed to `graph.add_conditional_edges()`. LangGraph calls it after the classify node completes and routes execution accordingly.

### Step 4 — Build the Remaining Nodes

The execute node runs a local Python function (no LLM). Tool functions return structured dicts, which the agent serialises to JSON:

```python
import json

TOOL_FUNCTIONS = {
    "get_sales_statistics": lambda metric="summary": {"metric": metric, "min": 67000, "max": 143000},
    "get_quarter_data":     lambda quarter=1: {"quarter": quarter, "sales": 95000},
    "compare_quarters":     lambda from_quarter=1, to_quarter=4: {"delta": 12000, "pct": 14.2},
}

def execute_node(state: State) -> State:
    fn = TOOL_FUNCTIONS.get(state["action"])
    if fn:
        args = state.get("tool_args", {}) or {}
        result = fn(**args)
        state["result"] = json.dumps(result) if isinstance(result, dict) else str(result)
    else:
        state["result"] = "Unknown tool."
    state["response"] = state["result"]
    return state
```

The reason node invokes the expensive model only for complex tasks:

```python
def reason_node(state: State) -> State:
    response = client.responses.create(
        model="gpt-5",
        input=[
            {"role": "system", "content": "You are a senior sales analyst. ..."},
            {"role": "user",   "content": state["user_input"]},
        ],
        max_output_tokens=4000,
    )
    state["result"] = response.output_text.strip()
    state["response"] = state["result"]
    return state
```

### Step 5 — Wire the Graph

```python
from langgraph.graph import StateGraph, END

graph = StateGraph(State)

# Register nodes
graph.add_node("classify", classify_node)
graph.add_node("execute",  execute_node)
graph.add_node("reason",   reason_node)

# Entry point
graph.set_entry_point("classify")

# Routing: after classify, call route() to decide next node
graph.add_conditional_edges(
    "classify",
    route,
    {
        "execute": "execute",
        "reason":  "reason",
        END:       END,
    }
)

# Terminal edges
graph.add_edge("execute", END)
graph.add_edge("reason",  END)

app = graph.compile()
```

Run it:

```python
result = app.invoke({
    "user_input": "What is the sales summary?",
    "action": "", "result": "", "response": "", "iterations": 0,
})
print(result["response"])  # min=67K, max=143K, avg=98K
```

> **Reference:** [LangGraph overview and quickstart](https://docs.langchain.com/oss/python/langgraph/overview) | [LangGraph GitHub](https://github.com/langchain-ai/langgraph)

---

## Choosing a Classification Technique

Once your graph is wired, you have three implementation choices for the classify node itself. All three are implemented in the `variants/` directory of this project so you can benchmark them.

### Option A: Native Tool Calling (Baseline + V1)

**How it works:** Define your actions as tool schemas. The model reads the tool `description` fields to understand each action, then selects one via `function_call`.

```python
# The model reads these descriptions to decide
TOOLS = [
    {"type": "function", "name": "get_sales_statistics",
     "description": "Return a sales statistic: percentiles, summary, trend, or bundle",
     "parameters": {"type": "object", "properties": {"metric": {"type": "string",
      "enum": ["percentiles", "summary", "trend", "bundle"]}}, "required": ["metric"]}, ...},
    {"type": "function", "name": "deep_analysis",
     "description": "Complex reasoning, strategy, or anything beyond simple data lookups", ...},
]

response = client.responses.create(
    model="gpt-4.1-mini",
    input=[system_message, user_message],
    tools=TOOLS,
    tool_choice="required",
    parallel_tool_calls=False,
    max_output_tokens=150,
)
action = response.output[0].name  # the selected function name
```

**When to use:** Default choice for most agents. Adding a new action requires only a new tool definition — no other code changes. Works with both Responses API and Chat Completions API.

**Token cost:** ~115–135 tokens per classify call. The tool definitions contribute ~120 tokens; the system prompt ~8 tokens.

> **Reference:** [Azure AI Foundry — Function Calling workshop](https://microsoft.github.io/build-your-first-agent-with-azure-ai-agent-service-workshop/lab-1-function_calling/)

---

### Option B: Structured Output Enum (V2 — lowest token cost)

**How it works:** Replace all tool definitions with a `json_schema` enum. The model is constrained by a context-free grammar to output only one of the defined values.

```python
SCHEMA = {
    "type": "json_schema", "name": "classification", "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["get_sales_statistics", "get_quarter_data",
                         "compare_quarters", "deep_analysis"]
            }
        },
        "required": ["action"],
        "additionalProperties": False,
    }
}

# System prompt must carry the semantic guidance — no tool descriptions here
SYSTEM = (
    "Classify the user request into exactly one action.\n"
    "- get_sales_statistics: percentile, summary, or trend queries\n"
    "- get_quarter_data: data for a specific quarter\n"
    "- compare_quarters: compare two quarters\n"
    "- deep_analysis: complex reasoning, strategy, creative writing, or anything else"
)

response = client.responses.create(
    model="gpt-4.1-mini",
    input=[{"role": "system", "content": SYSTEM},
           {"role": "user",   "content": state["user_input"]}],
    text={"format": SCHEMA},
    max_output_tokens=150,
)

import json
action = json.loads(response.output_text)["action"]
```

**When to use:** High-volume classifiers where every token matters. Also useful when you want to guarantee the model cannot return anything outside the defined actions.

**Token cost:** ~115–126 tokens per classify call. Eliminates ~120 tokens of tool definitions; the action description system prompt adds ~40 tokens back.

**Tradeoff:** Adding a new action requires editing both the enum and the system prompt. Responses API only (Chat Completions uses `response_format` instead of `text.format`).

> **Reference:** [Azure OpenAI — Structured Outputs](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/structured-outputs?view=foundry-classic) | [OpenAI — Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs/) | [Vellum — When to use function calling vs structured outputs](https://www.vellum.ai/blog/when-should-i-use-function-calling-structured-outputs-or-json-mode)

---

### Option C: Confidence Routing (V3 — best observability)

**How it works:** Use a single `classify` tool with two parameters: `action` (enum) and `confidence` (float 0–1). Fall back to `deep_analysis` when the model expresses low confidence.

```python
CLASSIFY_TOOL = {
    "type": "function", "name": "classify", "strict": True,
    "description": "Route the user request to the best action.",
    "parameters": {
        "type": "object",
        "properties": {
            "action":     {"type": "string",  "enum": [...]},
            "confidence": {"type": "number",  "description": "0.0 to 1.0"},
        },
        "required": ["action", "confidence"],
        "additionalProperties": False,
    }
}

tool_calls = response.output[0]   # function_call block
args = json.loads(tool_calls.arguments)
action     = args.get("action", "deep_analysis")
confidence = float(args.get("confidence", 0.0))

if confidence < 0.7:
    action = "deep_analysis"  # safe fallback for uncertain requests
```

**When to use:** Production agents where you want to monitor routing quality. The confidence score is an observable signal: you can alert when it drops, use it to identify gaps in your action set, and detect model degradation over time.

**Important limitation:** The confidence gate only catches *ambiguous* queries. If the model is confidently wrong (e.g., "Write a sales pitch" → `summarize_sales`, confidence=0.90), the gate does not trigger. Semantic action descriptions in the system prompt are still required for routing accuracy.

**Token cost:** ~190–210 tokens per classify call. The single tool schema is ~70 tokens; the system prompt with action descriptions adds ~65 tokens.

> **Reference:** [LangGraph best practices — minimal state, confidence routing](https://dev.to/irubtsov/three-langgraph-agent-patterns-that-replaced-hundreds-of-lines-of-glue-code-3a21)

---

## Choosing a Classify Model

The classify model fires on **every user request**. Model selection has a direct, compounding effect on cost and latency.

### Reasoning models are not suitable for classification

Reasoning models (`gpt-5`, `gpt-5-mini`, `o1`, `o3`, `o4`) are designed for multi-step problem solving. Routing is a single-step classification task. Using a reasoning model here causes:

1. **Output block overhead:** The Azure AI Foundry Responses API always emits a reasoning output block before the function call. This overhead (~9 tokens) consumes your `max_output_tokens` budget even when visible `reasoning_tokens=0`.
2. **Hidden reasoning tokens:** Reasoning models may consume tokens on internal chain-of-thought that are not reported in `output_tokens_details.reasoning_tokens`, silently exhausting low budgets.
3. **`status=incomplete` failures:** If the reasoning overhead exhausts the budget, the API returns an incomplete response with no tool call — triggering an expensive fallback.

### Recommended model hierarchy for classify

| Model | Reasoning | `max_output_tokens` floor | Best for |
|-------|-----------|--------------------------|----------|
| `gpt-4.1-nano` | No | 50 | Maximum throughput, lowest cost, benchmark first |
| **`gpt-4.1-mini`** | No | 50 | **Recommended default** — fast, reliable, Responses API |
| `gpt-4.1` | No | 50 | High accuracy requirements |
| `gpt-5-mini` | Yes | 150 | Avoid — reasoning overhead defeats the purpose |
| `gpt-5` | Yes | 200 | Never use for classify — overkill by a factor of 20× |

**Note on `reasoning` parameter:** `AgentRunner._call_llm()` in this project automatically strips the `reasoning` parameter for non-reasoning models (matched by prefix: `o1`, `o3`, `o4`, `gpt-5`). If you use a different SDK wrapper, ensure you don't pass `reasoning` to non-reasoning models — it will be silently ignored or cause an error depending on the model.

---

## Writing Defensive Classify Code

The classify node is the most failure-prone part of the agent. A classify failure causes routing to fall through to the expensive model, negating all cost savings. Defensive code is essential.

### Check `status` before reading output

```python
# Responses API returns "completed"; Chat Completions returns "stop" or "tool_calls"
OK_STATUSES = {"completed", "stop", "tool_calls"}
status = getattr(response, "status", None) or getattr(response.choices[0], "finish_reason", "unknown")
if status not in OK_STATUSES:
    # Log this — it means max_output_tokens is too low or the model hit a safety filter
    logger.warning(f"Classify call status={status} — falling back to deep_analysis")
    state["action"] = "deep_analysis"
    return state
```

### Handle empty tool calls

```python
tool_calls = [b for b in response.output if getattr(b, "type", None) == "function_call"]
if not tool_calls:
    # This happens when status=incomplete or the model generated text instead of a function call
    state["action"] = "deep_analysis"  # safe fallback
    return state
```

### Validate the returned action name

```python
VALID_ACTIONS = {"get_sales_statistics", "get_quarter_data", "compare_quarters", "deep_analysis"}

action = tool_calls[0].name
if action not in VALID_ACTIONS:
    # Model returned an unrecognized name — shouldn't happen with strict=True but guard anyway
    logger.warning(f"Unknown action '{action}' — falling back to deep_analysis")
    action = "deep_analysis"

state["action"] = action
```

### Log every classify call

```python
logger.debug(
    f"classify: model={model} action={action} "
    f"input_tokens={usage.input_tokens} output_tokens={usage.output_tokens} "
    f"status={status}"
)
```

The classify action distribution tells you whether the model is over-routing to `deep_analysis` (sign of classify failures or poor tool descriptions) or correctly distributing load.

---

## Migrating from a Single-Model Agent

If you have a single-model LangGraph agent and want to add two-model routing, follow these steps.

### Before: single-model agent

```
User → [reason node: gpt-5] → END
          ↑
      handles everything
```

```python
graph = StateGraph(State)
graph.add_node("reason", reason_node)
graph.set_entry_point("reason")
graph.add_edge("reason", END)
app = graph.compile()
```

### Migration checklist

**1. Add `action` to your state.**

```python
class State(TypedDict):
    user_input: str
    action: str     # new
    result: str
    response: str
    iterations: int
```

**2. Define tool schemas for each existing capability.**

Look at what your current single model does. For each distinct task type it handles, write a tool definition:

```python
# Before: the reason node did percentiles, summaries, trends, and analysis
# After: split into 4 actions with tool definitions

TOOL_DEFINITIONS = [
    {"type": "function", "name": "get_sales_statistics",
     "description": "Return a sales statistic: percentiles, summary, trend, or bundle",
     "parameters": {"type": "object", "properties": {"metric": {"type": "string",
      "enum": ["percentiles", "summary", "trend", "bundle"]}}, "required": ["metric"]}, ...},
    {"type": "function", "name": "deep_analysis",
     "description": "Complex reasoning, strategy, or anything beyond simple data lookups", ...},
    # ... others (get_quarter_data, compare_quarters) ...
]
```

**Write the description for `deep_analysis` last.** It should be the catch-all: "Complex reasoning, strategy, or anything beyond simple data lookups." Everything you cannot clearly define as a simple tool falls here. This ensures the existing behavior is preserved for complex queries even before you have fully categorized your workload.

**3. Build the classify node.** Use the code from [Step 2](#step-2--build-the-classify-node) above. Add `gpt-4.1-mini` to your Azure AI Foundry deployment.

**4. Build the execute node** for your simple/deterministic tools. These should return a JSON-serializable `dict` with no LLM call.

**5. Build the routing function.** Map each action name to either "execute" or "reason". All unrecognized actions → "reason" (safe default during migration).

**6. Rewire the graph:**

```python
graph = StateGraph(State)
graph.add_node("classify", classify_node)   # new
graph.add_node("execute",  execute_node)    # new
graph.add_node("reason",   reason_node)     # unchanged
graph.set_entry_point("classify")           # changed
graph.add_conditional_edges("classify", route, {"execute": "execute", "reason": "reason"})
graph.add_edge("execute", END)
graph.add_edge("reason", END)
app = graph.compile()
```

**7. Verify routing against your existing test queries.** Run your existing test suite against the new graph. Check:
- Each simple query routes to "execute" (1 API call, no LLM on execute)
- Each complex query routes to "reason" (2 API calls)
- The reason node output is unchanged from the single-model baseline

**8. Measure the savings.** Compare total tokens per request before and after. In this lab, simple queries dropped from ~3,000 tokens (gpt-5 doing everything) to ~131 tokens (gpt-4.1-mini classify only).

---

## Extending the Action Set

Adding a new tool to the classify→route→execute pipeline requires changes in three places:

### 1. Add the tool definition

```python
# In config.py (or wherever TOOL_DEFINITIONS lives)
TOOL_DEFINITIONS.append({
    "type": "function",
    "name": "forecast_sales",
    "description": "Project sales for next 1–4 quarters based on historical data",
    "parameters": {"type": "object", "properties": {}, "required": [],
                   "additionalProperties": False},
    "strict": True,
})
```

The description is what the classify model reads. Make it unambiguous and distinct from existing tools. The model uses these descriptions to decide routing — clarity here directly affects accuracy.

### 2. Implement the tool function

```python
# In config.py
def forecast_sales() -> str:
    # deterministic logic — no LLM needed
    return "Q1 forecast: 108K (+10%), Q2 forecast: 115K (+7%)"

TOOL_FUNCTIONS["forecast_sales"] = forecast_sales
LOCAL_TOOLS.add("forecast_sales")
```

### 3. No graph changes needed

Because the routing function checks `action in LOCAL_TOOLS`, and you added the new action to `LOCAL_TOOLS`, the graph routes correctly without modification. This is the extensibility advantage of the tool-calling approach (V1) over the structured output enum (V2).

---

## Testing the Classifier

Testing the classifier means testing both **token cost** and **routing accuracy**. The test harness (`test_sales_rep_agent.py`) automates both.

### Test routing accuracy manually

For each action in your set, write at least one test case that should trigger it, and one ambiguous case that should route to `deep_analysis`:

```python
# Cases that should route to local tools (1 API call each)
assert route_action("Show me the percentiles")   == "get_sales_statistics"
assert route_action("What were sales in Q5?")    == "get_quarter_data"
assert route_action("Compare Q1 to Q10")         == "compare_quarters"

# Cases that should route to deep_analysis (2 API calls)
assert route_action("Write a sales pitch for investors")   == "deep_analysis"
assert route_action("Recommend a strategy to grow Q3")     == "deep_analysis"
assert route_action("Compare our performance to industry") == "deep_analysis"
```

### Watch for classification failure modes

| Failure | Symptom | Root cause | Fix |
|---------|---------|------------|-----|
| Over-routing to `deep_analysis` | High API call count per run | `status=incomplete`, empty tool call, or missing semantic descriptions | Lower `max_output_tokens`, fix descriptions |
| Confident misroute | Wrong tool called with high confidence | Action names are ambiguous; model pattern-matches keywords | Add semantic descriptions to system prompt |
| Unexpected multi-tool | Two actions returned | `parallel_tool_calls=True` or not set | Set `parallel_tool_calls=False` |
| Parse failure (V2) | `json.JSONDecodeError` | `status=incomplete` or schema mismatch | Check `max_output_tokens`, verify schema |

### Run the statistical test harness

```bash
# Baseline: compare before/after migration
python test_sales_rep_agent.py --runs-per-case 10

# After adding V1 classify:
python test_sales_rep_agent.py --variant v1_optimized_tool_calling --runs-per-case 10

# Compare classify token counts in test-results/*.md
```

Look at the **Classify Call** section of the report. A working classifier shows:
- 1 API call per simple query
- 2 API calls per complex query (classify + reason)
- Classify input tokens stable across runs (same prompt = same tokens, deterministic)

> **Reference:** [Building a LangGraph Agent from Scratch (testing patterns)](https://towardsdatascience.com/building-a-langgraph-agent-from-scratch/)

---

## Architecture Map of This Project

This project's `AgentRunner` class implements the full pattern described above. The key methods map to this guide as follows:

| Guide section | `AgentRunner` method | File |
|---------------|---------------------|------|
| Classify node | `_analyze_request()` | `sales_rep_agent.py:351` |
| Execute node | `_execute_tool()` | `sales_rep_agent.py:399` |
| Reason node | `_deep_analysis_node()` | `sales_rep_agent.py:407` |
| Routing function | `_route_decision()` | `sales_rep_agent.py:457` |
| Graph wiring | `_build_graph()` | `sales_rep_agent.py:472` |
| Tool definitions | `TOOL_DEFINITIONS` | `config.py` |
| Tool functions | `TOOL_FUNCTIONS` | `config.py` |

The `variants/` directory contains three alternative implementations of `_analyze_request()` only — everything else is inherited unchanged. This isolation is intentional: it makes the comparison between classifier techniques fair.

---

## References

### LangGraph — Multi-agent
- [LangChain — Multi-agent architectures](https://docs.langchain.com/oss/python/langchain/multi-agent)
- [LangGraph multi-agent patterns (DeepWiki)](https://deepwiki.com/langchain-ai/langgraph-101/6-multi-agent-patterns)
- [LangGraph in practice — orchestrating multi-agent systems](https://bix-tech.com/langgraph-in-practice-orchestrating-multiagent-systems-and-distributed-ai-flows-at-scale/)
- [Three LangGraph Agent Patterns](https://dev.to/irubtsov/three-langgraph-agent-patterns-that-replaced-hundreds-of-lines-of-glue-code-3a21)

### LangGraph
- [LangGraph overview and quickstart](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph — Use the Graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)
- [LangGraph — Graph API reference (edges, conditional routing)](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph GitHub](https://github.com/langchain-ai/langgraph)
- [LangGraph Routing Tutorial](https://aiproduct.engineer/tutorials/langgraph-tutorial-graph-configuration-and-routing-unit-23-exercise-8)
- [Three LangGraph Agent Patterns](https://dev.to/irubtsov/three-langgraph-agent-patterns-that-replaced-hundreds-of-lines-of-glue-code-3a21)
- [LangGraph State Machines in Production](https://dev.to/jamesli/langgraph-state-machines-managing-complex-agent-task-flows-in-production-36f4)
- [Building a LangGraph Agent from Scratch (Towards Data Science)](https://towardsdatascience.com/building-a-langgraph-agent-from-scratch/)

### Azure AI Foundry
- [Azure AI Foundry — Function Calling with Agents](https://learn.microsoft.com/en-us/azure/ai-foundry/agents/how-to/tools/function-calling?view=foundry)
- [Azure AI Foundry — Tool Best Practices](https://learn.microsoft.com/en-us/azure/ai-foundry/agents/concepts/tool-best-practice?view=foundry)
- [Azure OpenAI — Function Calling (Foundry Models)](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/function-calling?view=foundry-classic)
- [Azure OpenAI — Structured Outputs](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/structured-outputs?view=foundry-classic)
- [Azure AI Foundry — Build Your First Agent Workshop](https://microsoft.github.io/build-your-first-agent-with-azure-ai-agent-service-workshop/lab-1-function_calling/)

### OpenAI
- [OpenAI — Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs/)
- [OpenAI — Structured Outputs samples](https://github.com/openai/openai-structured-outputs-samples)

### Design decisions
- [Vellum — Function Calling vs Structured Outputs vs JSON Mode](https://www.vellum.ai/blog/when-should-i-use-function-calling-structured-outputs-or-json-mode)
- [LangGraph cheatsheet — core concepts](https://sumanmichael.github.io/langgraph-cheatsheet/cheatsheet/core-concepts/)

---

*This guide documents the patterns implemented in this project. The variant implementations are in `variants/`; the benchmark results are in `test-results/`. See [classifier-conclusions.md](classifier-conclusions.md) for the empirical findings from running these variants against Azure AI Foundry.*
