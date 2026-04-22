# Agentic Battery Trader — System Architecture

This document provides a complete architectural overview of the multi-agent pipeline orchestrated by `main.py` and `orchestrator.py`.
The system employs four specialized agents to ingest CSV data, perform targeted analysis using deterministic Python tools, synthesize the findings, and evaluate the drafted report in a closed-loop system before final output.

---

## High-Level Pipeline Flow

```mermaid
flowchart TD
    CSV["Battery Data CSV"] --> Validator["load_and_validate()"]
    Validator --> CLI["main.py CLI Entry"]
    CLI --> Orch["Orchestrator: run_pipeline_sync()"]

    Orch --> P1["Phase 1: Parallel Analysis via ThreadPoolExecutor"]

    P1 --> Analyst["Analyst Agent - run_analyst()"]
    P1 --> Market["Market Agent - run_market()"]

    Analyst --> Merge["Merge Findings Dicts"]
    Market --> Merge

    Merge --> P2["Phase 2: Writer Drafting"]
    P2 --> Writer["Writer Agent - write_report()"]
    Writer --> P3["Phase 3: Critic Revision Loop"]

    P3 --> Critic["Critic Agent - evaluate_report()"]
    Critic --> Decision{"Score >= threshold?"}

    Decision -- "Yes: APPROVE" --> Approve["Return PipelineResult"]
    Decision -- "No: REVISE" --> RevWriter["Send revision_request to Writer"]
    RevWriter --> Writer

    Approve --> Output["Save report .md + Generate dashboard .png"]
```

> [!IMPORTANT]
> **Threshold Note:** The CLI default approval threshold is **8.5/10** (set in `main.py` via `os.environ.get("APPROVAL_THRESHOLD", 8.5)`). The underlying `orchestrator.py` and `critic_agent.py` function signatures default to 7.5, but the CLI override of 8.5 takes precedence at runtime.

---

## Agent Detail: ReAct Tool Loops

The Analyst and Market agents both use the shared `_react_loop()` from `agent.py`. Each agent is run in a **thread pool executor** (`loop.run_in_executor(None, ...)`) and the orchestrator awaits both via `asyncio.gather()`. This means the agents execute as synchronous blocking functions in parallel threads, not as native async coroutines.

```mermaid
flowchart LR
    subgraph AnalystAgent ["Analyst Agent - 4 Tools, max 8 iterations"]
        AL["LLM"] --> T1["get_financial_summary"]
        AL --> T2["get_dispatch_comparison"]
        AL --> T3["analyze_soc_patterns"]
        AL --> T4["compare_dispatch_timing"]
        T1 --> AL
        T2 --> AL
        T3 --> AL
        T4 --> AL
    end

    subgraph MarketAgent ["Market Agent - 2 Tools, max 5 iterations"]
        ML["LLM"] --> T5["identify_high_price_intervals"]
        ML --> T6["get_price_forecast_accuracy"]
        T5 --> ML
        T6 --> ML
    end

    AnalystAgent --> Findings["Merged Findings JSON"]
    MarketAgent --> Findings
```

> [!NOTE]
> - Analyst Agent has `max_iterations=8` (see `analyst_agent.py:172`)
> - Market Agent has `max_iterations=5` (see `market_agent.py:154`)
> - Both agents parse the LLM's final text output into a JSON dict via `_parse_findings()`, which strips markdown fences and extracts the outermost `{...}` JSON object.

---

## Critic Dual-Evaluation Detail

```mermaid
flowchart TD
    Draft["Draft Report from Writer"] --> Critic["Critic: evaluate_report()"]

    Critic --> G["1. Deterministic Grounding Check"]
    Critic --> L["2. LLM Quality Scoring"]

    G --> GResult["Regex extracts numbers, compares to Findings within 2% tolerance"]
    L --> LResult["Scores: Specificity, Driver Accuracy, Usefulness - each 0 to 10"]

    GResult --> Combine["Combine Results"]
    LResult --> Combine

    Combine --> Check{"Grounding OK AND Avg >= threshold AND LLM says APPROVE?"}

    Check -- "All pass" --> Approved["APPROVE: Return PipelineResult"]
    Check -- "Any fail" --> RevReq["Generate targeted revision_request for Writer"]
```

> [!NOTE]
> The Critic's `evaluate_report()` combines **three** conditions for REVISE (not just two):
> 1. Grounding issues exist (hallucinated numbers)
> 2. Average LLM score is below the threshold
> 3. The LLM's own `decision` field says "REVISE"
>
> If **any** of these three are true, the draft is sent back for revision.

---

## Critic Revision Sequence

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant W as Writer
    participant C as Critic

    O->>W: analyst_findings + market_findings
    W-->>O: draft_v1

    loop Max 2 Revisions
        O->>C: evaluate draft + findings
        C-->>O: CriticResult with score and issues
        alt Score >= threshold AND Grounding OK
            O-->>O: APPROVE and exit loop
        else Score too low or Grounding failed
            O->>W: revise draft with revision_request
            W-->>O: revised draft
        end
    end
```

---

## Agent Responsibilities Summary

| Agent | File | Tools | Max Iterations | Output |
|-------|------|-------|----------------|--------|
| **Analyst** | `analyst_agent.py` | `get_financial_summary`, `get_dispatch_comparison`, `analyze_soc_patterns`, `compare_dispatch_timing` | 8 | Structured JSON findings dict |
| **Market** | `market_agent.py` | `identify_high_price_intervals`, `get_price_forecast_accuracy` | 5 | Structured JSON findings dict |
| **Writer** | `writer_agent.py` | None (single LLM call, temp=0.2) | N/A | Markdown report string |
| **Critic** | `critic_agent.py` | None (grounding rules + LLM judge, temp=0.0) | N/A | CriticResult with score + revision |
| **Orchestrator** | `orchestrator.py` | Coordinates all agents | N/A | PipelineResult dataclass |

## Data Tool Summary

| Tool | Trader Question It Answers |
|------|---------------------------|
| `get_financial_summary` | What is the total revenue gap and %? |
| `get_dispatch_comparison` | How did charge/discharge behaviour differ between scenarios? |
| `analyze_soc_patterns` | Was the battery at the wrong SOC when prices spiked? |
| `compare_dispatch_timing` | Where did Historical and Perfect move in opposite directions? |
| `identify_high_price_intervals` | Which specific market events caused the biggest losses? |
| `get_price_forecast_accuracy` | How biased was the price forecast — and in which direction? |

## LLM Configuration Hierarchy

The system supports three providers (`openrouter`, `openai`, `ollama`) with a layered config resolution:

```
Environment Variables (highest priority)
    ↓
config.yaml (project root)
    ↓
Built-in defaults (openrouter / gpt-4o)
```

Per-agent model overrides are supported via the `agents:` section in `config.yaml`.
