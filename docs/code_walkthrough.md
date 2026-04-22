# Code Walkthrough: Agentic Battery Trader

This document provides a detailed, step-by-step walkthrough of the code execution path for a single run of the Agentic Battery Trader pipeline.

---

## 1. CLI Entry and Data Ingestion ([main.py](file:///d:/Desktop/git/agentic-battery-trader-repo/main.py))

Execution begins when a user runs the application via the CLI:
```bash
python main.py data/BLYTHB1_20260126.csv
```

1.  **Argument Parsing**: The script uses `argparse` to read the input CSV path, output path options, and runtime configuration:
    - `--max-revisions` (default: `2`, from env `MAX_REVISIONS`)
    - `--approval-threshold` (default: **`8.5`**, from env `APPROVAL_THRESHOLD`)
    - `--quiet` (suppress per-agent trace)
    - `--dry-run` (validate CSV schema without calling any LLM)
2.  **Data Validation**: Calls [load_and_validate(csv_path)](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/tools.py#L39-L88) from `agent/tools.py`.
    - Checks for 8 required columns (`SCENARIO_NAME`, `SCHEDULE_TYPE`, `START_DATETIME`, `SOC`, `CHARGE_ENERGY`, `DISCHARGE_ENERGY`, `PRICE_ENERGY`, `REVENUE`).
    - Guarantees the presence of both `historical` and `perfect` scenarios and the `cleared` schedule type.
    - Converts numeric columns via `pd.to_numeric(errors="coerce")` and handles minor NaN artifacts via grouped forward-fill/back-fill (if < 5% of rows are affected).
3.  **Metadata Inference**: [_infer_metadata()](file:///d:/Desktop/git/agentic-battery-trader-repo/main.py#L32-L51) extracts a battery ID and date string from the CSV filename and first row.
4.  **Pipeline Execution**: Invokes `run_pipeline_sync()` from `agent/orchestrator.py`, passing the validated DataFrame.

---

## 2. Agent Orchestration ([orchestrator.py](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/orchestrator.py))

The orchestrator drives the entire 4-agent system. It is an `async` function that the synchronous wrapper `run_pipeline_sync()` runs via `asyncio.run()` (or a `ThreadPoolExecutor` if already inside an event loop, e.g., Jupyter).

### Phase 1: Parallel Analysis
- The orchestrator uses `loop.run_in_executor(None, ...)` to submit `run_analyst()` and `run_market()` as **synchronous functions in separate threads** from the default `ThreadPoolExecutor`.
- It then awaits both via `asyncio.gather(analyst_task, market_task)`.
- This means the agents are **not** native async coroutines — they are blocking synchronous functions running in parallel threads.

### Phase 2: Merging and Drafting
- Once both agents complete, the Orchestrator takes their `.findings` dicts and passes them to the Writer Agent via `write_report()`.

### Phase 3: Critic Revision Loop
- The Orchestrator enters a `for attempt in range(max_revisions + 1)` loop.
- On each iteration, `evaluate_report()` is called. If the Critic approves, the loop breaks. If not, and if revisions remain, the draft is sent to `revise_report()` for the Writer to fix.
- After the loop, the final draft, scores, and metadata are packaged into a [PipelineResult](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/orchestrator.py#L40-L72) dataclass.

---

## 3. The ReAct Loop ([agent.py](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/agent.py))

Both the Analyst and Market agents use a shared [_react_loop()](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/agent.py#L70-L173) implementation.

1.  **Client Setup**: [_make_openai_client(agent_name)](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/agent.py#L53-L67) creates an OpenAI-compatible client by resolving config from environment variables → `config.yaml` → built-in defaults (via `agent/config.py`).
2.  **Reasoning and Acting**:
    - The LLM returns a response containing one or more `tool_calls`.
    - The loop extracts the `tool_name` and `arguments`, then calls the agent-specific dispatch function.
    - Each agent has its own scoped dispatcher that only allows its own tool set (Analyst: 4 tools, Market: 2 tools).
    - The tool output (a JSON summary string) is appended back to the conversation as a `tool` role message.
3.  **Termination Conditions**:
    - `finish_reason == "stop"` or no `tool_calls` in the response → return final text.
    - `max_iterations` reached (Analyst: **8**, Market: **5**) → a forced "produce your final output now" user message is injected, and one last LLM call is made without tools.
4.  **Output Parsing**: Both agents use `_parse_findings()` to extract the JSON dict from the LLM's final text, stripping any markdown code fences if present.

---

## 4. Drafting the Report ([writer_agent.py](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/writer_agent.py))

In Phase 2, the Orchestrator passes the merged JSON findings from both agents to the Writer Agent.

1.  **Synthesis**: The Writer Agent makes a **single LLM call** (`temperature=0.2`) with zero access to data tools.
2.  **Constraint Enforcement**: Its system prompt (in `prompts.py`) instructs it to:
    - Use *only* the numbers present in the provided JSON findings.
    - Follow a strict Markdown output template with sections: Financial Summary, Primary Driver, Secondary Factor, and Recommendations.
    - Make recommendations operationally specific with concrete numbers, thresholds, and timing.
3.  **Revision Support**: If the Critic requests changes, `revise_report()` is called with the original draft, the `revision_request` string, and the original findings for re-grounding.

---

## 5. Quality Assurance and Validation ([critic_agent.py](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/critic_agent.py))

Before the user ever sees the report, it is evaluated by the Critic Agent.

### Step 1: Deterministic Grounding Check (no LLM)
- [run_grounding_check()](file:///d:/Desktop/git/agentic-battery-trader-repo/agent/critic_agent.py#L84-L112) builds a "ground truth" dict of key numbers from the analyst and market findings.
- `_extract_numbers()` strips currency symbols (`$`) and commas, then extracts every numerical value from the Markdown text using regex.
- Each ground-truth number is checked: does any number in the report match within a **2% relative tolerance** (`_GROUNDING_TOLERANCE = 0.02`)?
- Returns two lists: `issues` (missing/hallucinated numbers) and `verified` (confirmed correct).

### Step 2: LLM Quality Scoring
- The Critic LLM (`temperature=0.0`) evaluates the report across three dimensions, each scored 0–10:
  - **Recommendation Specificity**: Are recommendations concrete with numbers/thresholds?
  - **Driver Accuracy**: Are primary and secondary drivers causally correct?
  - **Trader Usefulness**: Can a trader act on this report today?
- **Important**: The inputs are truncated to fit context windows: report text is capped at **4,500 chars**, analyst findings at **2,000 chars**, and market findings at **1,500 chars** (see `critic_agent.py:178-180`).
- The response is requested as a strict JSON object. If `json_mode_supported` is `false` in the LLM config (e.g., for Ollama), an explicit "respond only in JSON" instruction is appended to the system prompt.

### Step 3: Decision Logic
The final decision is `REVISE` if **any** of three conditions hold:
1. There are grounding issues (hallucinated or missing numbers)
2. The average LLM score is below the threshold
3. The LLM's own `decision` field says "REVISE"

If all three pass, the decision is `APPROVE`.

---

## 6. Output Delivery ([main.py](file:///d:/Desktop/git/agentic-battery-trader-repo/main.py#L127-L167))

Upon Critic approval (or max revisions reached):

1.  **Markdown Report**: The final text is appended with a run metadata footer (timestamp, pipeline info, eval score, revision count, tool call count, elapsed time) and saved to `output/report_<BATTERY>_<DATE>.md`.
2.  **Visualization Dashboard**: [visualize()](file:///d:/Desktop/git/agentic-battery-trader-repo/scripts/visualize.py) from `scripts/visualize.py` generates a matplotlib PNG dashboard (`vis_*.png`) showing Price vs. SOC for immediate visual context.
3.  **Console Output**: The full report is also printed to stdout.
