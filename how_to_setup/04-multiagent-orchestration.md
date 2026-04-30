# Step 07: Multi-Agent Orchestration

This guide explains how `scripts/orchestrator.py` works, the concepts behind it,
and how to apply the same pattern to other research tasks.

---

## Why Multi-Agent?

A single Claude conversation has a fixed context window.
When a task involves **many independent sub-problems**, routing each one to a
dedicated sub-agent lets you:

| Benefit | Detail |
|---------|--------|
| **Parallel execution** | Sub-agents run simultaneously → wall-clock time ÷ N |
| **Context isolation** | Each sub-agent's raw output doesn't pollute the main context |
| **Specialisation** | Sub-agents use a smaller/cheaper model; main agent focuses on synthesis |
| **Fault tolerance** | One sub-agent failure doesn't kill the whole run |

---

## Architecture of This Project

```
┌─────────────────────────────────────────────────────────┐
│  Main Agent  (claude-sonnet-4-6)                        │
│                                                         │
│  "Analyze prefix, cross_attn, adaLN and write report"   │
│                                                         │
│  Turn 1: calls analyze_experiment() × 3 in one turn    │
│  Turn 2: receives 3 tool_result blocks                  │
│  Turn 3: synthesises → final Obsidian Markdown          │
└────────────────────┬────────────────────────────────────┘
                     │ tool_use × 3  (parallel in Python)
          ┌──────────┼──────────┐
          ▼          ▼          ▼
   Sub-Agent A  Sub-Agent B  Sub-Agent C
   (haiku-4-5)  (haiku-4-5)  (haiku-4-5)
   "prefix"     "cross_attn" "adaLN"
        │            │            │
    JSON result  JSON result  JSON result
          └──────────┼──────────┘
                     │ tool_result × 3
                     ▼
             Main Agent synthesises
```

The main agent never sees raw log files. It only sees the **structured summaries**
returned by sub-agents, keeping its context small and focused.

---

## Core Mechanism: `tool_use` as Sub-Agent Dispatch

The Claude API uses **tool_use** blocks to let the model request external actions.
We hijack this to dispatch sub-agent calls:

```
1. We give Main Agent a tool: analyze_experiment(experiment_id)
2. Main Agent returns stop_reason="tool_use" with 1–3 tool_use blocks
3. Python executes EACH block by calling a real Claude sub-agent (in parallel)
4. Python sends the results back as tool_result blocks
5. Main Agent resumes and writes the final report
```

```python
# Simplified agentic loop
while True:
    response = client.messages.create(model=MAIN_MODEL, tools=tools, messages=messages)
    messages.append({"role": "assistant", "content": response.content})

    if response.stop_reason == "end_turn":
        return extract_text(response)          # final report

    if response.stop_reason == "tool_use":
        tool_uses = [b for b in response.content if b.type == "tool_use"]

        # ← KEY: run all tool calls in parallel
        with ThreadPoolExecutor(max_workers=len(tool_uses)) as pool:
            futures = {
                pool.submit(run_sub_agent, b.input["experiment_id"]): b.id
                for b in tool_uses
            }
            results = {futures[f]: f.result() for f in as_completed(futures)}

        # Feed results back so Main Agent can continue
        messages.append({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": tid, "content": json.dumps(r)}
                for tid, r in results.items()
            ]
        })
```

---

## Shell vs. Monitor — What They Mean Here

### Shell (Bash)

A **shell** is the process that executes your commands.
In Claude Code, every `Bash(...)` tool call opens a shell, runs the command,
and returns stdout + stderr.

```
Claude Code session
    └─ Bash("python train.py --config config/default.yaml")
            └─ spawns: /bin/bash -c "python train.py ..."
                            └─ Python process (training loop)
```

When you add `run_in_background=True`, the shell process is detached:
Claude Code gets a **task ID** immediately and the process keeps running.

```python
# Claude Code internal concept (not user code):
task_id = shell.run_background("python train.py ...")
# → returns immediately; training runs in /tmp/.../tasks/{task_id}.output
```

### Monitor

**Monitor** streams a command's stdout and fires a notification for each matching line.
It's how you observe a background shell process without blocking Claude's main loop.

```
Monitor(
    command = "tail -f train.log | grep --line-buffered 'val_loss'",
    timeout_ms = 3_600_000
)
# → you get a notification every time a val_loss line appears
```

The key difference:

| | Shell (Bash) | Monitor |
|--|--------------|---------|
| **Blocks** | Yes (unless run_in_background) | No — events arrive asynchronously |
| **Returns** | Exit code + full output when done | One notification per stdout line |
| **Use for** | Running commands, editing files | Watching long-running processes |

### How They Combine with Multi-Agent

In a multi-agent sweep:

```
Orchestrator (this Python process)
    │
    ├─ Bash run_in_background: python train.py --config prefix.yaml    → task A
    ├─ Bash run_in_background: python train.py --config cross_attn.yaml → task B
    ├─ Bash run_in_background: python train.py --config adaLN.yaml      → task C
    │
    └─ Monitor: tail -f taskA.output | grep "val_loss"
       Monitor: tail -f taskB.output | grep "val_loss"
       Monitor: tail -f taskC.output | grep "val_loss"
              ↓
    When all Monitors signal "completed", call orchestrator.py
```

This is what a fully parallel sweep would look like. The current `run_sweep.sh`
runs experiments sequentially (one GPU); adding parallelism requires multi-GPU
plus the background + monitor pattern.

---

## Prompt Caching

Sub-agents share the same system prompt. Sending the same 500-token system prompt
three times without caching costs 3× tokens. With `cache_control`:

```python
system = [
    {
        "type": "text",
        "text": SUB_SYSTEM,
        "cache_control": {"type": "ephemeral"},  # cache for 5 min TTL
    }
]
```

The first sub-agent call writes the cache; the next two are cache hits (~10× cheaper).
The main agent's system prompt is also cached across the multi-turn loop.

---

## Running the Orchestrator

```bash
# Set your API key
export ANTHROPIC_API_KEY="sk-ant-..."

# After training completes:
python scripts/orchestrator.py

# Analyze specific experiments only:
python scripts/orchestrator.py --only prefix cross_attn

# Full sweep (train + report):
bash scripts/run_sweep.sh
# → if ANTHROPIC_API_KEY is set, orchestrator.py runs automatically at the end
#   otherwise falls back to generate_report.py (static version)
```

Output: `obsidian_vault/experiments/conditioning_comparison_report.md`

---

## Adapting to a New Research Task

The orchestrator pattern generalises to any task where you can define:

1. **A decomposition**: what are the independent sub-tasks?
2. **A tool schema**: what does the main agent call to delegate each sub-task?
3. **A sub-agent prompt**: what should the sub-agent return (schema)?
4. **A synthesis prompt**: how should the main agent combine sub-results?

### Example: Literature Review

```python
tools = [{
    "name": "summarize_paper",
    "input_schema": {"properties": {"arxiv_id": {"type": "string"}}}
}]

# Sub-agent fetches abstract + key sections → returns structured summary JSON
# Main agent compares N papers → writes Obsidian synthesis note
```

### Example: Multi-Dataset Evaluation

```python
tools = [{
    "name": "evaluate_on_dataset",
    "input_schema": {"properties": {
        "dataset": {"type": "string", "enum": ["musiccaps", "audiocaps", "song_describer"]},
        "checkpoint": {"type": "string"}
    }}
}]
# Sub-agents run eval in parallel → main agent writes comparison table
```

---

## File Reference

| File | Role |
|------|------|
| `scripts/orchestrator.py` | Main multi-agent orchestrator (Claude API) |
| `scripts/generate_report.py` | Static fallback (no API key needed) |
| `scripts/run_sweep.sh` | Runs training then calls orchestrator |
| `sweep.config.yaml` | Experiment manifest (read by both scripts) |
