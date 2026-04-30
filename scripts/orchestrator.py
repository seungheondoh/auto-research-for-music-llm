"""
Multi-agent orchestrator for the conditioning comparison sweep.

Architecture
------------
    Main Agent  (claude-sonnet-4-6)
        ├─ tool: analyze_experiment("prefix")     → Sub-Agent A  (claude-haiku-4-5)
        ├─ tool: analyze_experiment("cross_attn") → Sub-Agent B  (claude-haiku-4-5) ← parallel
        └─ tool: analyze_experiment("adaLN")      → Sub-Agent C  (claude-haiku-4-5)
                            ↓  all three results returned as tool_result
        Main Agent: synthesize → write Obsidian report

Key points
----------
- Main agent decides WHEN and HOW to call sub-agents via tool_use.
- Multiple tool_use blocks in a single assistant turn → executed in parallel.
- Sub-agents are stateless: they receive data, return JSON, nothing more.
- Prompt caching (cache_control) applied to system prompts to cut latency.

Usage
-----
    ANTHROPIC_API_KEY=sk-ant-... python scripts/orchestrator.py

    # After a specific experiment only
    ANTHROPIC_API_KEY=sk-ant-... python scripts/orchestrator.py --only prefix cross_attn
"""

import os
import re
import sys
import json
import yaml
import datetime
import argparse
import subprocess
import anthropic
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Config ────────────────────────────────────────────────────────────────────

ROOT        = Path(__file__).parent.parent
SWEEP_CFG   = ROOT / "sweep.config.yaml"
EXP_BASE    = ROOT / "exp" / "llm"

MAIN_MODEL  = "claude-sonnet-4-6"
SUB_MODEL   = "claude-haiku-4-5-20251001"


# ── Data helpers ──────────────────────────────────────────────────────────────

def parse_obsidian_metrics(note_path: Path) -> list[dict]:
    if not note_path.exists():
        return []
    rows = []
    in_table = False
    for line in note_path.read_text().splitlines():
        if "| Epoch | Step | Train Loss | Val Loss | LR |" in line:
            in_table = True
            continue
        if in_table and line.startswith("|") and "---" not in line:
            parts = [p.strip() for p in line.split("|")[1:-1]]
            if len(parts) >= 4:
                try:
                    rows.append({
                        "epoch":      int(parts[0]),
                        "step":       int(parts[1]),
                        "train_loss": float(parts[2]),
                        "val_loss":   float(parts[3]),
                        "lr":         parts[4] if len(parts) > 4 else "",
                    })
                except ValueError:
                    pass
        elif in_table and not line.startswith("|"):
            in_table = False
    return rows


def load_monitor_samples(exp_id: str, n: int = 3) -> list[dict]:
    monitor_dir = EXP_BASE / exp_id / "monitor"
    if not monitor_dir.exists():
        return []
    files = sorted(monitor_dir.glob("*.json"), key=lambda p: int(p.stem))
    samples = []
    for fp in files[-n:]:
        data = json.loads(fp.read_text())
        samples.append({"step": int(fp.stem), "output": data.get("output", "")})
    return samples


def load_experiment_data(exp_id: str, sweep_cfg: dict) -> dict:
    """Bundle all available data for one experiment."""
    vault = Path(sweep_cfg["report"]["vault_path"])
    note  = vault / "experiments" / f"{exp_id}.md"

    exp_meta = next(
        (e for e in sweep_cfg["experiments"] if e["id"] == exp_id), {}
    )
    metrics = parse_obsidian_metrics(note)
    samples = load_monitor_samples(exp_id)

    return {
        "experiment_id": exp_id,
        "conditioning_type": exp_meta.get("conditioning_type", exp_id),
        "description":       exp_meta.get("description", ""),
        "hypothesis":        exp_meta.get("hypothesis", ""),
        "extra_params":      exp_meta.get("extra_params", ""),
        "metrics":           metrics,
        "samples":           samples,
        "has_data":          bool(metrics),
    }


# ── Sub-agent ─────────────────────────────────────────────────────────────────

SUB_SYSTEM = """\
You are a machine learning experiment analyst specializing in audio-language models.

Analyze the training metrics and generated captions for one conditioning experiment.
Return ONLY a valid JSON object — no markdown fences, no extra text.

Schema:
{
  "experiment_id":       string,
  "best_val_loss":       float   (or null if no data),
  "final_val_loss":      float   (or null),
  "final_train_loss":    float   (or null),
  "convergence_trend":   "improving" | "plateaued" | "diverging" | "insufficient_data",
  "caption_quality":     "good" | "moderate" | "poor" | "no_samples",
  "caption_notes":       string  (1-2 sentences on caption quality),
  "key_observations":    [string, string, string],  // exactly 3 bullets
  "recommendation":      string  // one sentence on whether to scale this method
}
"""


def run_sub_agent(client: anthropic.Anthropic, exp_id: str, data: dict) -> dict:
    """Run a sub-agent that analyzes one experiment. Returns parsed JSON dict."""
    prompt = f"""Experiment ID: {exp_id}
Conditioning type: {data['conditioning_type']}
Extra parameters: {data['extra_params']}
Hypothesis: {data['hypothesis']}

Training metrics (epoch / step / train_loss / val_loss / lr):
{json.dumps(data['metrics'], indent=2) if data['metrics'] else 'No metrics recorded yet.'}

Generated caption samples (latest {len(data['samples'])}):
{json.dumps(data['samples'], indent=2) if data['samples'] else 'No samples yet.'}

Return the JSON analysis."""

    response = client.messages.create(
        model=SUB_MODEL,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SUB_SYSTEM,
                "cache_control": {"type": "ephemeral"},   # cache system prompt
            }
        ],
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()
    # Strip accidental ```json fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "experiment_id": exp_id,
            "error": "Sub-agent returned non-JSON",
            "raw": text[:500],
        }


# ── Main orchestrator ─────────────────────────────────────────────────────────

MAIN_SYSTEM = """\
You are a senior ML researcher leading an ablation study on audio conditioning methods
for music captioning. Three methods were trained for 1,000 steps on the Song Describer
dataset using a shared Qwen3-0.6B + LoRA (r=128) + MLP adapter backbone.

Your workflow:
1. Call analyze_experiment() for ALL THREE experiments. You may call all three in the
   SAME response (they will be executed in parallel by the framework).
2. After receiving all three sub-agent analyses, write a final comparative Obsidian
   Markdown report.

The Obsidian report must include:
  - YAML frontmatter (tags, status, best_method, best_val_loss)
  - Research question
  - Experimental setup table
  - Results summary table (method / best_val_loss / trend / recommendation)
  - Key findings per method (from sub-agent analyses)
  - Overall conclusion: which method to scale up and why
  - Next steps checklist

Return the complete Markdown as your final message (no surrounding fences).
"""


def build_tool_spec(experiment_ids: list[str]) -> list[dict]:
    return [
        {
            "name": "analyze_experiment",
            "description": (
                "Delegate analysis of one conditioning experiment to a specialized "
                "sub-agent. Returns a JSON object with metrics summary and observations."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "experiment_id": {
                        "type": "string",
                        "enum": experiment_ids,
                        "description": "Which experiment to analyze.",
                    }
                },
                "required": ["experiment_id"],
            },
        }
    ]


def run_orchestrator(only: list[str] | None = None) -> str:
    """
    Main agentic loop.
    Returns the final Markdown report string.
    """
    client_ai = anthropic.Anthropic()

    sweep_cfg      = yaml.safe_load(SWEEP_CFG.read_text())
    all_ids        = [e["id"] for e in sweep_cfg["experiments"]]
    experiment_ids = only if only else all_ids

    print(f"\n[orchestrator] Starting sweep analysis")
    print(f"  Main model : {MAIN_MODEL}")
    print(f"  Sub model  : {SUB_MODEL}")
    print(f"  Experiments: {experiment_ids}\n")

    # Pre-load all experiment data
    all_data = {eid: load_experiment_data(eid, sweep_cfg) for eid in experiment_ids}
    missing  = [eid for eid, d in all_data.items() if not d["has_data"]]
    if missing:
        print(f"  [warn] No metrics yet for: {missing}  (training may still be running)")

    tools    = build_tool_spec(experiment_ids)
    messages = [
        {
            "role": "user",
            "content": (
                f"Analyze the following conditioning experiments: {', '.join(experiment_ids)}. "
                "Call analyze_experiment() for all of them — you can call all in one turn — "
                "then write the final Obsidian report."
            ),
        }
    ]

    # ── Agentic loop ──────────────────────────────────────────────────────────
    iteration = 0
    while True:
        iteration += 1
        print(f"[orchestrator] Turn {iteration} → calling {MAIN_MODEL}...")

        response = client_ai.messages.create(
            model=MAIN_MODEL,
            max_tokens=4096,
            system=[
                {
                    "type": "text",
                    "text": MAIN_SYSTEM,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=messages,
            tools=tools,
        )

        # Append assistant turn
        messages.append({"role": "assistant", "content": response.content})

        # ── Done ──
        if response.stop_reason == "end_turn":
            final = next(
                (b.text for b in response.content if hasattr(b, "text")), ""
            )
            print(f"[orchestrator] Main agent finished (turn {iteration}).")
            return final

        # ── Tool calls → parallel sub-agents ──────────────────────────────────
        if response.stop_reason == "tool_use":
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            n = len(tool_uses)
            print(f"[orchestrator] Spawning {n} sub-agent(s) in parallel...")

            tool_results: dict[str, dict] = {}

            with ThreadPoolExecutor(max_workers=n) as pool:
                futures = {
                    pool.submit(
                        run_sub_agent,
                        client_ai,
                        block.input["experiment_id"],
                        all_data[block.input["experiment_id"]],
                    ): block.id
                    for block in tool_uses
                }
                for future in as_completed(futures):
                    tool_id = futures[future]
                    result  = future.result()
                    tool_results[tool_id] = result
                    eid = result.get("experiment_id", "?")
                    bv  = result.get("best_val_loss", "N/A")
                    print(f"  [sub-agent done] {eid}  best_val_loss={bv}")

            # Feed results back to main agent
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type":        "tool_result",
                        "tool_use_id": tid,
                        "content":     json.dumps(result, indent=2, ensure_ascii=False),
                    }
                    for tid, result in tool_results.items()
                ],
            })

        else:
            # Unexpected stop reason — bail out
            print(f"[orchestrator] Unexpected stop_reason: {response.stop_reason}")
            break

    return ""


# ── Write report to Obsidian ──────────────────────────────────────────────────

def write_report(report_md: str, sweep_cfg: dict) -> Path:
    vault     = Path(sweep_cfg["report"]["vault_path"])
    note_name = sweep_cfg["report"]["output_note"]
    out       = vault / "experiments" / f"{note_name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_md)
    print(f"[orchestrator] Report → {out}")

    # Git push
    try:
        subprocess.run(["git", "-C", str(vault), "add", str(out)],
                       check=True, capture_output=True)
        res = subprocess.run(["git", "-C", str(vault), "diff", "--cached", "--quiet"],
                             capture_output=True)
        if res.returncode != 0:
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            subprocess.run(
                ["git", "-C", str(vault), "commit", "-m",
                 f"[report] conditioning_comparison_multiagent — {now}"],
                check=True, capture_output=True,
            )
            subprocess.run(["git", "-C", str(vault), "push"],
                           check=True, capture_output=True)
            print("[orchestrator] Pushed to Obsidian git repo.")
    except subprocess.CalledProcessError as e:
        print(f"[orchestrator] git push skipped: {e.stderr.decode()[:100]}")

    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-agent conditioning comparison report")
    parser.add_argument(
        "--only", nargs="+", metavar="EXP_ID",
        help="Only analyze these experiment IDs (default: all)"
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[orchestrator] ERROR: ANTHROPIC_API_KEY not set.")
        sys.exit(1)

    sweep_cfg = yaml.safe_load(SWEEP_CFG.read_text())
    report_md = run_orchestrator(only=args.only)

    if report_md:
        out = write_report(report_md, sweep_cfg)
        print(f"\n[orchestrator] Done. Report at: {out}")
    else:
        print("[orchestrator] No report generated.")


if __name__ == "__main__":
    main()
