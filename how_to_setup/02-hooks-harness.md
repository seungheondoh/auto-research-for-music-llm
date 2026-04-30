# Step 05: Claude Code Hooks & Harness

## Purpose

Claude Code hooks let you attach shell commands to IDE events (tool calls, session start/stop).
This turns Claude Code into a lightweight harness that reacts automatically when training starts,
checkpoints are saved, or a session ends.

---

## Hook Event Types

```
User / Claude invokes a tool
        │
        ▼
┌──────────────────┐
│  PreToolUse      │  ← runs before the tool (can block it)
└──────────────────┘
        │
        ▼
   Tool executes
        │
        ▼
┌──────────────────┐
│  PostToolUse     │  ← runs after the tool (side-effects)
└──────────────────┘
```

| Event | Timing | Common use |
|-------|--------|-----------|
| `PreToolUse` | Before tool runs | Validate state, block dangerous commands |
| `PostToolUse` | After tool runs | Send notifications, update dashboards |
| `Stop` | After Claude's response | Session summaries, cleanup |
| `SessionStart` | Session opens | Load environment, check prerequisites |

---

## This Project's Hook Configuration

File: `.claude/settings.json`

```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "jq -r '.tool_input.command' | grep -q 'train.py' && echo '{\"systemMessage\": \"Training started!\\n  Obsidian: ${OBSIDIAN_VAULT_PATH:-./obsidian_vault}/experiments/\\n  TensorBoard: tensorboard --logdir ./exp/llm/\"}' || true",
            "statusMessage": "Checking for training run..."
          }
        ]
      }
    ]
  }
}
```

**What this does:**
1. Fires after every `Bash` tool call.
2. Reads the command from stdin JSON (`jq -r '.tool_input.command'`).
3. If the command contains `train.py`, prints a reminder with the Obsidian path and TensorBoard command.

---

## Hook Input (stdin JSON)

```json
{
  "session_id": "abc123",
  "tool_name": "Bash",
  "tool_input": {
    "command": "python train.py --config config/default.yaml"
  }
}
```

---

## Hook Output (stdout JSON)

| Field | Effect |
|-------|--------|
| `systemMessage` | Text shown to the user in the Claude Code UI |
| `continue: false` | Stops further processing |
| `decision: "block"` | Blocks the tool call (PreToolUse only) |

---

## Useful Hook Ideas

### Pre-flight data check before training

```json
{
  "PreToolUse": [{
    "matcher": "Bash",
    "hooks": [{
      "type": "command",
      "command": "jq -r '.tool_input.command' | grep -q 'train.py' && { [ -d './data/json' ] || echo '{\"continue\": false, \"stopReason\": \"data/ not found. Run: bash scripts/fetch_data.sh\"}'; } || true"
    }]
  }]
}
```

### Session-end experiment summary

```json
{
  "Stop": [{
    "hooks": [{
      "type": "command",
      "command": "ls ./exp/llm/ 2>/dev/null | wc -l | xargs -I{} echo '{\"systemMessage\": \"{} experiments in ./exp/llm/\"}'"
    }]
  }]
}
```

---

## Settings File Precedence

```
~/.claude/settings.json          ← global (all projects)
.claude/settings.json            ← project shared (committed to git)
.claude/settings.local.json      ← personal override (gitignored)
```

Later files override earlier ones.

---

## Debugging Hooks

```bash
# Simulate hook input and check if it triggers
echo '{"tool_name":"Bash","tool_input":{"command":"python train.py --config config/default.yaml"}}' \
  | jq -r '.tool_input.command' \
  | grep -q 'train.py' && echo "TRIGGERED" || echo "NOT triggered"

# Validate the settings JSON
jq -e '.hooks.PostToolUse[].hooks[].command' .claude/settings.json
```
