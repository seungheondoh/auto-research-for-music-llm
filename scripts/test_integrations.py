"""
Test Slack webhook and Obsidian vault connections independently of a training run.

Usage:
    source scripts/setup_env.sh
    python scripts/test_integrations.py

    # Or pass the webhook URL directly:
    python scripts/test_integrations.py --slack-url https://hooks.slack.com/...
    python scripts/test_integrations.py --obsidian-path /path/to/vault
    python scripts/test_integrations.py --slack-only
    python scripts/test_integrations.py --obsidian-only
"""
import os
import sys
import json
import datetime
import argparse


# ── Slack ─────────────────────────────────────────────────────────────────────

def test_slack(webhook_url: str) -> bool:
    try:
        import requests
    except ImportError:
        print("[Slack] ERROR: 'requests' not installed. Run: pip install requests")
        return False

    if not webhook_url:
        print("[Slack] ERROR: No webhook URL provided. Set SLACK_WEBHOOK_URL or use --slack-url")
        return False

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "blocks": [
            {
                "type": "header",
                "text": {"type": "plain_text", "text": "music-llm connection test"},
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        f"*Status:* Slack webhook connected\n"
                        f"*Time:* `{now}`\n"
                        f"*Project:* `music-llm-claude-lightning-slack-obsidian`"
                    ),
                },
            },
        ]
    }

    print(f"[Slack] Sending test message to {webhook_url[:50]}...")
    try:
        resp = requests.post(webhook_url, json=payload, timeout=10)
        resp.raise_for_status()
        print("[Slack] OK — message delivered. Check your Slack channel.")
        return True
    except Exception as e:
        print(f"[Slack] FAILED: {e}")
        return False


# ── Obsidian ──────────────────────────────────────────────────────────────────

def test_obsidian(vault_path: str) -> bool:
    experiments_dir = os.path.join(vault_path, "experiments")
    note_path = os.path.join(experiments_dir, "connection_test.md")

    print(f"[Obsidian] Writing test note to {note_path} ...")
    try:
        os.makedirs(experiments_dir, exist_ok=True)
    except OSError as e:
        print(f"[Obsidian] FAILED: Cannot create experiments dir: {e}")
        return False

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = "\n".join([
        "---",
        "tags: [ml, music-llm, test]",
        "status: test",
        f"created: {now}",
        "---",
        "",
        "# Obsidian Connection Test",
        "",
        f"> Written at `{now}` by `scripts/test_integrations.py`.",
        "",
        "If you can read this note in Obsidian, the integration is working correctly.",
        "",
        "## What this means",
        "",
        "- Training runs will auto-create `experiments/<model_name>.md`",
        "- Each validation epoch appends metrics and generated captions",
        "- Open Obsidian → vault path shown below → `experiments/` folder",
        "",
        f"**Vault path:** `{os.path.abspath(vault_path)}`",
    ])

    try:
        with open(note_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[Obsidian] OK — note written to {os.path.abspath(note_path)}")
        print(f"[Obsidian] Open Obsidian and look for: experiments/connection_test.md")
        return True
    except OSError as e:
        print(f"[Obsidian] FAILED: {e}")
        return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Test Slack and Obsidian integrations")
    parser.add_argument("--slack-url", default=None, help="Override SLACK_WEBHOOK_URL env var")
    parser.add_argument("--obsidian-path", default=None, help="Override OBSIDIAN_VAULT_PATH env var")
    parser.add_argument("--slack-only", action="store_true")
    parser.add_argument("--obsidian-only", action="store_true")
    args = parser.parse_args()

    slack_url = args.slack_url or os.environ.get("SLACK_WEBHOOK_URL", "")
    obsidian_path = args.obsidian_path or os.environ.get("OBSIDIAN_VAULT_PATH", "./obsidian_vault")

    run_slack = not args.obsidian_only
    run_obsidian = not args.slack_only

    results = {}

    if run_slack:
        print("─" * 50)
        results["slack"] = test_slack(slack_url)

    if run_obsidian:
        print("─" * 50)
        results["obsidian"] = test_obsidian(obsidian_path)

    print("─" * 50)
    all_ok = all(results.values())
    for name, ok in results.items():
        status = "OK" if ok else "FAILED"
        print(f"  {name:12} {status}")
    print("─" * 50)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
