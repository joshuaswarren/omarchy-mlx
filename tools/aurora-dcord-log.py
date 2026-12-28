#!/usr/bin/env python3
"""Build a local G41 coordination log from a DiscordChatExporter JSON file.

By default, select bot accounts whose name or nickname starts with an Aurora
label (e.g. Aurora, aurora-builder, AuroraAgent). For a known roster, pass
--agent-id once per Discord author ID instead. Each run replaces the log with
the matching messages from this export. Summaries contain Discord text; keep
both the export and the generated JSONL private.
"""

import argparse
import json
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "paris/aurora-coordination-log.jsonl"
AURORA = re.compile(r"^aurora(?:bot|agent)?(?:[\s._-]|$)", re.IGNORECASE)
GOAL = re.compile(r"\bG41\b", re.IGNORECASE)
SUMMARY_LIMIT = 240


def is_aurora_bot(author):
    if author.get("isBot", author.get("bot")) is not True:
        return False
    return any(
        isinstance(name, str) and AURORA.match(name)
        for name in (author.get("name"), author.get("username"), author.get("nickname"))
    )


def summarize(content):
    text = " ".join(content.split())
    match = GOAL.search(text)
    if not match:
        return None
    # Keep the goal and some preceding context even in a long status report.
    start = min(match.start() - SUMMARY_LIMIT // 4, len(text) - SUMMARY_LIMIT)
    if start > 0:
        text = "…" + text[start + 1 :]
    if len(text) > SUMMARY_LIMIT:
        text = text[: SUMMARY_LIMIT - 1].rstrip() + "…"
    return text


def coordination_log(export, agent_ids=None):
    # DiscordChatExporter wraps messages; Discord API dumps can be bare arrays.
    messages = export.get("messages") if isinstance(export, dict) else export
    if not isinstance(messages, list):
        raise TypeError("expected a Discord messages array")

    roster = {str(value) for value in agent_ids or ()}
    if any(not re.fullmatch(r"[0-9]+", value) for value in roster):
        raise ValueError("--agent-id must be a numeric Discord author ID")

    rows = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise TypeError(f"messages[{index}]: expected a message object")
        author = message.get("author")
        content = message.get("content")
        if not isinstance(author, dict) or not isinstance(content, str):
            continue
        agent_id = str(author.get("id", ""))
        if roster:
            if agent_id not in roster:
                continue
        elif not is_aurora_bot(author):
            continue
        summary = summarize(content)
        if not summary:
            continue
        if not re.fullmatch(r"[0-9]+", agent_id):
            raise ValueError(f"messages[{index}]: invalid Discord author ID")
        try:
            timestamp = datetime.fromisoformat(message["timestamp"])
            if timestamp.tzinfo is None:
                raise ValueError
            timestamp = timestamp.astimezone(UTC)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError(f"messages[{index}]: expected a timestamp with an offset") from None
        rows.append((timestamp, agent_id, summary))

    rows.sort(key=lambda row: row[0])
    return [
        {"timestamp": timestamp.isoformat(), "agent_id": agent_id, "summary": summary}
        for timestamp, agent_id, summary in rows
    ]


def write_log(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete snapshot, with owner-only permissions.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "log.jsonl"
        tmp.touch(mode=0o600)
        with tmp.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Discord JSON export")
    parser.add_argument(
        "--agent-id", action="append", help="only include this author ID (repeatable)"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="output JSONL (default: paris/aurora-coordination-log.jsonl)",
    )
    args = parser.parse_args()
    try:
        if args.export.resolve() == args.output.resolve():
            parser.error("output must differ from the Discord export")
        with args.export.open(encoding="utf-8-sig") as source:
            rows = coordination_log(json.load(source), args.agent_id)
        write_log(args.output, rows)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(rows)} G41 messages to {args.output}")


if __name__ == "__main__":
    main()
