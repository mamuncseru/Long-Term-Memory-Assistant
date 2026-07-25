"""Command line interface: `python -m memassist <command>`."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from memassist.assistant import Assistant
from memassist.config import load_settings
from memassist.decay import DecayEngine
from memassist.retrieve import render_memory_block


def _assistant() -> Assistant:
    settings = load_settings()
    settings.ensure_dirs()
    return Assistant.build(settings)


def cmd_chat(args: argparse.Namespace) -> int:
    """Interactive conversation with memory loaded at the start."""
    assistant = _assistant()
    conversation = assistant.begin(user_id=args.user, title=args.title)

    if conversation.memories:
        print("── memories loaded ──")
        for memory in conversation.memories:
            print(f"  {memory.rank}. {memory.fact.text}  [{memory.why}]")
    else:
        print("── no memories yet ──")
    print("Type your message, or /quit to end and consolidate.\n")

    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not message:
            continue
        if message in ("/quit", "/exit"):
            break
        if message == "/memories":
            print(conversation.memory_block or "(nothing recalled)")
            continue
        print(f"assistant> {assistant.say(conversation, message)}\n")

    result = assistant.end(conversation)
    if result is not None:
        print(f"\n── consolidated ── {result.stats}")
    return 0


def cmd_memories(args: argparse.Namespace) -> int:
    """List what the assistant currently knows."""
    assistant = _assistant()
    statuses = None if args.all else ["active"]
    facts = assistant.semantic.list_facts(statuses=statuses)

    if not facts:
        print("no memories stored")
        return 0

    for fact in sorted(facts, key=lambda f: f.importance, reverse=True):
        flags = "".join(["📌" if fact.pinned else "", "" if fact.is_active else f" ({fact.status})"])
        print(
            f"[{fact.importance:.2f}] {fact.text}"
            f"  — {fact.kind}, seen {fact.reinforcement_count + 1}x{flags}"
        )
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    """Show what would be retrieved for a given message."""
    assistant = _assistant()
    memories = assistant.retriever.retrieve(args.query)
    print(render_memory_block(memories) or "(nothing relevant)")
    return 0


def cmd_consolidate(args: argparse.Namespace) -> int:
    """Consolidate every session that ended without being consolidated."""
    assistant = _assistant()
    results = assistant.consolidator.consolidate_pending()
    if not results:
        print("nothing pending")
    for result in results:
        print(f"{result.session_id}: {result.stats}")
    return 0


def cmd_forget(args: argparse.Namespace) -> int:
    """Show what decay will remove next, or run the sweep."""
    assistant = _assistant()
    engine = DecayEngine(assistant.semantic, assistant.ledger, assistant.settings)

    if args.run:
        report = engine.sweep()
        print(f"scanned {report.scanned}, retired {len(report.retired)}, protected {report.protected}")
        return 0

    preview = engine.preview(horizon_days=args.horizon)
    if not preview:
        print("nothing due to be forgotten")
    for entry in preview:
        print(
            f"{entry.days_remaining:7.1f} days  [{entry.decay_score:.3f}]  {entry.fact.text}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="memassist", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    chat = subparsers.add_parser("chat", help="talk to the assistant")
    chat.add_argument("--user", default="default")
    chat.add_argument("--title", default=None)
    chat.set_defaults(func=cmd_chat)

    memories = subparsers.add_parser("memories", help="list stored memories")
    memories.add_argument("--all", action="store_true", help="include retired and superseded")
    memories.set_defaults(func=cmd_memories)

    recall = subparsers.add_parser("recall", help="show what a message would recall")
    recall.add_argument("query")
    recall.set_defaults(func=cmd_recall)

    consolidate = subparsers.add_parser("consolidate", help="drain the consolidation queue")
    consolidate.set_defaults(func=cmd_consolidate)

    forget = subparsers.add_parser("forget", help="preview or run memory decay")
    forget.add_argument("--run", action="store_true", help="actually retire faded memories")
    forget.add_argument("--horizon", type=float, default=None, help="only show the next N days")
    forget.set_defaults(func=cmd_forget)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
