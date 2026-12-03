"""Explicit live two-turn smoke check for selected registry routes.

This script makes paid provider calls. It is never run by the offline suite.
No credentials, prompts, or generated text are written to its report.
"""

import argparse
import asyncio
import json
from contextlib import aclosing
from pathlib import Path

from thinker import model_stream
from thinker.registry.loader import load_catalog


async def check(selected):
    messages = []
    turns = []
    for index, text in enumerate(
        (
            "My fictional call sign is cedar. Acknowledge briefly.",
            "What call sign did I give you? Reply with the call sign only.",
        )
    ):
        messages.append({"role": "user", "parts": [{"type": "text", "text": text}]})
        packet = {
            "version": "0.4",
            "request_id": f"stream-smoke-{index}",
            "intent": "chat",
            "messages": messages,
            "instructions": {"max_output_tokens": 1024},
            "timeout_ms": 30000,
        }
        if selected.provider == "gemini":
            packet["routing"] = {"reasoning": {"effort": "none"}}
        fragments, terminal = [], None
        async with aclosing(
            model_stream(packet, route=selected, metrics=False)
        ) as stream:
            async for event in stream:
                if event["type"] == "text_delta":
                    fragments.append(event["text"])
                elif event["type"] == "result":
                    terminal = event["result"]
        passed = bool(
            terminal
            and terminal["status"] == "completed"
            and terminal.get("content") == "".join(fragments)
            and fragments
        )
        if index == 1:
            passed = passed and "cedar" in terminal.get("content", "").lower()
        turns.append(
            {
                "turn": index + 1,
                "passed": passed,
                "status": terminal.get("status") if terminal else "missing",
                "error_code": (
                    (terminal.get("error") or {}).get("code") if terminal else None
                ),
                "text_fragments": len(fragments),
                "usage": terminal.get("usage") if terminal else None,
            }
        )
        if not passed:
            break
        messages.append(
            {
                "role": "assistant",
                "parts": [{"type": "text", "text": terminal["content"]}],
            }
        )
    return {
        "route": selected.call_id,
        "model": selected.model_id,
        "protocol": selected.payload_style,
        "passed": len(turns) == 2 and all(t["passed"] for t in turns),
        "turns": turns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--route", action="append", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    catalog, _ = load_catalog(args.registry)
    selected = []
    for call_id in args.route:
        matches = [r for r in catalog.calls if r.call_id == call_id]
        if len(matches) != 1:
            parser.error("Every route must identify exactly one catalog entry")
        selected.append(matches[0])

    async def run():
        return await asyncio.gather(*(check(r) for r in selected))

    results = asyncio.run(run())
    report = {"live_provider_calls": True, "results": results}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
