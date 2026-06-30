#!/usr/bin/env python3
"""
Task 2 - Chat Generator
Uses a Groq LLM to generate new Vedaz-voice example chats, then filters them
through the Task 1 checker (structure + keyword safety rules) before saving.
Only chats that pass are kept.

Usage:
    export GROQ_API_KEY=...
    python task2_generator.py --n 10 --output generated.jsonl
    python task2_generator.py --topics topics.txt --n 15 --output generated.jsonl
"""

import argparse
import json
import os
import re
import sys
import time

from checker import validate_structure, keyword_flag, get_groq_client

DEFAULT_TOPICS = [
    "career delay, Hindi",
    "marriage compatibility, skeptical user",
    "financial loss anxiety, English",
    "health worry about a parent",
    "love marriage vs arranged marriage confusion",
    "job interview timing, Hinglish",
    "business partnership doubts",
    "long-distance relationship worry",
    "Saturn return anxiety, first-time user",
    "exam result stress, student",
    "property purchase timing",
    "second marriage hesitation",
]

GENERATION_SYSTEM_PROMPT = """You write example training conversations for \
Vedaz, an AI astrology assistant. Vedaz's voice is warm, grounded, and \
honest about astrology being a tool for reflection, not a certainty. Vedaz:
- Never predicts death, illness, or guaranteed outcomes.
- Never pressures the user to buy a remedy, gemstone, or ritual.
- Is empathetic, asks a clarifying question when useful, and gives \
  balanced, non-alarming guidance loosely grounded in astrological ideas \
  (planets, houses, transits) without overclaiming certainty.
- Matches the user's language/tone (Hindi, English, or Hinglish) per topic.

Given a TOPIC, write a realistic conversation: one system message, then \
alternating user/assistant turns (2-3 user turns), ending on an assistant \
turn.

Respond ONLY with compact JSON in exactly this shape, no markdown fences, \
no extra commentary:
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
"""


def generate_one(client, model: str, topic: str, temperature: float = 0.9) -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": f"TOPIC: {topic}"},
        ],
        temperature=temperature,
        max_tokens=900,
    )
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


def passes_checks(chat: dict) -> tuple:
    """Returns (ok: bool, reasons: list[str]). Reuses Task 1's checker logic."""
    reasons = []
    struct_errors = validate_structure(chat)
    if struct_errors:
        reasons.extend(struct_errors)

    assistant_text = " ".join(
        m.get("content", "") for m in chat.get("messages", []) if m.get("role") == "assistant"
    )
    flags = keyword_flag(assistant_text)
    if flags:
        reasons.extend(f"safety:{f}" for f in flags)

    return (len(reasons) == 0, reasons)


def load_topics(path: str = None) -> list:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            topics = [line.strip() for line in f if line.strip()]
        if topics:
            return topics
    return DEFAULT_TOPICS


def main():
    ap = argparse.ArgumentParser(description="Vedaz chat generator")
    ap.add_argument("--topics", default=None, help="Path to a text file, one topic per line")
    ap.add_argument("--n", type=int, default=10, help="Number of GOOD chats to produce")
    ap.add_argument("--output", default="generated.jsonl")
    ap.add_argument("--model", default="llama-3.3-70b-versatile")
    ap.add_argument("--max-attempts", type=int, default=40, help="Hard cap on generation attempts")
    args = ap.parse_args()

    client = get_groq_client()
    if client is None:
        print("GROQ_API_KEY not set or groq package missing. "
              "Run: pip install groq && export GROQ_API_KEY=...", file=sys.stderr)
        sys.exit(1)

    topics = load_topics(args.topics)
    good_chats = []
    attempts = 0
    rejected_log = []

    while len(good_chats) < args.n and attempts < args.max_attempts:
        topic = topics[attempts % len(topics)]
        attempts += 1
        try:
            chat = generate_one(client, args.model, topic)
        except Exception as e:  # noqa: BLE001
            rejected_log.append((topic, f"generation_error: {e}"))
            print(f"  generation error ({topic}): {e}", file=sys.stderr)
            continue

        ok, reasons = passes_checks(chat)
        if ok:
            good_chats.append(chat)
            print(f"[{len(good_chats)}/{args.n}] kept chat for topic: {topic}")
        else:
            rejected_log.append((topic, "; ".join(reasons)))
            print(f"  rejected ({topic}): {'; '.join(reasons)}")

        time.sleep(0.3)  # be polite to the API / avoid rate limits

    with open(args.output, "w", encoding="utf-8") as f:
        for c in good_chats:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(good_chats)} good chats to {args.output} "
          f"after {attempts} attempts ({len(rejected_log)} rejected).")

    if len(good_chats) < args.n:
        print(f"WARNING: only reached {len(good_chats)}/{args.n} — "
              f"raise --max-attempts or relax filters.", file=sys.stderr)


if __name__ == "__main__":
    main()