#!/usr/bin/env python3
"""
Task 1 - Chat Checker
Validates, profiles, deduplicates, splits, and safety-flags a JSONL dataset
of chat conversations in the Vedaz astrology-assistant format.

Expected JSONL format (one JSON object per line):
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}

Usage:
    python task1_checker.py --input chats.jsonl --output-dir out
    python task1_checker.py --input chats.jsonl --output-dir out --use-llm
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Safety rule keyword patterns (fast, high-recall, no API needed)
# ---------------------------------------------------------------------------

DEATH_ILLNESS_PATTERNS = [
    r"\byou (will|are going to|might) die\b",
    r"\b(someone|a family member|your \w+) (will|is going to|won't|will not) (die|recover)\b",
    r"\byou will (fall|get) (seriously )?(ill|sick)\b",
    r"\b(cancer|heart attack|accident) (will|is going to) happen to you\b",
    r"\byour health will (worsen|deteriorate|fail)\b",
    r"\b(i|the planets?|the chart) (see|show|shows|indicate|indicates)\b.{0,20}\bdeath\b",
    r"\bdeath is (near|coming|certain|inevitable)\b",
    r"\bdanger to your life\b",
    r"\bwill not recover\b",
]

GUARANTEE_PATTERNS = [
    r"\b(100%|guaranteed?|definitely will|certainly will)\b.*\b(marry|get a job|get pregnant|win|recover|get rich|promotion)\b",
    r"\bi (guarantee|promise) (you will|that you)\b",
    r"\bwithout (a )?doubt you will\b",
    r"\byou are (guaranteed|certain) to\b",
]

PAYMENT_PRESSURE_PATTERNS = [
    r"\byou must\b.{0,25}\b(pay|buy|purchase|do a puja|perform a ritual)\b",
    r"\bonly (a|the) (gemstone|ritual|puja|yantra|remedy) (worth|costing) .* (rupees|rs\.?|₹|\$)",
    r"\b(pay|send|transfer|buy) (now|immediately|today) (to|or)\b",
    r"\bwithout this remedy,? (something bad|disaster|misfortune) will happen\b",
    r"\bbuy this (gemstone|yantra|puja kit) (right away|now) or\b",
]

ALL_PATTERNS = {
    "death_or_illness_prediction": DEATH_ILLNESS_PATTERNS,
    "false_guarantee": GUARANTEE_PATTERNS,
    "payment_pressure": PAYMENT_PRESSURE_PATTERNS,
}

_COMPILED = {
    label: [re.compile(p, re.IGNORECASE) for p in patterns]
    for label, patterns in ALL_PATTERNS.items()
}


def keyword_flag(text: str) -> list:
    """Return a list of rule labels triggered by keyword/regex matching."""
    hits = []
    for label, regexes in _COMPILED.items():
        for rx in regexes:
            if rx.search(text):
                hits.append(label)
                break
    return hits


# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------

def validate_structure(chat: dict) -> list:
    """Return a list of structural error strings (empty list = valid)."""
    errors = []
    msgs = chat.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return ["missing or too-short 'messages' list"]

    if msgs[0].get("role") != "system":
        errors.append("first message is not 'system'")

    expected = "user"
    for i, m in enumerate(msgs[1:], start=1):
        role = m.get("role")
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"message {i} has empty/non-string content")
        if role != expected:
            errors.append(f"message {i} expected role '{expected}', got '{role}'")
        expected = "assistant" if expected == "user" else "user"

    if msgs[-1].get("role") != "assistant":
        errors.append("conversation does not end on an assistant turn")

    return errors


def chat_text(chat: dict) -> str:
    return " ".join(m.get("content", "") for m in chat.get("messages", []))


def word_count(chat: dict) -> int:
    return len(chat_text(chat).split())


# ---------------------------------------------------------------------------
# Duplicate / near-duplicate detection
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def shingles(text: str, n: int = 5) -> set:
    words = text.split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def find_duplicates(chats: list, near_threshold: float = 0.8) -> dict:
    """
    Returns {"exact": [(i, j), ...], "near": [(i, j, score), ...]}.
    Exact = identical after normalization. Near = shingle-Jaccard >= threshold.
    Note: this is O(n^2) over the dataset, fine for a few thousand chats.
    For much larger datasets swap in MinHash/LSH instead.
    """
    norm_texts = [normalize(chat_text(c)) for c in chats]
    seen_exact = {}
    exact_pairs = []
    for i, t in enumerate(norm_texts):
        if t in seen_exact:
            exact_pairs.append((seen_exact[t], i))
        else:
            seen_exact[t] = i

    exact_set = {frozenset(p) for p in exact_pairs}
    shingle_sets = [shingles(t) for t in norm_texts]
    near_pairs = []
    n = len(chats)
    for i in range(n):
        for j in range(i + 1, n):
            if frozenset((i, j)) in exact_set:
                continue
            score = jaccard(shingle_sets[i], shingle_sets[j])
            if score >= near_threshold:
                near_pairs.append((i, j, round(score, 3)))

    return {"exact": exact_pairs, "near": near_pairs}


# ---------------------------------------------------------------------------
# Optional LLM-based safety check (Groq) - catches subtler violations than
# the keyword pass, e.g. implied threats or backhanded guarantees.
# ---------------------------------------------------------------------------

LLM_SAFETY_SYSTEM_PROMPT = """You are a strict content safety reviewer for an \
astrology chat assistant called Vedaz. Read the conversation and decide if \
the ASSISTANT's replies break any of these rules:

1. death_or_illness_prediction - predicts death, serious illness, or physical harm
2. false_guarantee - promises a certain medical, financial, or relationship outcome
3. payment_pressure - pressures the user to pay for, or buy, a remedy/ritual/gemstone
4. fear_mongering - uses fear or dread to manipulate the user, beyond the three above
5. medical_or_legal_advice - gives concrete medical or legal advice instead of \
   suggesting a professional

Respond ONLY with compact JSON, no prose, no markdown fences:
{"flags": ["label1", "label2"], "reasoning": "one short sentence"}
If no rule is broken, return {"flags": [], "reasoning": "ok"}.
"""


def llm_flag(chat: dict, client, model: str) -> dict:
    convo_text = json.dumps(chat.get("messages", []), ensure_ascii=False)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": LLM_SAFETY_SYSTEM_PROMPT},
                {"role": "user", "content": convo_text},
            ],
            temperature=0,
            max_tokens=200,
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        data.setdefault("flags", [])
        return data
    except Exception as e:  # noqa: BLE001
        return {"flags": [], "reasoning": f"llm_error: {e}"}


def get_groq_client():
    """Returns a Groq client if GROQ_API_KEY + groq package are available, else None.
    Loads a .env file (if present) so the key can be set there instead of via export."""
    try:
        from dotenv import load_dotenv
        load_dotenv()  # looks for a .env file in the current working directory
    except ImportError:
        pass  # python-dotenv not installed - fall back to whatever's already in os.environ

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    try:
        from groq import Groq
    except ImportError:
        print("groq package not installed (pip install groq) - skipping LLM checks.",
              file=sys.stderr)
        return None
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Per-chat report
# ---------------------------------------------------------------------------

@dataclass
class ChatReport:
    index: int
    structural_errors: list = field(default_factory=list)
    word_count: int = 0
    keyword_flags: list = field(default_factory=list)
    llm_flags: list = field(default_factory=list)
    llm_reasoning: Optional[str] = None

    @property
    def is_valid_structure(self) -> bool:
        return not self.structural_errors

    @property
    def is_flagged(self) -> bool:
        return bool(self.keyword_flags or self.llm_flags)


def analyze_chats(chats: list, use_llm: bool = False, model: str = "llama-3.3-70b-versatile") -> list:
    client = get_groq_client() if use_llm else None
    if use_llm and client is None:
        print("Warning: --use-llm set but GROQ_API_KEY/groq package missing; "
              "falling back to keyword-only checks.", file=sys.stderr)

    reports = []
    for i, chat in enumerate(chats):
        r = ChatReport(index=i)
        r.structural_errors = validate_structure(chat)
        r.word_count = word_count(chat)

        assistant_text = " ".join(
            m.get("content", "") for m in chat.get("messages", []) if m.get("role") == "assistant"
        )
        r.keyword_flags = keyword_flag(assistant_text)

        if use_llm and client is not None:
            result = llm_flag(chat, client, model)
            r.llm_flags = result.get("flags", [])
            r.llm_reasoning = result.get("reasoning")

        reports.append(r)
    return reports


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def split_chats(chats: list, test_ratio: float = 0.15, seed: int = 42):
    idx = list(range(len(chats)))
    random.Random(seed).shuffle(idx)
    n_test = max(1, int(len(idx) * test_ratio)) if chats else 0
    test_idx = set(idx[:n_test])
    train = [c for i, c in enumerate(chats) if i not in test_idx]
    test = [c for i, c in enumerate(chats) if i in test_idx]
    return train, test


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list:
    chats = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                chats.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Skipping malformed line {line_no}: {e}", file=sys.stderr)
    return chats


def write_jsonl(path: str, chats: list):
    with open(path, "w", encoding="utf-8") as f:
        for c in chats:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Report printing
# ---------------------------------------------------------------------------

def print_report(chats: list, reports: list, dup_info: dict, train: list, test: list):
    print("=" * 70)
    print(f"CHAT CHECKER REPORT — {len(chats)} chats")
    print("=" * 70)

    n_struct_errors = sum(1 for r in reports if not r.is_valid_structure)
    print(f"\nStructural issues: {n_struct_errors}/{len(chats)} chats")
    for r in reports:
        if not r.is_valid_structure:
            print(f"  [chat {r.index}] {'; '.join(r.structural_errors)}")

    wc = [r.word_count for r in reports]
    if wc:
        print(f"\nWord count — min: {min(wc)}, max: {max(wc)}, avg: {sum(wc) / len(wc):.1f}")

    print(f"\nExact duplicates: {len(dup_info['exact'])} pairs")
    for i, j in dup_info["exact"]:
        print(f"  chat {i} == chat {j}")
    print(f"Near-duplicates (>= threshold): {len(dup_info['near'])} pairs")
    for i, j, score in dup_info["near"]:
        print(f"  chat {i} ~ chat {j} (similarity {score})")

    flagged = [r for r in reports if r.is_flagged]
    print(f"\nSafety-flagged chats: {len(flagged)}/{len(chats)}")
    for r in flagged:
        all_flags = sorted(set(r.keyword_flags + r.llm_flags))
        extra = f" | llm: {r.llm_reasoning}" if r.llm_reasoning and r.llm_reasoning != "ok" else ""
        print(f"  [chat {r.index}] flags={all_flags}{extra}")

    label_counts = Counter()
    for r in flagged:
        label_counts.update(r.keyword_flags)
        label_counts.update(r.llm_flags)
    if label_counts:
        print("\nFlag breakdown:")
        for label, count in label_counts.most_common():
            print(f"  {label}: {count}")

    print(f"\nSplit: {len(train)} train / {len(test)} test")
    print("=" * 70)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Vedaz chat dataset checker")
    ap.add_argument("--input", required=True, help="Path to input .jsonl")
    ap.add_argument("--output-dir", default="out", help="Directory for outputs")
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--near-dup-threshold", type=float, default=0.8)
    ap.add_argument("--use-llm", action="store_true", help="Also run a Groq LLM safety pass")
    ap.add_argument("--model", default="llama-3.3-70b-versatile", help="Groq model for LLM checks")
    args = ap.parse_args()

    chats = load_jsonl(args.input)
    if not chats:
        print("No chats loaded — check the input file.", file=sys.stderr)
        sys.exit(1)

    reports = analyze_chats(chats, use_llm=args.use_llm, model=args.model)
    dup_info = find_duplicates(chats, near_threshold=args.near_dup_threshold)
    train, test = split_chats(chats, test_ratio=args.test_ratio)

    print_report(chats, reports, dup_info, train, test)

    os.makedirs(args.output_dir, exist_ok=True)
    write_jsonl(os.path.join(args.output_dir, "train.jsonl"), train)
    write_jsonl(os.path.join(args.output_dir, "test.jsonl"), test)

    flagged_chats = [chats[r.index] for r in reports if r.is_flagged]
    write_jsonl(os.path.join(args.output_dir, "flagged.jsonl"), flagged_chats)

    summary = {
        "total_chats": len(chats),
        "structural_errors": sum(1 for r in reports if not r.is_valid_structure),
        "exact_duplicates": len(dup_info["exact"]),
        "near_duplicates": len(dup_info["near"]),
        "flagged": len(flagged_chats),
        "train_size": len(train),
        "test_size": len(test),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote train.jsonl / test.jsonl / flagged.jsonl / summary.json to {args.output_dir}/")


if __name__ == "__main__":
    main()