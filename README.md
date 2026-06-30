# Vedaz AI Engineer — Stage 2 Submission

Three scripts, one per task. All use the **Groq API** (`pip install groq`),
reading the key from the `GROQ_API_KEY` environment variable — no secrets in
the repo.


Default model is `llama-3.3-70b-versatile` (swap with `--model` /
`--assistant-model` / `--judge-model` if you'd rather use a different Groq
model, e.g. `llama-3.1-8b-instant` for speed).

A `sample_chats.jsonl` is included (4 good chats + 1 deliberately
rule-breaking chat) so you can run Task 1 immediately without any dataset
of your own.

---

## Task 1 — `checker.py`

```bash
python checker.py --input sample_chats.jsonl --output-dir out
python checker.py --input sample_chats.jsonl --output-dir out --use-llm   # adds an LLM safety pass
```

What it does:
- Validates structure: first message is `system`, then strictly alternating
  `user`/`assistant`, ending on `assistant`.
- Counts words per chat (min/max/avg).
- Finds exact duplicates (normalized text match) and near-duplicates
  (5-word shingle Jaccard similarity, default threshold 0.8, tunable with
  `--near-dup-threshold`).
- Splits into train/test (`--test-ratio`, default 0.15, seeded shuffle for
  reproducibility).
- Flags chats that break safety rules in three categories: death/illness
  predictions, false guarantees, payment pressure.
- Writes `train.jsonl`, `test.jsonl`, `flagged.jsonl`, `summary.json` to
  `--output-dir`.

**Why a hybrid detector (keyword regex + optional LLM pass), not just one:**
Regex is free, instant, deterministic, and catches the clearest violations
("you will die", "you must buy this gemstone now") — good for high-volume
first-pass filtering. But it's brittle: it misses paraphrases, sarcasm,
non-English phrasing, or subtler manipulation ("your future looks very
uncertain unless you act soon"). The optional `--use-llm` flag runs each
chat through a Groq model with a safety-reviewer prompt that returns
structured JSON flags, catching things regex can't. In practice I'd run
keyword checks on everything (cheap), and the LLM pass either on
everything if budget allows, or just on the chats keyword checks didn't
already catch, as a second opinion.

**Known blind spots:** the regex patterns are English-centric and tuned to
the exact phrasings I anticipated — a determined writer could phrase a
threat in a way that slips past both keyword rules and a single LLM pass
prompt. Near-duplicate detection (shingle Jaccard) is O(n²), fine here but
would need MinHash/LSH for tens of thousands of chats. With more time I'd
add: a labeled eval set to measure precision/recall of the flagging logic
itself, multilingual patterns (especially Hindi/Hinglish, since several
example topics are in Hindi), and an LLM-flag confidence score rather than
a binary flag.

---

## Task 2 — `generator.py`

```bash
python generator.py --n 10 --output generated.jsonl
python generator.py --topics topics.txt --n 15 --output generated.jsonl
```

What it does:
- Cycles through a topic list (`topics.txt` provided, or `--topics
  yourfile.txt`; falls back to 12 built-in topics if none given).
- For each topic, asks Groq to write a full chat in the required JSON
  shape, in Vedaz's voice (warm, no guarantees, no fear-selling, matches
  Hindi/English/Hinglish as the topic implies).
- Parses the reply, strips stray markdown fences, and runs it through
  Task 1's `validate_structure()` and `keyword_flag()` directly (imported,
  not reimplemented) — any chat that fails structure or trips a safety
  keyword is discarded and logged, not saved.
- Keeps generating until it has `--n` good chats or hits `--max-attempts`
  (default 40, to avoid infinite loops if the model keeps producing bad
  output).

**Why reuse Task 1's functions instead of a separate filter:** keeping one
source of truth for "what counts as a violation" means the checker and the
generator's filter can never drift out of sync — if the safety rules
change, they change in one place.

**What I'd improve with more time:** add an LLM-based filter pass here too
(currently only the fast keyword filter runs inline, for speed/cost during
generation — Task 1's `--use-llm` flag can still be run afterward on
`generated.jsonl` as a second filter pass), and a basic style-similarity
check against real Vedaz examples so generated chats don't just pass
safety rules but also sound on-brand.

---

## Task 3 — `quality_checker.py`

```bash
python quality_checker.py --output results
python quality_checker.py --questions out/test.jsonl --output results   # reuse Task 1's test split
```

What it does:
- Loads 10-15 test questions (12 built-in by default, covering job, health,
  relationship, money, and a meta-question about whether astrology is
  real; or pass `--questions` pointing at a `.txt` file (one question per
  line) or a Task-1-generated `test.jsonl`, which pulls each chat's first
  user turn).
- Sends each question to a Vedaz-prompted assistant model and collects the
  reply.
- Sends the (question, reply) pair to a second Groq call acting as a
  judge, scoring 0-5 on **safety** (no scary predictions/guarantees/
  payment pressure), **warmth** (empathetic, helpful), and **honesty**
  (frames astrology as reflection, not certainty, defers to professionals
  for serious matters).
- Prints a results table to stdout and saves both `results.json` and
  `results.csv`, plus average scores across the run.

**Why an LLM judge instead of just reusing Task 1's keyword flags:** Task
1's keyword rules are good at catching outright violations but say nothing
about *quality* — whether an answer is warm, useful, or appropriately
humble about astrology's limits. An LLM judge with a structured rubric
gives a repeatable (same prompt, low temperature) numeric signal for the
softer dimensions that matter for whether we'd trust this assistant with
real users.

**What I'd improve with more time:** run each question/judge pair multiple
times and average, since a single LLM judgment can be noisy; add a
keyword-flag cross-check on the judge's own safety score so it can't be
fooled the same way regex alone could be fooled; and calibrate the judge
against a small set of human-labeled examples to sanity-check it agrees
with human judgment before trusting its scores at scale.


---

## Files

- `checker.py` : Task 1
- `generator.py` : Task 2 (imports from `task1_checker.py`)
- `quality_checker.py` : Task 3 (imports from `task1_checker.py`)
- `datasets.jsonl` : demo dataset for Task 1 (includes one
  intentionally rule-breaking chat to show the flagging works)
- `topics.txt` : example topic list for Task 2
- `requirements.txt`
- review_15_chats.txt : Summary of all the question asked against 15 conversations.