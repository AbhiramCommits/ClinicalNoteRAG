#!/usr/bin/env python
"""Compare the regex, Presidio and combined de-identification backends.

An injected PHI value counts as caught at one place in a note only when every
letter and digit of it is inside a detected span, so a half-removed name is a
miss. A detected span is a false positive when it touches no injected value.
``codes_kept`` is the share of clinical codes still readable after scrubbing.

The regex backend holds the list of names the corpus is generated from, so the
notes are also scored with every name replaced by one that is on no list.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

UNSEEN_FIRST = [
    "Astrid",
    "Bogdan",
    "Chiara",
    "Dmitri",
    "Eleanor",
    "Folake",
    "Gareth",
    "Hiroshi",
    "Ines",
    "Joaquin",
    "Katarzyna",
    "Laszlo",
    "Miriam",
    "Nikhil",
    "Oona",
    "Pascal",
    "Quentin",
    "Rosalind",
    "Sanjay",
    "Tamsin",
    "Ulrich",
    "Violet",
    "Wendell",
    "Yusuf",
]
UNSEEN_LAST = [
    "Abernathy",
    "Bhattacharya",
    "Castellano",
    "Dubois",
    "Eriksson",
    "Fitzgerald",
    "Grabowski",
    "Holloway",
    "Ivanov",
    "Jankowski",
    "Kowalczyk",
    "Lindqvist",
    "Montgomery",
    "Nakamura",
    "Oduya",
    "Petrov",
    "Quigley",
    "Ramaswamy",
    "Sorensen",
    "Tanaka",
    "Underwood",
    "Vasquez",
    "Whitfield",
    "Yamamoto",
]
_ENGINES: dict = {}


def _swap_names(record: dict, index: int) -> dict:
    text, names = record["text"], []
    for j, name in enumerate(record["injected_phi"].get("NAME", [])):
        i = index * 2 + j
        new = f"{UNSEEN_FIRST[i % 24]} {UNSEEN_LAST[(i * 7 + i // 24) % 24]}"
        text = text.replace(name, new)
        names.append(new)
    return {**record, "text": text, "injected_phi": {**record["injected_phi"], "NAME": names}}


def _code_count(record: dict, text: str) -> int:
    codes = {c["code"] for c in record["codes"]}
    return sum(len(re.findall(rf"(?<![\w.]){re.escape(c)}(?![\w])", text)) for c in codes)


def _score(record: dict, spans: list[tuple[str, int, int]], scrubbed: str | None) -> Counter:
    out: Counter = Counter()
    text = record["text"]
    covered = bytearray(len(text))
    for _, start, end in spans:
        covered[start:end] = b"\x01" * (end - start)
    phi = bytearray(len(text))
    leaked = False
    for kind, values in record["injected_phi"].items():
        for value in set(values):
            for m in re.finditer(re.escape(value), text):
                phi[m.start() : m.end()] = b"\x01" * (m.end() - m.start())
                hit = all(covered[i] for i in range(m.start(), m.end()) if text[i].isalnum())
                out[f"total:{kind}"] += 1
                out[f"caught:{kind}"] += hit
                leaked |= not hit
    for kind, start, end in spans:
        out[f"spans:{kind}"] += 1
        out[f"true:{kind}"] += any(phi[start:end])
    out["docs"] += 1
    out["leaked_docs"] += leaked
    if scrubbed is None:
        for kind, start, end in sorted(spans, key=lambda s: -s[1]):
            text = text[:start] + f"[{kind}]" + text[end:]
        scrubbed = text
    out["codes"] += _code_count(record, record["text"])
    out["codes_kept"] += min(_code_count(record, scrubbed), _code_count(record, record["text"]))
    return out


def _work(job: list[tuple[int, dict]]) -> dict[str, Counter]:
    from clinicalnoterag.deid.engine import DeidEngine

    if not _ENGINES:
        _ENGINES.update(regex=DeidEngine("regex"), presidio=DeidEngine("presidio"))
        _ENGINES["presidio"].scrub("warm up")
    totals: dict[str, Counter] = {}
    for index, record in job:
        for names, rec in (("listed", record), ("unseen", _swap_names(record, index))):
            text = rec["text"]
            t0 = time.perf_counter()
            regex = _ENGINES["regex"].scrub(text)
            t1 = time.perf_counter()
            alone = _ENGINES["presidio"]._presidio_entities(text)
            t2 = time.perf_counter()
            both = _ENGINES["presidio"].scrub(text)
            t3 = time.perf_counter()
            runs = {
                "regex": (
                    [(e.entity_type, e.start, e.end) for e in regex.entities],
                    regex.text,
                    t1 - t0,
                ),
                "presidio": ([(e.entity_type, e.start, e.end) for e in alone], None, t2 - t1),
                "presidio+regex": (
                    [(e.entity_type, e.start, e.end) for e in both.entities],
                    both.text,
                    t3 - t2,
                ),
            }
            for name, (spans, scrubbed, seconds) in runs.items():
                total = totals.setdefault(f"{name}/{names}", Counter())
                total.update(_score(rec, spans, scrubbed))
                total["ms"] += seconds * 1000
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    parser.add_argument("--out", type=Path, default=Path("results/deid_comparison.json"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--every", type=int, default=1, help="use every n-th note")
    args = parser.parse_args()

    paths = sorted((args.corpus / "notes").glob("*.jsonl"))
    records = [
        json.loads(ln) for p in paths for ln in p.read_text(encoding="utf-8").splitlines() if ln
    ]
    jobs = list(enumerate(records))[:: args.every]
    totals: dict[str, Counter] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for part in pool.map(_work, [jobs[i :: args.workers * 4] for i in range(args.workers * 4)]):
            for key, counts in part.items():
                totals.setdefault(key, Counter()).update(counts)

    results = {}
    for key, c in totals.items():
        kinds = sorted(k[6:] for k in c if k.startswith("total:"))
        found = sorted(k[6:] for k in c if k.startswith("spans:"))
        spans, true = (sum(c[f"{f}:{k}"] for k in found) for f in ("spans", "true"))
        caught, total = (sum(c[f"{f}:{k}"] for k in kinds) for f in ("caught", "total"))
        results[key] = {
            "recall": round(caught / total, 4),
            "precision": round(true / spans, 4),
            "notes_with_a_leak": round(c["leaked_docs"] / c["docs"], 4),
            "codes_kept": round(c["codes_kept"] / c["codes"], 4),
            "mean_ms_per_note": round(c["ms"] / c["docs"], 2),
            "recall_by_type": {k: round(c[f"caught:{k}"] / c[f"total:{k}"], 4) for k in kinds},
            "missed_by_type": {k: c[f"total:{k}"] - c[f"caught:{k}"] for k in kinds},
            "false_positives_by_type": {k: c[f"spans:{k}"] - c[f"true:{k}"] for k in found},
        }
    payload = {"notes": len(jobs), "spacy_model": "en_core_web_lg", "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for key, r in results.items():
        print(
            f"{key:24} recall {r['recall']:.4f} precision {r['precision']:.4f} leaky notes "
            f"{r['notes_with_a_leak']:.4f} codes kept {r['codes_kept']:.4f} {r['mean_ms_per_note']} ms"
        )
        print(
            "   missed",
            {k: v for k, v in r["missed_by_type"].items() if v},
            "false positives",
            {k: v for k, v in r["false_positives_by_type"].items() if v},
        )


if __name__ == "__main__":
    main()
