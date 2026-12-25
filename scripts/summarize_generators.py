"""Summarise the saved generator evaluations in results/generators/.

    python scripts/summarize_generators.py

Writes results/generators/summary.json and summary.md. It separates two things that the "unsupported sentence" rate
mixes: whether the facts in an answer are right, and whether the answer says which source they came from.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from clinicalnoterag.eval.stats import bootstrap_mean_ci

ROOT = Path("results/generators")
SYSTEMS = {
    "rag-zero-shot": "Extractive rules",
    "rag-qwen-base": "Qwen, not tuned",
    "rag-lora": "Qwen with LoRA",
    "rag-commercial-api": "Commercial API",
}


def verdict(item: dict) -> str:
    """Compare the codes and numbers in an answer with the expected ones."""
    if item["abstained"]:
        return "refused"
    if item["code_fp"] or item["numeric_match"] == 0.0:
        return "wrong"
    return "incomplete" if item["code_accuracy"] == 0.0 else "complete"


def mean_ci(values: list[float]) -> dict:
    return bootstrap_mean_ci(values) if values else {}


def summarise(path: Path) -> dict:
    items = json.loads(path.read_text(encoding="utf-8"))["per_item"]
    answerable = [i for i in items if i["answerable"]]
    verdicts = [verdict(i) for i in answerable]
    latency = sorted(i["latency_ms"] for i in items)
    cited = [(set(i["citations"]), set(i["gold_supporting_chunk_ids"])) for i in answerable]
    return {
        "items": len(items),
        "answerable": len(answerable),
        "facts": {v: verdicts.count(v) for v in ("complete", "incomplete", "wrong", "refused")},
        "facts_complete": mean_ci([float(v == "complete") for v in verdicts]),
        "answers_with_a_citation": mean_ci([float(bool(c)) for c, _ in cited]),
        "citation_precision": mean_ci([len(c & g) / len(c) for c, g in cited if c]),
        "citation_recall": mean_ci([len(c & g) / len(g) for c, g in cited if g]),
        "unsupported_sentence_answers": mean_ci(
            [float(i["unsupported_claim"]) for i in answerable]
        ),
        "refused_when_it_should": sum(i["abstained"] for i in items if not i["answerable"]),
        "unanswerable": len(items) - len(answerable),
        "refused_when_it_should_not": sum(i["abstained"] for i in answerable),
        "latency_ms": {
            "p50": round(statistics.median(latency)),
            "p95": round(latency[round(0.95 * (len(latency) - 1))]),
        },
    }


def main() -> None:
    summary = {
        folder.name: {
            s: summarise(folder / f"{s}.json") for s in SYSTEMS if (folder / f"{s}.json").exists()
        }
        for folder in sorted(ROOT.iterdir())
        if folder.is_dir()
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def cell(value: dict) -> str:
        return (
            f"{value['value']:.2f} [{value['ci_low']:.2f}, {value['ci_high']:.2f}]"
            if value
            else "-"
        )

    lines = [
        "# Generators on the held-out patients",
        "",
        "| Model | Generator | Complete facts | Incomplete / wrong / refused | Has a citation | Citation precision | Citation recall | Unsupported sentence "
        "| Refused unanswerable | p50 / p95 ms |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: |",
    ]
    for model, systems in summary.items():
        for name, s in systems.items():
            row = [model, SYSTEMS[name]]
            row += [cell(s["facts_complete"])]
            row += [" / ".join(str(s["facts"][k]) for k in ("incomplete", "wrong", "refused"))]
            row += [
                cell(s[k])
                for k in ("answers_with_a_citation", "citation_precision", "citation_recall")
            ]
            row += [
                cell(s["unsupported_sentence_answers"]),
                f"{s['refused_when_it_should']} of {s['unanswerable']}",
            ]
            row.append(f"{s['latency_ms']['p50']} / {s['latency_ms']['p95']}")
            lines.append("| " + " | ".join(row) + " |")
    (ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
