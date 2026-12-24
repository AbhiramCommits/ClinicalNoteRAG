#!/usr/bin/env python
"""Build time, query latency and result agreement of FAISS and pgvector.

Both stores get the same de-identified, embedded chunks. FAISS runs an exact
search, so it is the reference for how many of the true top-k pgvector finds.
Every benchmark question is searched with its own metadata filters and again
without filters.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

# On macOS the torch and FAISS wheels each bring an OpenMP runtime.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from clinicalnoterag.config import get_settings
from clinicalnoterag.deid.engine import DeidEngine, load_known_names
from clinicalnoterag.embeddings.backends import get_embedding_backend
from clinicalnoterag.eval.benchmark import load_benchmark
from clinicalnoterag.pipeline.ingest import prepare_ingest
from clinicalnoterag.vectorstore.faiss_store import FaissStore
from clinicalnoterag.vectorstore.pgvector_store import PgVectorStore


def _queries(store, vectors, filters, k: int, rounds: int = 3):
    scores, times = [], []
    for round_index in range(rounds):
        for vector, active in zip(vectors, filters, strict=True):
            started = time.perf_counter()
            hits = store.search(vector, k=k, filters=active)
            times.append((time.perf_counter() - started) * 1000)
            if round_index == 0:
                scores.append([hit.score for hit in hits])
    return scores, times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/benchmark/clinical_qa.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/vector_stores.json"))
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    settings = get_settings()
    embedder = get_embedding_backend(settings)
    deid = DeidEngine("regex", known_names=load_known_names(args.corpus / "corpus_manifest.json"))
    prepared = prepare_ingest(args.corpus, deid, embedder, settings)
    items = load_benchmark(args.benchmark)
    vectors = embedder.encode([item["question"] for item in items])
    filters = [item.get("filters") or {} for item in items]
    payload: dict = {
        "chunks": len(prepared.records),
        "dim": prepared.embedding_dim,
        "embedding_backend": prepared.embedding_backend,
        "queries": len(items),
        "k": args.k,
        "stores": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        stores = {
            "faiss": FaissStore(
                dim=embedder.dim,
                index_path=Path(tmp) / "index.faiss",
                sqlite_path=Path(tmp) / "index.sqlite3",
                fresh=True,
            ),
            "pgvector": PgVectorStore(
                settings.postgres_dsn, embedder.dim, table="chunks_compare", fresh=True
            ),
        }
        # Same table and index, but the search visits more of the graph (default is 40).
        stores["pgvector, ef_search 200"] = PgVectorStore(
            settings.postgres_dsn, embedder.dim, table="chunks_compare"
        )
        with stores["pgvector, ef_search 200"]._conn.cursor() as cur:
            cur.execute("SET hnsw.ef_search = 200")
        exact: dict[str, list[list[float]]] = {}
        for name, store in stores.items():
            row: dict = {}
            if "ef_search" not in name:
                started = time.perf_counter()
                for i in range(0, len(prepared.records), 256):
                    store.upsert(prepared.records[i : i + 256])
                row["build_s"] = round(time.perf_counter() - started, 3)
            for label, active in (("filtered", filters), ("unfiltered", [{}] * len(items))):
                scores, times = _queries(store, vectors, active, args.k)
                exact.setdefault(label, scores)
                # By score, not id: many synthetic chunks are identical and tie.
                found = [
                    sum(score >= b[-1] - 1e-4 for score in a) if b else 0
                    for a, b in zip(scores, exact[label], strict=True)
                ]
                wanted = sum(len(b) for b in exact[label])
                row[label] = {
                    "p50_ms": round(float(np.percentile(times, 50)), 3),
                    "p95_ms": round(float(np.percentile(times, 95)), 3),
                    "share_of_exact_top_k": round(sum(found) / wanted, 4),
                    "queries_with_too_few_results": sum(
                        len(a) < len(b) for a, b in zip(scores, exact[label], strict=True)
                    ),
                }
            payload["stores"][name] = row
        with stores["pgvector"]._conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            payload["pgvector_version"] = cur.fetchone()[0]
            cur.execute("DROP TABLE chunks_compare")
        for store in stores.values():
            store.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
