# Multi-system comparison (held-out test patients)

Test split: **43 items** from 5 patients held out by patient; k=5, retrieval mode hybrid, seed 42. Intervals are 95% percentile bootstrap CIs with 10,000 resamples.

| System | Recall@k | MRR | Exact | Token F1 | Unsupported sentence | False answer | Abst P | Abst R | Code F1 micro | p50 ms | p95 ms | Cost/query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| zero-shot-no-rag (generator only) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.037 [0.023, 0.052] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.186 [0.070, 0.302] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0 | 0 | $0.000000 |
| rag-zero-shot (Step 3) | 1.000 [1.000, 1.000] | 0.929 [0.871, 0.986] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 229 | 265 | $0.000000 |
| rag-tuned (reranker) | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 223 | 249 | $0.000000 |
| rag-qwen-base (untuned Qwen) | 1.000 [1.000, 1.000] | 0.929 [0.871, 0.986] | 0.000 [0.000, 0.000] | 0.511 [0.451, 0.571] | 0.286 [0.143, 0.429] | 0.000 [0.000, 0.000] | 0.889 [0.625, 1.000] | 1.000 [1.000, 1.000] | 0.597 [0.442, 0.730] | 1219 | 3000 | $0.000000 |
| rag-lora (Qwen + LoRA) | 1.000 [1.000, 1.000] | 0.929 [0.871, 0.986] | 0.914 [0.800, 1.000] | 0.993 [0.982, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1289 | 3629 | $0.000000 |
| rag-commercial-api | — | — | — | — | — | — | — | — | — | — | — | — |

**Not run:** `rag-commercial-api` — no `OPENAI_API_KEY` was present in the build environment. No numbers are invented for it.

## Paired deltas: rag-tuned vs rag-zero-shot

Positive deltas are better except hallucination and false-answer, where negative is better. P-values are two-sided paired bootstrap tests (10,000 resamples).

| Metric | Delta | 95% CI | p-value | n |
| --- | ---: | --- | ---: | ---: |
| recall | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 35 |
| reciprocal_rank | +0.0714 | [+0.0143, +0.1286] | 0.0110 | 35 |
| exact_match | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 43 |
| token_f1 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 43 |
| hallucination | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 35 |
| false_answer | +0.0000 | [+0.0000, +0.0000] | 1.0000 | 8 |

## Training path record

- LoRA status: **trained**
- LoRA config: `{"model": "Qwen/Qwen2.5-7B-Instruct", "max_steps": 120, "learning_rate": 0.0002, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": "q_proj,v_proj", "n_train": 162, "n_val": 30, "train_runtime_sec": 113.161}`
- Reranker status: **trained** (`fallback-mlp-reranker`)
- Reranker held-out retrieval before: `{'recall_at_5': 1.0, 'mrr': 0.928571, 'n': 35}`
- Reranker held-out retrieval after: `{'recall_at_5': 1.0, 'mrr': 1.0, 'n': 35}`

The primary `rag-tuned` system uses the fallback MLP reranker because it is the learned component that improved held-out ranking in this environment. The LoRA adapter was also trained for real with PEFT/TRL and evaluated as `rag-lora`; it is not substituted silently. `zero-shot-no-rag` uses the deterministic extractive generator with no parametric knowledge, so it abstains on every item; this is reported as a real baseline rather than a simulated answer.
