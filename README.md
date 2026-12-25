# ClinicalNoteRAG

Question answering over patient records, for questions such as "which diagnoses were documented for this encounter?" or "why was
this claim denied?". Every answer cites the records it used, or says there is not enough evidence. Names and identifiers
are removed from the notes before they are indexed.

> **Synthetic data only.** Code in this repository generates every patient, note and claim. No real patient data was used. This is
> a research project, not medical advice, and it is not ready for real patient data.

**Measured on:** Qwen models on one NVIDIA A40 (48 GB), PyTorch 2.16; Gemini models through Google Cloud; everything else on an Apple Silicon Mac with 16 GB.

## Results

### Answer generators

43 questions about 5 patients that were kept out of training. 35 have an answer in the records and 8 do not. All generators
get the same retrieved records.

| Generator | Complete | Incomplete | Wrong or refused | Answers with a citation | Unsupported sentence | p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extractive rules (no model) | 35 | 0 | 0 | 100% | 0% | 0.2 / 0.3 s |
| Qwen2.5 0.5B, not tuned | 12 | 15 | 8 | 9% | 97% | 0.5 / 2.1 s |
| Qwen2.5 0.5B + LoRA | 28 | 0 | 7 | 100% | 6% | 1.1 / 3.3 s |
| Qwen2.5 7B, not tuned | 14 | 18 | 3 | 97% | 29% | 1.2 / 3.0 s |
| **Qwen2.5 7B + LoRA** | **33** | 0 | 2 | 100% | 0% | 1.3 / 3.6 s |
| Gemini 3.1 Flash-Lite, not tuned | 15 | 20 | 0 | 97% | 20% | 0.8 / 1.0 s |
| Gemini 3 Flash (preview), not tuned | 15 | 15 | 5 | 89% | 11% | 3.8 / 23.6 s |

"Complete" means every expected code and number is there and no other code is. "Unsupported sentence" is the share of
answers with at least one sentence that has no valid citation or does not match its source.

- **The perfect extractive score is not a fair comparison.** The rules build sentences from the same templates that
  produced the expected answers. The score shows that search works, not that rules beat a language model.
- **LoRA taught the format and the detail expected.** Most answers from the untuned 7B were right but left out something, such as the
  medication code. Training took 113 seconds on 162 examples.
- **LoRA also cost the 7B model its arithmetic.** Asked for a patient's total bill, the untuned model wrote out the sum and
  got 3 of 3 right. The tuned model copied the short answer style and got 1 of 3.
- **The commercial models had no wrong facts, but they left out codes.** They answered "Acetaminophen 325 MG was ordered"
  without the RxNorm code that the expected answer includes. That is the same gap LoRA closed for Qwen, and the Gemini models
  were not tuned. Both got all 3 bill totals right.
- **The larger Gemini model was slower and no more complete.** It refused 4 of the 7 "why was this denied, and what supports an
  appeal?" questions, because the records say nothing about appeals. Its one answer counted as wrong has the right number and an extra code.
- An answer cost about $0.0002 with Flash-Lite and $0.003 with Flash.
- All generators refused all 8 unanswerable questions, but the program refused 6 of them before asking the model.

95% intervals and every answer are in [`results/generators/`](results/generators/).

### Removing names and identifiers

1,478 notes with invented personal details added at known places:

| Method | Recall, names on the built-in list | Recall, new names | Notes with a leak, new names | Precision, new names | Time per note |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regex | 1.000 | 0.790 | 100% | 1.000 | 5 ms |
| Presidio | 0.774 | 0.775 | 100% | 0.959 | 45 ms |
| Both | 1.000 | 0.999 | 1.0% | 0.956 | 87 ms |

The regex method found **no** name that was missing from its list. Presidio found names but missed most addresses, ZIP codes and
record numbers. Neither is enough alone, and even together they leaked in 1% of notes.

### Vector store and scheduled refresh

13,605 chunks, 235 queries, 5 results each:

| Store | Build | p50 / p95 with a patient filter | p50 / p95 without | Same results as exact search, without a filter |
| --- | ---: | ---: | ---: | ---: |
| FAISS, exact | 1.2 s | 5.1 / 6.3 ms | 0.3 / 0.4 ms | 100% |
| pgvector 0.8.7 | 16.5 s | 0.4 / 0.8 ms | 0.5 / 0.6 ms | 86% |
| pgvector, `ef_search` 200 | | 0.5 / 0.6 ms | 0.9 / 1.4 ms | 95% |

With a patient filter, which every benchmark question uses, both return the same records and pgvector is faster. The Airflow 2.10 DAG ran all six
tasks against pgvector in 153 seconds.

## What was checked and what was not

| Checked | Not checked |
| --- | --- |
| Qwen2.5 0.5B and 7B, with and without LoRA; two Gemini models | Larger commercial models, and a prompt tuned for them |
| Presidio, regex, and both together | Real clinical notes |
| pgvector and Airflow in Docker | SageMaker and Azure ML: the scripts only write the deployment files |
| Tests in CI | Review by a clinician or medical coder |

## Run it

```bash
make setup         # Python 3.11 environment
make gen ingest    # create 300 synthetic patients, remove identifiers, build the index
make serve         # API on port 8000
make test
```

```bash
curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{
  "question": "What diagnoses were documented for encounter ENC-0001-01?",
  "filters": {"patient_id": "PAT-0001", "encounter_id": "ENC-0001-01"}, "k": 5}'
```

| To repeat | Command |
| --- | --- |
| LoRA training and the generator comparison (GPU) | `LLM_PRIMARY_MODEL=Qwen/Qwen2.5-7B-Instruct python -m clinicalnoterag train --component lora`, then `python -m clinicalnoterag compare-systems --k 5` |
| The commercial API rows | Set `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `OPENAI_MODEL`, then `python -m clinicalnoterag compare-systems --k 5 --no-local-llm` |
| The generator table | `python scripts/summarize_generators.py` |
| De-identification | `python scripts/compare_deid.py` |
| FAISS and pgvector | `docker compose up -d db`, then `python scripts/compare_vector_stores.py` |

Before anything goes to an API, the prompt is checked for identifiers. If one is found, nothing is sent.

Settings are in [`.env.example`](.env.example). The default generator is the extractive one, which needs no model.

## How it works

1. A generator writes FHIR R4 records and notes for 300 patients (739 encounters, 1,478 notes).
2. Personal details in the notes are replaced with tokens such as `[NAME_1]`.
3. Notes are split by section, and each FHIR fact becomes its own chunk.
4. A question runs a vector search and a keyword search, and the two rankings are merged.
5. The generator answers from the top records. Then a check looks at every sentence for a citation and compares its codes and words
   with the cited record.
6. The program refuses if nothing was found, or if a code or ID in the question is not in the records.

## Limitations

- The questions and expected answers come from the same records and templates as the index. Real notes will be harder.
- 35 answerable questions from 5 patients is few, and one answer is worth 3 points. The total-bill finding rests on 3 questions.
- "Incomplete" depends on what I chose to expect. Several of those answers would satisfy a reader.
- The citation check compares words and codes. It can miss a wrong statement that uses the right words.

## What I learned

- **Read the answers behind a bad score.** The "hallucination rate" of the untuned 0.5B model was 97%, but many of
  those answers were correct and only lacked `[1]`. I now report wrong facts and missing citations separately.
- **Hidden reasoning uses up the token limit.** My first Gemini Flash run gave half sentences, because the 256-token limit for
  local models also covered the model's reasoning. It looked like a very bad model. A cut-off answer now stops the run.
- **My checker had to learn number words.** It marked "One claim was denied" as wrong because it only read digits.
- **Fine-tuning copies the style of the examples, including what they leave out.** My training answers gave totals without the
  working, so the model stopped showing its working and started getting sums wrong.
- **Be suspicious of 100%.** The extractive baseline and the regex de-identifier both scored perfectly because the test used
  the same templates and name list as the code.
- **Check the training setup before blaming the model.** My first LoRA run had 12 steps and did not use the chat format the
  model sees when it answers. It gave no fully matching answer. With 120 steps and the right format, the same small model
  gave 28 of 35 complete answers.

More detail: [research report](docs/research_report.md), [model card](docs/model_card.md),
[AI governance](docs/ai_governance.md), [cloud notes](docs/cloud.md).

## License

MIT, see [LICENSE](LICENSE).
