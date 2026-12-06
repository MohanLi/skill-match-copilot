# Seed-42 train-only pilot

**The pilot stopped at the prespecified continuation gate.** On all 993 internal validation sentences, the candidate changed knowledge strict span F1 by −0.0051 and skill F1 by +0.0231. Continuing to five seeds required both a knowledge gain of at least +0.020 and a skill change of at least −0.010. Only the skill condition passed, so we retained the frozen JobBERT system. [Frozen protocol](PROTOCOL.md) · [Unrounded comparison](comparison.json)

## Internal validation

A retrained the two independent JobBERT taggers on 3,318 fit sentences. B trained one DeBERTa-v3-base encoder with separate skill and knowledge CRF heads on the same fit set. Both used 489 other sentences for epoch selection. The CPU verification checked each validation sid, source, token sequence and gold label against the official train file. A separate default-mode seqeval 1.2.2 calculation matched all 48 P/R/F1 values in the summaries and comparison.

| Validation subset | Sentences | Column | A P | A R | A F1 | B P | B R | B F1 | B − A F1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| All | 993 | Skill | 0.5440 | 0.5875 | 0.5649 | 0.5842 | 0.5918 | 0.5880 | +0.0231 |
| All | 993 | Knowledge | 0.6588 | 0.6541 | 0.6564 | 0.6673 | 0.6360 | 0.6513 | −0.0051 |
| Excluding fit duplicates | 816 | Skill | 0.5453 | 0.5866 | 0.5652 | 0.5858 | 0.5909 | 0.5884 | +0.0232 |
| Excluding fit duplicates | 816 | Knowledge | 0.6569 | 0.6522 | 0.6545 | 0.6654 | 0.6341 | 0.6494 | −0.0052 |
| HOUSE | 375 | Skill | 0.5152 | 0.5862 | 0.5484 | 0.5573 | 0.6149 | 0.5847 | +0.0363 |
| HOUSE | 375 | Knowledge | 0.5036 | 0.5785 | 0.5385 | 0.5798 | 0.5702 | 0.5750 | +0.0365 |
| TECH | 618 | Skill | 0.5629 | 0.5882 | 0.5753 | 0.6029 | 0.5779 | 0.5901 | +0.0148 |
| TECH | 618 | Knowledge | 0.7112 | 0.6751 | 0.6927 | 0.6927 | 0.6544 | 0.6730 | −0.0197 |

Excluding the 177 validation sentences with exact token matches in fit preserved the direction of both changes. Knowledge improved on HOUSE and fell on TECH. These source-specific results are descriptive. All subsets use pooled span counts. Differences use unrounded F1.

## Epoch selection and resource use

A selected each tagger independently by es F1 on truncated first-subtoken argmax predictions. B selected one checkpoint by the mean of its two CRF-decoded es F1 values. Bold marks the selected checkpoints. [A training summary](A/summary.json) · [B training summary](B/summary.json)

| Epoch | A skill | A knowledge | B skill | B knowledge | B mean |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.2912 | 0.3726 | 0.2562 | 0.4041 | 0.3302 |
| 2 | 0.4537 | 0.5602 | 0.5269 | 0.5458 | 0.5363 |
| 3 | 0.5087 | 0.5785 | 0.6303 | 0.6016 | **0.6159** |
| 4 | 0.5061 | 0.5816 | 0.6161 | 0.6056 | 0.6109 |
| 5 | 0.5416 | 0.5878 | 0.6210 | 0.6106 | 0.6158 |
| 6 | 0.5381 | **0.6110** | — | — | — |
| 7 | 0.5734 | 0.5957 | — | — | — |
| 8 | **0.5750** | 0.5868 | — | — | — |
| 9 | 0.5721 | 0.5857 | — | — | — |
| 10 | 0.5714 | 0.6004 | — | — | — |

| System | Training time (s) | Parameters | Peak CUDA allocation (GiB) | CPU inference median (s) |
|---|---:|---:|---:|---:|
| A, two sequential taggers | 673.8 (297.8 skill + 376.0 knowledge) | 215,443,974 (107,721,987 each) | 2.47 | 69.74 |
| B, shared encoder | 284.7 | 183,836,196 | 10.59 | 57.32 |

Formal B completed 511 of 520 scheduled optimizer updates. GradScaler skipped nine updates in epoch 1 and none thereafter. No numerical recovery was triggered. B's full run, including validation and CPU timing, took 475.7 s. Both CPU medians cover three passes over the same 200 sentences using two threads. A and B ran on different Colab hosts, so these measurements cannot establish a CPU speed advantage.

## Startup failures

1. **A, VS Code Colab.** During the seqeval/sklearn import, the data guard mistook the Python module cache `sklearn/utils/__pycache__/validation.cpython-313.pyc` for sealed evaluation data. The A/skill subprocess exited during import. Commit `29cc57e` corrected the guard.
2. **B, first browser launch.** Transformers called `sys.stdout.isatty()` when reporting encoder loading results. The pilot's `Tee` lacked that method. B exited before its first batch. Commit `1419a6f` fixed the logging wrapper. [First B log](B_attempt1_infra/run.log)
3. **B, second browser launch.** Transformers loaded the encoder parameters as FP16. At the first batch, GradScaler rejected FP16 gradients in `unscale_` before any optimizer update. Commit `13e2195` explicitly requested and checked FP32 weights. Both failed B runs ended without checkpoints or es/val outputs. The later smoke run deliberately exercised recovery on fit rows only. [Second B log](B_attempt2_infra/run.log) · [Smoke summary](smoke_B/smoke_summary.json)

The internal validation set comes from official train. Its scores cannot be compared directly with the frozen system's official test F1 of 0.5363 for skill and 0.6670 for knowledge. Paired resampling of the validation postings at this single seed gave wide intervals for both score differences, spanning gains and losses. B also changed the encoder, shared the representation across tasks and added CRFs at the same time. These results leave open whether the DeBERTa architecture performs worse than JobBERT.
