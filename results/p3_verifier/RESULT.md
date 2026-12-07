# Test results for the frozen semantic verifier

**Criteria met (model-annotated, no human review).** With the primary Codex annotations, the estimated proportion of displayed matched claims supported on both sides rose **from 81.50% to 87.26%**. With the comparison Claude annotations, it rose **from 84.47% to 91.03%**. Both exceeded the prespecified threshold of 5 percentage points. Both paired differences had a positive 95% lower bound, and relative retention of supported claims exceeded 90% under both annotations. The Claude annotator and the verifier belong to the same model family, so their errors may be correlated. The feature remains off by default. [Frozen protocol and amendments](PROTOCOL.md)

## Primary analysis

The primary metric is the proportion of displayed matched claims for which the model annotator answered Q1=yes and Q2≠no. The denominator for relative retention is the number of supported claims retained by the current verifier. The first criterion requires a precision gain of ≥5 percentage points with a paired 95% lower bound >0. The second requires a relative retention point estimate ≥90%. Both criteria must hold under both sets of annotations.

| Annotator | Current precision | Semantic precision | Paired difference (percentage points) | 95% CI for difference (percentage points) | Relative retention | First criterion | Second criterion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Codex | 81.50% | 87.26% | +5.77 | [+2.16, +9.76] | 91.98% | Met | Met |
| Claude | 84.47% | 91.03% | +6.56 | [+2.93, +10.73] | 92.57% | Met | Met |

The 95% bootstrap intervals for relative retention were [83.31%, 97.91%] for Codex and [84.28%, 98.36%] for Claude. Both lower bounds fall below 90%. The frozen second criterion applies to the **point estimate**. All 10,000 bootstrap replicates had defined denominators for the primary difference and retention. An independent claim-by-claim calculation reproduced both annotators' primary differences, retention estimates and interval endpoints for the primary difference.

The test population comprised 1,492 distinct matched claims from 70 additional CVs. The current verifier retained 1,140 claims, each of which received one valid frozen-verifier decision. The annotation sheet contained 165 rows. Following the frozen manifest, estimation used only the 150 first draws, covering 59 CVs. The population counts for a/b1/b2/b3/c/d/rejected were 699/96/93/104/116/32/352 and the sample counts were 30/20/20/35/25/10/10. Each stratum's fixed weight was its population count divided by its sample count. All methods shared resamples of the same 70 CVs with replacement (NumPy default_rng, seed 20261204, 10,000 draws, percentile intervals). Estimated precision divides the weighted numerator by the weighted number displayed in the same sample. Coverage and product display counts were counted directly over the full population. The analysis used cached claims and quotes, without using 0/1/2 job-fit grades or rerunning the agent.

## Method comparison

The broad definition allows Q1=yes or partial and still requires Q2≠no. Relative retention is measured against the current verifier. The denominator of absolute recall is the estimated number of supported claims in the full test population, including claims the current verifier rejected. Rule 1 requires hits in both quotes or in both ESCO sets. Rule 2 requires a job-quote hit and either a CV-quote hit or a supporting original extracted phrase located within ±80 normalized characters of the CV quote. Both rules retain the original quote-presence checks. [Original control rules and implementation](p3_verifier_gap.py)

| Annotator | Method | Primary precision | Primary relative retention | Primary absolute recall | Broad precision | Broad relative retention | Broad absolute recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Codex | Current verifier | 81.50% | 100.00% | 89.79% | 88.21% | 100.00% | 78.12% |
| Codex | Deterministic rule 1 | 92.47% | 78.88% | 70.83% | 94.05% | 74.12% | 57.90% |
| Codex | Deterministic rule 2 | 91.88% | 79.33% | 71.24% | 95.36% | 76.07% | 59.43% |
| Codex | Frozen semantic verifier | 87.26% | 91.98% | 82.60% | 95.08% | 92.59% | 72.34% |
| Claude | Current verifier | 84.47% | 100.00% | 87.24% | 90.23% | 100.00% | 78.51% |
| Claude | Deterministic rule 1 | 93.28% | 76.77% | 66.98% | 94.86% | 73.09% | 57.38% |
| Claude | Deterministic rule 2 | 93.62% | 77.99% | 68.04% | 95.36% | 74.37% | 58.39% |
| Claude | Frozen semantic verifier | 91.03% | 92.57% | 80.77% | 96.49% | 91.87% | 72.12% |

Both deterministic rules had higher primary precision than the semantic verifier under both sets of annotations, but retained only about 77%–79% of the originally supported claims. Neither reached the 90% threshold. The semantic verifier met the criteria while also removing some supported claims.

## Display volume, coverage and overhead in the full population

| Method | Matched claims displayed | Mean matched claims per CV | Jobs with any / 700 | Job coverage | CVs with any / 70 |
| --- | --- | --- | --- | --- | --- |
| Current verifier | 1140 | 16.29 | 425/700 | 60.71% | 69/70 |
| Deterministic rule 1 | 791 | 11.30 | 337/700 | 48.14% | 67/70 |
| Deterministic rule 2 | 821 | 11.73 | 346/700 | 49.43% | 67/70 |
| Frozen semantic verifier | 1014 | 14.49 | 393/700 | 56.14% | 69/70 |

Both sets of annotations use the same product output, so counts, job coverage, cost and latency are identical. Compared with the current verifier, semantic verification displayed **126 fewer claims** and left **32 fewer jobs** with a matched claim. The number of CVs with a match remained 69. Coverage here measures jobs with an explanation in the ten-job pools. The run did not change any job ranking. For each CV, the records give claim counts under all four methods, the number and proportion of pool jobs with a matched claim, and calls, cost and latency. [All 70 CVs](per_cv.csv) · [Frozen decisions and all four retention flags by claim](test_claims.csv)

| Measure | Observed |
| --- | ---: |
| Settled development cost | $0.030607 |
| Settled test cost | $0.051225 |
| Experiment ledger total / cap | $0.081832 / $5.00 |
| Unsettled reservations | $0 |
| Incremental cost / latency per CV (70 CVs, including empty batches) | $0.000732 / 7.52 seconds |
| Cost / latency per nonempty ranking batch (134 batches) | $0.000382 / 3.93 seconds |
| Input / output tokens | 131,123 / 76,107 |

The frozen v2 prompt, claude-haiku-5-5 model and lenient retention rule ran for **one pass** over the test population. Grouping by CV × assigned approach yielded 134 nonempty batches and 134 valid batch results. One batch of 11 claims lacked 1 job-side judgment. Another batch of 10 lacked 2 job-side judgments. Under the development-phase completeness check, each full original request was resent once, for 136 billed inferences. Retries changed neither prompt, settings nor decision rule. All 136 cached request hashes matched those reconstructed from the frozen test inputs. Each of the 1,140 eligible IDs had exactly one final decision. Latency includes token counting, inference and format retries. Cumulative client time was 526.17 seconds. With four concurrent requests, elapsed time from the first request to the last response was about 165.73 seconds. The two chat-based annotations were outside the local API ledger.

## Annotator agreement and confusion tables

Cohen's κ treats yes/partial/no as unordered categories and gives no partial credit for adjacent categories. The weighted columns use the sampling design weights. The unweighted columns describe the 150 first draws.

| Question | Agreements | Sample agreement | Sample κ | Population-weighted agreement | Population-weighted κ |
| --- | --- | --- | --- | --- | --- |
| Q1 | 134/150 | 89.33% | 0.778 | 91.92% | 0.805 |
| Q2 | 143/150 | 95.33% | 0.768 | 94.81% | 0.821 |

The following tables compare each side of the semantic verdict with both annotators. Rows are annotator responses and columns are verifier judgments. The denominator is the **140 first draws** with semantic judgments, whose design weights sum to **1,140**. Cells are estimated population frequencies shown to two decimal places. The 10 sampled claims rejected by the baseline had no semantic judgment.

| Annotator | Question | Annotator answer | Verifier yes | Verifier partial | Verifier no |
| --- | --- | --- | --- | --- | --- |
| Codex | Q1 CV | yes | 649.95 | 226.39 | 74.47 |
| Codex | Q1 CV | partial | 7.62 | 68.96 | 3.20 |
| Codex | Q1 CV | no | 0.00 | 40.31 | 69.09 |
| Codex | Q2 job | yes | 1010.74 | 57.80 | 0.00 |
| Codex | Q2 job | partial | 41.86 | 0.00 | 4.64 |
| Codex | Q2 job | no | 4.64 | 6.40 | 13.92 |
| Claude | Q1 CV | yes | 652.92 | 257.09 | 71.50 |
| Claude | Q1 CV | partial | 4.65 | 48.85 | 12.11 |
| Claude | Q1 CV | no | 0.00 | 29.72 | 63.15 |
| Claude | Q2 job | yes | 1040.12 | 57.80 | 0.00 |
| Claude | Q2 job | partial | 12.48 | 6.40 | 4.64 |
| Claude | Q2 job | no | 4.64 | 0.00 | 13.92 |

| Annotator | Question | Weighted agreement | Weighted κ |
| --- | --- | --- | --- |
| Codex | Q1 | 69.12% | 0.365 |
| Codex | Q2 | 89.88% | 0.210 |
| Claude | Q1 | 67.10% | 0.309 |
| Claude | Q2 | 93.02% | 0.338 |

Most job-side answers were yes, so read agreement and κ together. Collapsing the answers to a lenient keep/drop decision is a different task from judging each side on a three-level scale.

Initial and repeated answers on hidden duplicates agreed in 15/15 cases for both annotators and both questions. The table gives raw 3×3 counts, with rows in yes/partial/no order and repeated choices in the same order within each row. **Each model saw the whole sheet in one sitting.** Repeat rows were not independent responses, so these numbers do not inform independent within-annotator reliability.

| Annotator | Question | Counts by row | Apparent agreement | Apparent κ |
| --- | --- | --- | --- | --- |
| Codex | Q1 | 8/0/0 / 0/1/0 / 0/0/6 | 100.00% | 1.00 |
| Codex | Q2 | 14/0/0 / 0/1/0 / 0/0/0 | 100.00% | 1.00 |
| Claude | Q1 | 9/0/0 / 0/1/0 / 0/0/5 | 100.00% | 1.00 |
| Claude | Q2 | 14/0/0 / 0/1/0 / 0/0/0 | 100.00% | 1.00 |

## Scope and reproducibility materials

Label source: model-annotated, no human review. Codex belongs to a different model family from the verifier, and Claude to the same family. Both sets of annotations met the prespecified criteria. This does not establish that human domain experts would give the same judgments. The finding concerns only whether cached matched claims have supporting quotes on both sides. It does not establish missing-claim correctness, applicants' actual proficiency or ranking quality. Any later independent domain annotations can only be a supplementary analysis.

Amendment 1 was committed at `2181b3a`, pre-test amendment 2 at `877bebc`, and the original study separately recorded the two cell-validated annotation files at the checkpoint corresponding to `b6c3418`. The original workbook and both annotation files passed their SHA-256 checks. Each annotation file had 165 unique IDs. All 660 cells containing IDs, skills and quotes from both sides matched exactly in each file, and all 330 responses in each used the allowed three levels. See the [machine-readable results](test_scores.json) for detailed intervals, agreement matrices and the full ledger summary. The [one-sided evidence audit](LOCAL_FILES.md) is available locally. The [original audit script](p3_verifier_gap.py) is included here. Relative paths in the historical report refer to its original working directory (the repository's parent).

## Post hoc addendum (2026-12-07)

Matched claims on the 70 additional CVs were held out. Development had reviewed 27 claims from 22 of those CVs. An exact key over five fields (CV ID, job ID, skill and both quotes) excluded those 27 claims from the test set. [Sampling manifest](sampling.json)

1. **Claims verified.** Replay pooled and deduplicated pre-repair matched claims from NEW `single_verified` and `multi`, then ran semantic verification on the 1,140 deterministic survivors. The product runs optional semantic verification after repair and the final deterministic filter. Recalculation with the same keys found 1,244 distinct matched claims across both modes' final cached rankings for these 70 CVs. Of those, 1,132 entered semantic verification and 112 were outside its scope. [Claim-level experiment records](test_claims.csv) · [Product verification order](../../src/p3_agent/multi_agent.py)
2. **Retention threshold.** The frozen protocol requires the relative retention point estimate to reach 90%. Estimates were 91.98% for Codex and 92.57% for Claude. Their respective 95% lower bounds were 83.31% and 84.28%, both below 90%. [Protocol](PROTOCOL.md) · [Full intervals](test_scores.json)
3. **Latency denominator.** For one request processing one CV in one mode, the applicable replay mean was 3.93 seconds per nonempty verification batch, including format retries. Summing batch times across both modes and dividing by all 70 CVs gives 7.52 seconds. Both figures measure only incremental semantic-verification time. [Per-CV latency and batch counts](per_cv.csv)
