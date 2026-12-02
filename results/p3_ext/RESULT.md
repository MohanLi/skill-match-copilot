# Downstream evaluation on 100 fixed CV pools

The product configuration, `single_verified`, averaged 0.9477 nDCG@10 with OLD and 0.9455 with NEW. The paired difference was −0.00221, with a 95% bootstrap interval of [−0.01679, +0.01227]. The frozen interpretation is **no difference detected**. NEW qualifies for default consideration under both protocol conditions. The interval still allows a small ranking loss or gain. [Frozen protocol](PROTOCOL.md)

## Population and primary endpoint

One hundred CVs each retained ten ranked jobs, with 925 distinct postings across pools. The first 30 CVs, 300 pairs and grades were carried over unchanged. The 70 additions include seven CVs per category. Both arms used the same pools, labels, text embeddings and production settings. OLD used the reproduced four-epoch taggers and BIO repair. NEW used the ten-epoch taggers and constrained Viterbi. All taggers used seed 42.

The analysis included 90 paired CVs and excluded 10 with zero ideal DCG. Gains for grades 0, 1 and 2 were 0, 1 and 3. Missing jobs followed the frozen embedding fallback. The counts of positive, tied and negative differences were **17 / 56 / 17**. The two-sided Wilcoxon signed-rank p-value was 0.91151. The interval uses 20,000 paired CV resamples with NumPy seed 42. Wilcoxon drops zero differences, averages tied ranks and uses the asymptotic distribution without continuity correction.

| Default condition | Observed | Pass |
| --- | --- | --- |
| Lower bound > −0.02 | -0.01679 | True |
| Zero unsupported claims after verification, positive denominator | 0 / 2663 | True |

## Independent labels and adjudications

| Cohort | Pairs | Rater agreement | Unweighted κ | Linear κ | Quadratic κ | Adjudicated | Final grades 0 / 1 / 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 300 | 273 (91.00%) | 0.8109 | 0.8341 | 0.8668 | 27 | 205 (68.3%) / 82 (27.3%) / 13 (4.3%) |
| new | 700 | 620 (88.57%) | 0.7661 | 0.7958 | 0.8359 | 80 | 468 (66.9%) / 197 (28.1%) / 35 (5.0%) |
| combined | 1000 | 893 (89.30%) | 0.7793 | 0.8069 | 0.8448 | 107 | 673 (67.3%) / 279 (27.9%) / 48 (4.8%) |

| Cohort | Opus 0 against Sonnet 0 / 1 / 2 | Opus 1 | Opus 2 |
| --- | --- | --- | --- |
| original | 189 / 20 / 0 | 1 / 72 / 3 | 0 / 3 / 12 |
| new | 428 / 54 / 1 | 5 / 161 / 14 | 0 / 6 / 31 |
| combined | 617 / 74 / 1 | 6 / 233 / 17 | 0 / 9 / 43 |

The initial raters saw only the scrubbed CV and job text. Opus adjudicated disagreements using the original guideline. Counts of recorded adjudication parse fallbacks were original 1, new 0, combined 1. [New labels](../../data/labels_ext/final_new.csv) · [Initial ratings](../../data/labels_ext/ratings_new.csv) · [Label statistics](label_statistics.json)

## Descriptive ranking and evidence outcomes

Strong-fit MRR fell from 0.8731 to 0.8131 on the 33 eligible CVs. The original nine eligible CVs averaged 0.9444 with both systems. On the 24 eligible additions the figures were 0.8463 and 0.7639. The `multi` nDCG difference also changed direction between the original cohort (+0.0224) and the additions (−0.0185). These are descriptive outcomes.

Threshold 1 includes partial and strong matches. Threshold 2 includes only strong matches. Parentheses give eligible CV denominators for nDCG and MRR. P@3 uses all CVs. Coverage is measured before embedding fallback.

| Arm | Cohort | CVs | nDCG@10 (n) | P@3 ≥1 | P@3 ≥2 | MRR ≥1 (n) | MRR ≥2 (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLD/single_verified | overall | 100 | 0.9477 (90) | 0.7367 | 0.1433 | 0.9689 (90) | 0.8731 (33) |
| OLD/single_verified | original | 30 | 0.9527 (28) | 0.7778 | 0.1222 | 0.9643 (28) | 0.9444 (9) |
| OLD/single_verified | new | 70 | 0.9455 (62) | 0.7190 | 0.1524 | 0.9710 (62) | 0.8463 (24) |
| NEW/single_verified | overall | 100 | 0.9455 (90) | 0.7400 | 0.1467 | 0.9683 (90) | 0.8131 (33) |
| NEW/single_verified | original | 30 | 0.9516 (28) | 0.7556 | 0.1333 | 0.9464 (28) | 0.9444 (9) |
| NEW/single_verified | new | 70 | 0.9428 (62) | 0.7333 | 0.1524 | 0.9781 (62) | 0.7639 (24) |
| OLD/multi | overall | 100 | 0.9210 (90) | 0.7333 | 0.1300 | 0.9485 (90) | 0.7826 (33) |
| OLD/multi | original | 30 | 0.9246 (28) | 0.7778 | 0.1222 | 0.9464 (28) | 0.8704 (9) |
| OLD/multi | new | 70 | 0.9193 (62) | 0.7143 | 0.1333 | 0.9495 (62) | 0.7497 (24) |
| NEW/multi | overall | 100 | 0.9152 (90) | 0.7233 | 0.1300 | 0.9380 (90) | 0.7561 (33) |
| NEW/multi | original | 30 | 0.9470 (28) | 0.7444 | 0.1333 | 0.9643 (28) | 0.8889 (9) |
| NEW/multi | new | 70 | 0.9009 (62) | 0.7143 | 0.1286 | 0.9261 (62) | 0.7062 (24) |

| Arm | Cohort | Pre coverage | Post coverage | Claims/CV pre / post | Unsupported pre | Unsupported post | Incomplete / errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLD/single_verified | overall | 95.30% | 95.30% | 30.81 / 25.29 | 652 / 3081 (21.16%) | 0 / 2529 (0.00%) | 9 / 0 |
| OLD/single_verified | original | 89.67% | 89.67% | 31.00 / 24.80 | 215 / 930 (23.12%) | 0 / 744 (0.00%) | 6 / 0 |
| OLD/single_verified | new | 97.71% | 97.71% | 30.73 / 25.50 | 437 / 2151 (20.32%) | 0 / 1785 (0.00%) | 3 / 0 |
| NEW/single_verified | overall | 97.00% | 97.00% | 32.15 / 26.63 | 681 / 3215 (21.18%) | 0 / 2663 (0.00%) | 7 / 0 |
| NEW/single_verified | original | 95.33% | 95.33% | 31.77 / 26.40 | 188 / 953 (19.73%) | 0 / 792 (0.00%) | 2 / 0 |
| NEW/single_verified | new | 97.71% | 97.71% | 32.31 / 26.73 | 493 / 2262 (21.79%) | 0 / 1871 (0.00%) | 5 / 0 |
| OLD/multi | overall | 99.30% | 99.30% | 29.20 / 25.32 | 484 / 2920 (16.58%) | 0 / 2532 (0.00%) | 7 / 0 |
| OLD/multi | original | 99.67% | 99.67% | 29.50 / 25.93 | 132 / 885 (14.92%) | 0 / 778 (0.00%) | 1 / 0 |
| OLD/multi | new | 99.14% | 99.14% | 29.07 / 25.06 | 352 / 2035 (17.30%) | 0 / 1754 (0.00%) | 6 / 0 |
| NEW/multi | overall | 99.20% | 99.20% | 28.85 / 25.44 | 420 / 2885 (14.56%) | 0 / 2544 (0.00%) | 7 / 0 |
| NEW/multi | original | 99.33% | 99.33% | 28.73 / 25.43 | 116 / 862 (13.46%) | 0 / 763 (0.00%) | 2 / 0 |
| NEW/multi | new | 99.14% | 99.14% | 28.90 / 25.44 | 304 / 2023 (15.03%) | 0 / 1781 (0.00%) | 5 / 0 |

Under `single_verified`, the verifier reduced the claim count by 552 in each arm. NEW retained 2,663 claims versus 2,529 with OLD, while coverage rose from 95.3% to 97.0%. Both had zero unsupported claims under the automatic post-verification check. The in-pool job ID order before and after verification was identical in all 430 runs.

The single agent also returned malformed job identifiers on four OLD CVs, five NEW CVs and two independent-repeat CVs. They remained malformed after verification. The scoring code counts only IDs in the frozen pool and fills missing jobs using the embedding fallback. The per-CV records count malformed identifiers without publishing arbitrary response text. Neither multi arm returned malformed identifiers.

| Arm | Cohort | Billed USD/CV | Logical USD/CV | Physical API s/CV | Logical model s/CV | Wall s/CV |
| --- | --- | --- | --- | --- | --- | --- |
| OLD/single_verified | overall | 0.00985 | 0.00984 | 26.84 | 27.94 | 29.88 |
| OLD/single_verified | original | 0.00991 | 0.00991 | 27.71 | 28.97 | 31.26 |
| OLD/single_verified | new | 0.00982 | 0.00981 | 26.46 | 27.49 | 29.28 |
| NEW/single_verified | overall | 0.01009 | 0.01009 | 27.17 | 28.27 | 30.15 |
| NEW/single_verified | original | 0.01002 | 0.01002 | 26.04 | 27.12 | 29.17 |
| NEW/single_verified | new | 0.01013 | 0.01012 | 27.66 | 28.76 | 30.56 |
| OLD/multi | overall | 0.00400 | 0.00400 | 17.35 | 18.09 | 19.59 |
| OLD/multi | original | 0.00392 | 0.00392 | 17.02 | 17.77 | 19.42 |
| OLD/multi | new | 0.00403 | 0.00403 | 17.48 | 18.23 | 19.66 |
| NEW/multi | overall | 0.00385 | 0.00385 | 16.62 | 17.39 | 18.86 |
| NEW/multi | original | 0.00379 | 0.00378 | 16.09 | 16.85 | 18.52 |
| NEW/multi | new | 0.00388 | 0.00388 | 16.85 | 17.61 | 19.01 |

Logical usage retains the original token price and latency of cached logical calls. Billed usage includes physical retries and the measured message latency of those requests. Wall time includes the agent's local work. Per-CV records contain the returned orders, evidence denominators and the complete scoring order as job IDs. [Per-CV results](per_cv/) · [Machine-readable analysis](analysis.json)

## Independent OLD repeat on the original 30

| Paired contrast | Eligible / zero-IDCG | Mean | Sample SD | Mean absolute difference | Positive / zero / negative | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| OLD repeat − first OLD | 28 / 2 | -0.01124 | 0.0904 | 0.0375 | 5 / 15 / 8 | [-0.04669, +0.01913] |
| NEW − first OLD | 28 / 2 | -0.00115 | 0.0902 | 0.0409 | 6 / 19 / 3 | [-0.03438, +0.03052] |

The mean absolute change per eligible CV was 0.0409 across taggers and 0.0375 across two OLD runs. Their sample standard deviations were nearly identical. Both contrasts share the first OLD run and the same 30 pools. The repeat used a separate response cache. Its initial audit found zero logical response files, zero saved CV runs and zero physical requests. This one repeat measures run-to-run variation on the original subset. [Paired scores](paired_ndcg.csv)

## Offline extraction and ESCO agreement

| Documents | n | Tagger | Column | Span occurrences | One-word occurrences | One-word share |
| --- | --- | --- | --- | --- | --- | --- |
| cv | 100 | OLD | skill | 1243 | 242 | 19.47% |
| cv | 100 | OLD | knowledge | 3138 | 1968 | 62.72% |
| cv | 100 | NEW | skill | 1245 | 170 | 13.65% |
| cv | 100 | NEW | knowledge | 2932 | 1868 | 63.71% |
| job | 925 | OLD | skill | 11160 | 2047 | 18.34% |
| job | 925 | OLD | knowledge | 17709 | 9878 | 55.78% |
| job | 925 | NEW | skill | 10448 | 1397 | 13.37% |
| job | 925 | NEW | knowledge | 16737 | 9332 | 55.76% |

| Documents | Mean ESCO Jaccard | Median | Both empty |
| --- | --- | --- | --- |
| cv | 0.7778 | 0.8000 | 2 |
| job | 0.8208 | 0.8333 | 2 |

All 925 search embeddings were bitwise identical and all 100 pool orders matched. The first audit caught Chroma renormalizing 104 vectors on a read/write round trip (maximum absolute coordinate difference 1.49e-8). NEW was corrected using the original MiniLM input vectors retained in the OLD insertion queue before live labeling. Counts precede phrase deduplication and use P1 word boundaries. Jaccard uses retained production ESCO sets per document and excludes both-empty pairs. [Document counts and set sizes](offline_by_document.csv)

## Cost, timing and execution record

The experiment accrued USD 20.790115 of measured provider usage and USD 0.000000 of unresolved reservations against a USD 30 ceiling. Phase one cost USD 0.317316. At 100 new pairs, labeling cost USD 0.026227/pair and the forecast was USD 21.5995. The forecast retained the two-CV verified estimate and historical multi estimate. [100-pair checkpoint](hundred_pair_forecast.json) · [Per-request ledger](billed_calls.csv)

| Billing category | Physical messages | Settled USD | Held USD | Message seconds |
| --- | --- | --- | --- | --- |
| NEW/multi | 535 | 0.385084 | 0.000000 | 1662.3 |
| NEW/single_verified | 871 | 1.009353 | 0.000000 | 2717.5 |
| OLD-repeat/single_verified | 235 | 0.279723 | 0.000000 | 745.2 |
| OLD/multi | 563 | 0.399900 | 0.000000 | 1734.6 |
| OLD/single_verified | 841 | 0.984623 | 0.000000 | 2683.9 |
| adjudicate | 90 | 1.381296 | 0.000000 | 332.7 |
| label_primary | 700 | 10.696320 | 0.000000 | 2546.6 |
| label_second | 702 | 5.653816 | 0.000000 | 2420.0 |

| Stage | Measured wall minutes |
| --- | --- |
| First offline feature saved through final index audit | 54.93 |
| Phase-one live labels | 1.77 |
| Two phase-one OLD runs | 1.26 |
| agent-NEW-multi | 31.80 |
| agent-NEW-single_verified | 50.61 |
| agent-OLD-multi | 33.02 |
| agent-OLD-repeat-single_verified | 14.27 |
| agent-OLD-single_verified | 48.90 |
| labels-hundred | 3.06 |
| labels-remaining | 19.84 |

Phase two took 4.29 elapsed hours from the first saved offline feature through the final agent stage. The timed live labeling and agent stages accounted for 3.36 hours. The elapsed interval includes index checking and repair, process launches and stage transitions.

All 4,537 physical Messages requests settled successfully. The unchanged JSON repair path accounted for two extra Sonnet ratings and ten extra Opus adjudication requests. The first ten labeled pairs and two permitted OLD calibration runs were reused. Four label workers shared an atomic reservation ledger, with caches separated by experiment namespace. The only protocol amendment raised the total ceiling. All 700 new labels were committed in `8982ae9` before comparative runs, and paired ranking scores were computed after the planned arms finished.

A synthetic unsorted-ID check caught a pandas alignment issue in the paired CSV export before the first outcome analysis. The corrected export uses the frozen CV index. An independent standard-library calculation from the committed labels and job ID orders reproduced all cohort ranking metrics, the primary mean and sign counts, and every exported CV-to-score association.

## Limitations

Gold labels are model-generated, with no human verification. Both tagger variants use one seed. OLD is the Colab reproduction, not the original CPU checkpoint. The intervention bundles training duration and decoding. Retrieval is restricted to frozen pools, so the experiment cannot establish an open-index recall gain. The verifier and its automatic checker share evidence rules. Per-variant skill sets can affect what those rules accept. A zero unsupported rate and a reduction in claims must therefore be reported together. Claude generation may vary even for identical inputs. The single repeat characterizes this variation only on the original 30 CVs.
