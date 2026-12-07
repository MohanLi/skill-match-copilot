# Matched-claim semantic verification study

For the public history, see the [local file manifest and commit crosswalk](LOCAL_FILES.md). References to committing the returned annotations below describe the original study record.

## Population, blinding and sampling (before model dispatch)

Base commit `ee51fa5`. No job-fit grades, new agent runs, ranking repair, missing-claim intervention or training. The target frame contains NEW single_verified and NEW multi preverify_ranking matched claims. Use the exact five strings (CV ID, job ID, skill, CV quote, job quote) as the observation, SHA-256 of their compact UTF-8 JSON array as the key. Assign duplicates to single_verified first, then to the first position in the stored ranking. Keep every source locator. There are 2,327 occurrences, 2,174 units and no duplicate with conflicting baseline strata. The scalar baseline is the repository's deterministic check_matched on both quotes and NEW features, using the CV's first 6,000 characters and the original job window (6,000 single, 3,500 multi). This replay does not reproduce subsequent LLM repairs that can change the identity of a claim.

Original 30 CVs are identified by the frozen OLD-repeat cache. Their 655 units plus 27 previously inspected units from other CVs give 682 population development units. Of 90 published audit rows, 89 have distinct keys, 40 occur in this NEW frame. The 49 outside the frame are auxiliary development references only, accepted in their original final ranking. Development input includes the 555 deterministic survivors and 49 auxiliaries; comparisons over the NEW population and over the auxiliary set must remain identifiable. The 1,492 remaining units on the added 70 CVs are the test population. The first phase may stratify and package test units only. It must never send those units to the semantic model. A private development-only input is bound by the digest in sampling.json. Reviewers should see only the workbook and the guideline.

Use the a/b1/b2/b3/c/d/rejected hierarchy from the gap audit. Check acceptance before classifying; b1 tests the complete cached CV with skill_in_text, b2 tests exact normalized CV ESCO or the existing raw matcher, b3 is the remainder. Seed 20261203; in stratum order sort by key and use Python Random.sample, then draw 15 of the selected units for one repeat each and shuffle the entire sheet. The fixed first draw is the rating used for outcomes, irrespective of which blind row appears earlier. Use repeat rows only for reliability. sampling.json records the key, identifiers, zero-based [approach, ranking position, matched position], stratum, counts and hidden repeat flag. No human responses are committed.

| Stratum | Population | Unique draw |
| --- | ---: | ---: |
| a | 699 | 30 |
| b1 | 96 | 20 |
| b2 | 93 | 20 |
| b3 | 104 | 35 |
| c | 116 | 25 |
| d | 32 | 10 |
| rejected | 352 | 10 |

Blind workbook SHA-256: `833593e1b27e41056759e4c496c35246ae64eefbae592e2731d1c918498b898d`. Guideline SHA-256: `b0473964564b54695738db8c02ac141f7223cfe38ccfadb42c9ccb9e37906d63`. The workbook has 150 unique units and 15 hidden repeats. Q1 asks whether the CV quote supports possession. Q2 asks whether the job quote requires the skill; preferences and explicit duties qualify. Both use yes/partial/no. Partial includes incomplete compound skills or mismatched level with some evidence. No annotations at freeze.

## Intervention and development choice

A new, default-off semantic filter follows existing verification. It judges surviving matched claims only, never repairs or adds claims and never changes the rank, fit score or missing claims. Use the exact configured agent model (claude-haiku-5-5) and existing model settings. Send only local item number, skill and both quotes. Score each side independently; return the full set of IDs, Q1, Q2 and a short reason per item. Reject malformed, truncated, duplicate, unknown or incomplete responses without silently keeping or deleting items. Do not interpret quoted text as instructions. Use one batch per CV × assigned approach with surviving units, in stable key order, including only that phase's allowed claims. No call for empty rankings. Auxiliaries form separate CV × approach batches. No mixing CVs or splitting by inferred difficulty. This amortizes fixed prompt/latency and preserves a ranking as the calling unit. The upper output budget scales by item count.

Two candidate filters only: strict = Q1 yes and Q2 other than no; lenient = neither side no. Development proxies consist only of prior single-reviewer CV-side judgments. Positive means yes; no and more context needed are nonpositive for this provisional precision comparison. They do not supply Q2 gold. Use a small pilot (first 18 reviewed development keys sorted by hash, grouped by CV/approach); inspect these only and clarify prompt wording once before running the complete final development pass. For the final choice, among candidates retaining at least 90% of all eligible proxy positives, choose the higher proxy precision among retained reference items. If neither qualifies choose higher positive retention, then higher precision. If precision ties among qualified candidates choose higher retention; complete ties choose strict. Zero retained gives precision zero. Report both candidates on the same final judgments and separate pilot spending. No target rate, prompt or rule may be changed on test. Store the exact chosen rule, prompt and implementation in a freeze commit; append its hash by a separate documentation-only receipt (a commit cannot contain its own hash).

## Locked second-phase analysis (requires returned human sheet)

Comparators are current deterministic check_matched, gap audit rule 1 (both quote hits or both ESCO), and rule 2 (job quote hit plus CV quote hit or an anchored raw/ESCO origin within the fixed ±80 squashed-character window). Use the identical inputs, ranking windows, extraction sets and URI-to-raw reconstruction described in the gap audit. The semantic filter can only remove baseline survivors. Replay all test survivors once after release. Use only the first-draw human labels for performance; require both responses for all unique sampled units before primary analysis. Do not count repeats as extra observations.

For stratum h, use inclusion weight N_h/n_h. For each method m, K_m is the keep indicator and Y is 1 when human Q1=yes and Q2≠no. Primary precision is sum(w K_m Y) / sum(w K_m). Report its paired difference semantic minus baseline. Relative true-claim retention = sum(w K_sem Y) / sum(w K_base Y), using the same denominator population, including rejected units when estimating absolute recall. Cluster bootstrap the 70 CV IDs with replacement 10,000 times, seed 20261204, multiply fixed design weights by each sampled CV's multiplicity in every arm, and recompute ratios and paired differences. Use percentile 2.5/97.5 endpoints; omit undefined replicates and report their count. This interval approximates CV variability with fixed stratum design weights; it is not an exact finite-population stratified interval. Only declare success if the primary improvement is ≥0.05 and its paired 95% lower bound >0, and relative true-claim retention is ≥0.90. Otherwise report that the criteria were not met.

Secondary precision replaces Q1=yes with Q1∈{yes,partial}, retaining Q2≠no. Report counts of kept unique matched claims per CV (including zeros), fraction of the 700 CV–pool-job positions with ≥1 kept claim, precision/retention for both deterministic rules, and incremental physical cost and latency per CV (also per nonempty ranking). Document that these are design-weighted test estimates for human outcomes. Counts/coverage can be computed exactly from the whole test frame. Report the two 3×3 repeat confusion tables, raw agreement and Cohen's κ per question (15 pairs; undefined κ disclosed). For semantic versus human, report side-specific weighted 3×3 tables and agreement only for model-eligible units with an actual judgment, with denominators. Do not impute semantic judgments for current rejects.

## Budget, limitations and release gates

Use a new private SQLite ledger and isolated receipts/cache under .cache/p3_verifier. Reserve an upper input estimate plus maximum output before every inference; settle from provider usage, keep ambiguous reservations charged. First phase ≤$1.50, total ≤$5. No charge is shared with the downstream study. Stop on credential or billing failures and report a sanitized category. The freeze receipt and returned human workbook are prerequisites for phase two.

A single annotator interprets sufficiency subjectively, especially for partial matches and occupational terms. Earlier judgments are provisional, single-sided and not independent gold. Quotes and near-duplicate wording can recur despite exact-key exclusion. The 90 earlier observations came from final outputs and some from other systems. The study addresses matched claims only. Ranking stays fixed, and an eventual live system could elicit different repairs. Batched items may influence one another. These results address faithfulness to the quoted evidence, not candidates' actual competence or employment outcomes.

## Phase-one freeze receipt

Preregistration and blinded sampling were committed at `e7736daeccd55425551540d7bce73e5e1305f24b` before model dispatch. The semantic code, final prompt v2, lenient rule, tests and development results are frozen at its child `3d45baa0a657248c3afa73874a7b560ea067ace6`. The optional agent setting defaults to off. This documentation-only receipt records that hash without amending either commit.

The strict and lenient rules kept 375 and 500 of 555 development-population survivors respectively, plus 25 and 40 of 49 auxiliary references. On the previous CV-side judgments the two retained 43/56 and 52/56 proxy positives. Only lenient cleared the prespecified 90% development retention floor. The 18 pilot and 122 final physical inferences cost $0.030607 altogether; no reservation remains outstanding. Two harmless JSON wrappers were normalized from cached responses. One batch missing a job-side judgment required one identical, separately charged full retry. All 140 request hashes were checked against the exact development-only batches. No test semantic judgments or human workbook answers were used. Model settings, evidence rules and prompt are fixed until the end of phase two. [Development record](development.json)

## Amendment 1 (2026-12-07)

Translated from the Chinese original committed at 2181b3a; wording translated, content unchanged

This section replaces the original plan to obtain labels from one human annotator. Claude (in chat) and Codex (in a fresh session) will annotate independently. Each sees only the blinded sheet and instructions, without access to the other's answers, strata, sampling manifest or any verifier output. The present Codex session generated the sampling manifest. It will not participate in annotation or open or generate any annotation results.

Before this amendment was committed, Claude had completed annotation. The SHA-256 of the file Andy supplied is `23275d83379716c3caa02acd04c4de154823c811f7cbb3be36f76fec038be42a`. At this point semantic verification had not run on the test set and no one had viewed any test-set verification or comparison results.

Andy will blindly label Q1 and Q2 for the following two groups of rows, seeing only the blinded sheet and instructions, without access to the model answers, reasons for selection, strata or verifier output.

- (a) All rows on which the two models disagree on Q1 or Q2, or which both models flag as uncertain.
- (b) From the remaining rows sorted by ID, draw 30 without replacement using Python's `random.Random(42).sample`.

For rows labeled by Andy, use Andy's answers to both questions. For the rest, use the answers on which the models agree. All result documents must describe this as “model annotation with human adjudication” and must not call it a “human gold standard.”

The semantic verifier under test and the Claude annotator belong to the same model family. Their errors may be correlated and cannot be treated as independent evidence. Alongside the primary results, report two sensitivity analyses: one using only Codex labels and another using only the rows Andy labeled blindly and his answers. The latter includes all disputed rows and must state how they were selected. For the 30 rows in group (b), also report exact agreement between Andy and the models' consensus answers separately for Q1 and Q2, with numerator and denominator.

The primary metric definition, both success criteria, frozen prompt and retention rule remain unchanged.

## Amendment 2 (2026-12-07)

Translated from the Chinese original committed at 877bebc; wording translated, content unchanged

The plan in amendment 1 for Andy to blindly label 67 rows is canceled. Judging these quotes requires software engineering domain knowledge, and Andy cannot complete the task independently. Claude wrote explanations of the terms but had already seen both models' answers. Labels based on those explanations would not constitute independent human judgments. Andy has submitted no labels. Semantic verification had not run on the test set before this amendment was committed.

Describe the source of labels throughout this evaluation as “model-annotated, no human review”. Use the fresh-session Codex annotations for the primary results. Its model family differs from that of the verifier. Use Claude annotations for comparison. Claude belongs to the same model family as the verifier. Calculate every metric in the original protocol separately for both sets of labels. Declare success only if both original criteria are met under both sets of labels. The original primary metric definition, both numerical criteria, prompt and retention rule remain frozen. Run the test set only after both annotation files have been validated and committed.

Retain the sheet of 67 rows awaiting annotation. Any future independent blind annotation by someone with the requisite domain knowledge may be used only as an explicitly identified post hoc supplementary analysis. Both models saw the entire annotation sheet in one sitting. The hidden repeats do not provide independent information about within-annotator reliability.
