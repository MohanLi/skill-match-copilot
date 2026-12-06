# Matched-claim semantic verification study

## Population, blinding and sampling (before model dispatch)

Base commit `ca7d2f3`. No job-fit grades, new agent runs, ranking repair, missing-claim intervention or training. The target frame contains NEW single_verified and NEW multi preverify_ranking matched claims. Use the exact five strings (CV ID, job ID, skill, CV quote, job quote) as the observation, SHA-256 of their compact UTF-8 JSON array as the key. Assign duplicates to single_verified first, then to the first position in the stored ranking. Keep every source locator. There are 2,327 occurrences, 2,174 units and no duplicate with conflicting baseline strata. The scalar baseline is the repository's deterministic check_matched on both quotes and NEW features, using the CV's first 6,000 characters and the original job window (6,000 single, 3,500 multi). This replay does not reproduce subsequent LLM repairs that can change the identity of a claim.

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

Two candidate filters only: strict = Q1 yes and Q2 other than no; lenient = neither side no. Development proxies consist only of prior single-reviewer CV-side judgments. Positive means 是; 否 and 需要更多上下文 are nonpositive for this provisional precision comparison. They do not supply Q2 gold. Use a small pilot (first 18 reviewed development keys sorted by hash, grouped by CV/approach); inspect these only and clarify prompt wording once before running the complete final development pass. For the final choice, among candidates retaining at least 90% of all eligible proxy positives, choose the higher proxy precision among retained reference items. If neither qualifies choose higher positive retention, then higher precision. If precision ties among qualified candidates choose higher retention; complete ties choose strict. Zero retained gives precision zero. Report both candidates on the same final judgments and separate pilot spending. No target rate, prompt or rule may be changed on test. Store the exact chosen rule, prompt and implementation in a freeze commit; append its hash by a separate documentation-only receipt (a commit cannot contain its own hash).

## Locked second-phase analysis (requires returned human sheet)

Comparators are current deterministic check_matched, gap audit rule 1 (both quote hits or both ESCO), and rule 2 (job quote hit plus CV quote hit or an anchored raw/ESCO origin within the fixed ±80 squashed-character window). Use the identical inputs, ranking windows, extraction sets and URI-to-raw reconstruction described in the gap audit. The semantic filter can only remove baseline survivors. Replay all test survivors once after release. Use only the first-draw human labels for performance; require both responses for all unique sampled units before primary analysis. Do not count repeats as extra observations.

For stratum h, use inclusion weight N_h/n_h. For each method m, K_m is the keep indicator and Y is 1 when human Q1=yes and Q2≠no. Primary precision is sum(w K_m Y) / sum(w K_m). Report its paired difference semantic minus baseline. Relative true-claim retention = sum(w K_sem Y) / sum(w K_base Y), using the same denominator population, including rejected units when estimating absolute recall. Cluster bootstrap the 70 CV IDs with replacement 10,000 times, seed 20261204, multiply fixed design weights by each sampled CV's multiplicity in every arm, and recompute ratios and paired differences. Use percentile 2.5/97.5 endpoints; omit undefined replicates and report their count. This interval approximates CV variability with fixed stratum design weights; it is not an exact finite-population stratified interval. Only declare success if the primary improvement is ≥0.05 and its paired 95% lower bound >0, and relative true-claim retention is ≥0.90. Otherwise report that the criteria were not met.

Secondary precision replaces Q1=yes with Q1∈{yes,partial}, retaining Q2≠no. Report counts of kept unique matched claims per CV (including zeros), fraction of the 700 CV–pool-job positions with ≥1 kept claim, precision/retention for both deterministic rules, and incremental physical cost and latency per CV (also per nonempty ranking). Document that these are design-weighted test estimates for human outcomes. Counts/coverage can be computed exactly from the whole test frame. Report the two 3×3 repeat confusion tables, raw agreement and Cohen's κ per question (15 pairs; undefined κ disclosed). For semantic versus human, report side-specific weighted 3×3 tables and agreement only for model-eligible units with an actual judgment, with denominators. Do not impute semantic judgments for current rejects.

## Budget, limitations and release gates

Use a new private SQLite ledger and isolated receipts/cache under .cache/p3_verifier. Reserve an upper input estimate plus maximum output before every inference; settle from provider usage, keep ambiguous reservations charged. First phase ≤$1.50, total ≤$5. No charge is shared with the downstream study. Stop on credential or billing failures and report a sanitized category. The freeze receipt and returned human workbook are prerequisites for phase two.

A single annotator interprets sufficiency subjectively, especially for partial matches and occupational terms. Earlier judgments are provisional, single-sided and not independent gold. Quotes and near-duplicate wording can recur despite exact-key exclusion. The 90 earlier observations came from final outputs and some from other systems. The study addresses matched claims only. Ranking stays fixed, and an eventual live system could elicit different repairs. Batched items may influence one another. These results address faithfulness to the quoted evidence, not candidates' actual competence or employment outcomes.

## Phase-one freeze receipt

Preregistration and blinded sampling were committed at `51de8567ffdb747594b10170f31eebf5216bb6da` before model dispatch. The semantic code, final prompt v2, lenient rule, tests and development results are frozen at its child `a4b1164a3447e9ff3a81be7c8c5d9bcb25b8e3dd`. The optional agent setting defaults to off. This documentation-only receipt records that hash without amending either commit.

The strict and lenient rules kept 375 and 500 of 555 development-population survivors respectively, plus 25 and 40 of 49 auxiliary references. On the previous CV-side judgments the two retained 43/56 and 52/56 proxy positives. Only lenient cleared the prespecified 90% development retention floor. The 18 pilot and 122 final physical inferences cost $0.030607 altogether; no reservation remains outstanding. Two harmless JSON wrappers were normalized from cached responses. One batch missing a job-side judgment required one identical, separately charged full retry. All 140 request hashes were checked against the exact development-only batches. No test semantic judgments or human workbook answers were used. Model settings, evidence rules and prompt are fixed until the end of phase two. [Development record](development.json)

## 修订 1（2026-12-07）

本节取代原协议中由一名人工标注者提供标签的安排。Claude（聊天中）和 Codex（全新会话）独立标注。两者只看盲标表和标注说明，均不看对方答案、分层、抽样清单或任何核验输出。本 Codex 会话生成过抽样清单，不参与标注，也不打开或生成任何标注结果。

截至本修订提交前，Claude 已完成标注。Andy 提供的文件 SHA-256 为 `23275d83379716c3caa02acd04c4de154823c811f7cbb3be36f76fec038be42a`。此时测试集语义核验尚未运行，也没有人查看过任何测试集核验或比较结果。

Andy 对以下两类行盲标 Q1 和 Q2。标注时只看盲标表和说明，不看模型答案、入选原因、分层或核验输出。

- (a) 两个模型在 Q1 或 Q2 上答案不一致，或两个模型都将该行标记为拿不准的全部行。
- (b) 从其余行中按编号排序，用 Python 的 `random.Random(42).sample` 不放回抽取 30 行。

Andy 标过的行，两题均采用 Andy 的答案；其余行采用两个模型一致的答案。所有结果文档统一称为“模型标注 + 人工裁决”，不得称为“人工金标准”。

被测语义核验与 Claude 标注者属于同一模型家族，二者的误差可能相关，不能视为独立证据。除主结果外，另报两份敏感性分析：一份仅用 Codex 的标注，另一份仅用 Andy 盲标的行及其答案。后者包含全部争议行，应注明其选择方式。另在 (b) 类 30 行上，按 Q1、Q2 分别报告 Andy 与模型一致答案的完全一致率及分子、分母。

主指标的定义、两条成功标准、冻结的提示词和保留规则全部不变。

## 修订 2（2026-12-07）

取消修订 1 中 Andy 盲标 67 行的安排。判断这些引文需要软件工程领域知识，Andy 无法独立完成。Claude 为此写过术语解释，但当时已经看过两个模型的答案，依赖这些解释所得的标签不构成独立的人工判断。Andy 没有提交任何标签。截至本修订提交前，测试集语义核验尚未运行。

本次评估的标注来源统一称为“模型标注，无人工复核”。主结果采用全新会话中的 Codex 标注，其模型家族与被测核验不同；对照结果采用 Claude 标注，其模型家族与被测核验相同。两套标注分别计算原协议规定的全部指标。只有两套标注下都同时满足原来的两条成功标准，才判定达标。原主指标定义、两条数值标准、提示词和保留规则保持冻结。两份标注经校验并提交后才运行测试集。

67 行的待标表保留。未来如由具备相应领域知识的人独立盲标，只能作为明确注明的事后补充分析。两个模型均一次看完整张标注表，隐藏重复行不提供独立的自身一致性信息。
