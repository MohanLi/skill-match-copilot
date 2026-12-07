# Local study files

The original research record on the author’s machine contains the following files. Under the [repository data policy](../../README.md), the public research history omits these private evidence records. Request the files from the author and place them under a directory of your choice, keeping the relative paths below. SHA-256 is computed over each file’s original bytes at the final local research checkpoint.

| Path relative to the private directory | Use | SHA-256 |
|---|---|---|
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-102733.json` | Frozen pair-level ratings and adjudication for downstream calibration | `d91a60c80bb2c17a8e1c9ed7c6c2162970d64069610352f134eb6e119742ec17` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-110899.json` | Frozen pair-level ratings and adjudication for downstream calibration | `d4dd6aab1eb5cfbc8f20068db835fb3aec82f040406cadd53a270d9587441d3d` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-135117.json` | Frozen pair-level ratings and adjudication for downstream calibration | `0ddfc57214c168241fe6070862a24c4a9b7f69e5125bf34e1f0b9d95238f52b6` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-14589.json` | Frozen pair-level ratings and adjudication for downstream calibration | `1c283770a5fbbf9caa4a44a4016393763fb47d914be5563e71f2847e22d4b2d7` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-25470.json` | Frozen pair-level ratings and adjudication for downstream calibration | `4b3b73d3b722abb1556fe4748e2821b9d8fe9a65789f4f540083f0ef7fbf76b5` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-26213.json` | Frozen pair-level ratings and adjudication for downstream calibration | `d5f2b83e9435d9e32d10e9e8919ff40666d165ebcd983f45a47e4958afd56a15` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-64406.json` | Frozen pair-level ratings and adjudication for downstream calibration | `da05004a1175bfdc31145dbb76ac80e691a36366c5b63f4ee63e17211645a084` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-78017.json` | Frozen pair-level ratings and adjudication for downstream calibration | `79f17bf295c5d7c0130f7367d1114801badcd6407c94f36ba4e66b102bbe0015` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-79366.json` | Frozen pair-level ratings and adjudication for downstream calibration | `654a8735ef485319baeb2e7d762a2eb41f56f1f31e5c49398b72784842357c4d` |
| `data/labels_ext/calibration/djinni-cv-27319__djinni-job-83335.json` | Frozen pair-level ratings and adjudication for downstream calibration | `ce606952269af7b0984de1ff31ec74d39971857d071d586ac16cd97b1d1eb3b8` |
| `results/p3_verifier/p3_verifier_gap.md` | Prior single-reviewer audit with both quotes; input to the development/test split | `2d59c3a4b620c2aba9afc2e24635597f585a341d617845658c1e4e9c69c0c57b` |
| `results/p3_verifier/p3_verifier_labels_claude.json` | Comparison model annotations, including both quotes and side-specific judgments | `23275d83379716c3caa02acd04c4de154823c811f7cbb3be36f76fec038be42a` |
| `results/p3_verifier/p3_verifier_labels_codex.xlsx` | Primary model annotations, including both quotes and side-specific judgments | `d2c5a9ea51b3531147d81afdacf39dc115343b0e867ac170d0b9da0311c04188` |

The gap audit was translated after it was archived. Its earlier Chinese edition had SHA-256 `6472dedd748d86eb244872dd31e558856148dd0d06980856513ddd0ba26be6cd`. Both editions are local-only.

## Supplying the files

Pass `--local-files DIR` to the study entry point. The sampling script reads the gap audit. The verifier replay, deterministic controls and verifier analysis use the gap audit and both annotation files. Downstream calibration in labels mode and downstream labeling use the ten calibration records. The other private experiment caches, models and ledger referenced by the original protocol are still needed for their respective stages.

For example, with the frozen outputs and local caches in place, the following command scores existing judgments offline:

```sh
python -m scripts.p3_verifier_test_analysis --local-files /path/to/private-study
```

## Residual excerpts

Some text in this public branch matches dataset text. The retained downstream label CSVs follow the main branch’s label format and include excerpts in model rationales and in the rater table’s present and missing fields. Public SkillSpan predictions preserve benchmark tokens. A few documents contain illustrative examples. The branch does not claim to be free of all verbatim text. Its history excludes the thirteen evidence files listed above.

The common main history also retains earlier Djinni agent traces. Across seven ancestors of the common base, 232 distinct JSON paths contain paired CV and posting quote fields. For example, `236cb7cf2d682b8124933da907418270b2ca37cf` contains `results/p3/traces/multi_agent/djinni-cv-105449.json`. These paths are absent from the common base and from every research snapshot after that base. The original and public identifiers for these main ancestors are identical.

## Commit crosswalk

The table covers every research commit after the common base `dd9dc9e9791abae7afc4ea5288cb27e9b2c10465`, in original order. Each row identifies the corresponding historical checkpoint. A checkpoint that introduced only local evidence has an empty public change. The public documentation and local-input changes were appended after the last mapped commit.

| Original commit | Public commit | Subject |
|---|---|---|
| `7ab109dd5bc7d0d2d2b3e11b2a89ed9951387a5d` | `7ab109dd5bc7d0d2d2b3e11b2a89ed9951387a5d` | Reproduce the P1 tagger baseline on Colab T4 with seed 42 and 4 epochs |
| `efa1a4a1cac0f59833e1b67f6d683794e561a3f0` | `efa1a4a1cac0f59833e1b67f6d683794e561a3f0` | Record P1 skill and knowledge tagger study at 4 and 10 epochs |
| `86a75ac76f5fc5046980cade28027b80ccd8ac9b` | `86a75ac76f5fc5046980cade28027b80ccd8ac9b` | Complete the five-seed paired P1 training study with seeds 45 and 46 |
| `77e0ca4b30024f1f99ac825dc62b8230a7a5f98a` | `77e0ca4b30024f1f99ac825dc62b8230a7a5f98a` | Add dev-only span diagnostics, subtoken windows and constrained BIO decoding |
| `e9e5d62333c9058a49877a51b3174eb82bfb5091` | `e9e5d62333c9058a49877a51b3174eb82bfb5091` | Record frozen dev logits and select Viterbi for both e10 taggers |
| `c766ba9ac762b36944604e38972d2b1609d4b462` | `c766ba9ac762b36944604e38972d2b1609d4b462` | Freeze the ten-run P1 Viterbi test protocol and archive the post hoc dev diagnostic |
| `f81646f4998022b3ddbae88f93ea0ea23373597d` | `f81646f4998022b3ddbae88f93ea0ea23373597d` | Archive frozen test emissions and verify all ten legacy byte replays |
| `5f29e8b064e8d1f094c0b31ba083d76a56d67707` | `5f29e8b064e8d1f094c0b31ba083d76a56d67707` | Gate test decoding behind a one-shot frozen protocol |
| `d50f26435008558c1a00cb192f56923c3324d36b` | `d50f26435008558c1a00cb192f56923c3324d36b` | Record the one-shot frozen test scores and all ten seed predictions |
| `57d5c7c0a499c4b298665176f77a13c954316282` | `57d5c7c0a499c4b298665176f77a13c954316282` | Update P1 report with frozen training, dev selection and final test evidence |
| `0d4111a3edd9bb1347ccb977b68e7c9e41c4f646` | `0d4111a3edd9bb1347ccb977b68e7c9e41c4f646` | Clarify the Colab baselines and the dev-only BIO diagnostic |
| `5e48a6d5f38eac0ce4aba4389d45a0749bdabc89` | `5e48a6d5f38eac0ce4aba4389d45a0749bdabc89` | Lock the expanded Djinni pools and isolate downstream calibration |
| `254741aa73a14f67f5f51adcc885c7a90a84f2e8` | `254741aa73a14f67f5f51adcc885c7a90a84f2e8` | Freeze the paired P3 downstream protocol before live calibration |
| `708cb2b3aefea9a708951e960f269d772d130468` | `3be57111fa5a0c512b0ec58afbcd3872e825567e` | Retain the first ten dual ratings and their adjudications |
| `3793910c1fd54b8342d4f55ed4ff630f673d6e0f` | `fbce79a77a1a9e18c1421cdcf18783b5bf2ed1e0` | Record downstream replay, metered calibration and phase-two projection |
| `5a67bdb0ba771bec34c747a14362972ccd52f146` | `54e4eacd08335346a49ce3c69fe35e6d468d9af1` | Raise the downstream experiment ceiling to USD 30 before phase two |
| `f19c63e752153adf96d6b5d881b884f210281d29` | `430b2c69607a8e9da191659664c312be399da1ba` | Run the frozen downstream comparison with durable receipts and paired analysis |
| `d813a37823d7c202b2bcd30ba5bdd825503ec1cb` | `9d9e014cfc8ed4af393292344b4122b4a2bcf129` | Stop on permanent usage quotas even when the provider returns HTTP 429 |
| `98ab4dd56bdf7f7486ff75d6e4026b204749ce20` | `b40b2d20b5833b5fcc84574d5fbc42db5d31b1e4` | Replay original MiniLM inputs to preserve bitwise-identical pool embeddings |
| `ef383e860e61636bcce91524f881fdb71e750279` | `52244c364e13a40cdf1e9aa39e7209ff593d828d` | Record paired offline skill extraction and ESCO overlap for 1,025 documents |
| `57a414e2d11de45ff0b7a6e673a26afdaa8d4bcf` | `3e5eb1e04c5cad365f251eb7664f017cea1c873c` | Retain returned job IDs alongside eligible fixed-pool rankings |
| `8982ae95d160288d93df7bab813892f80bb1fe90` | `5effade46c7d8288369f428b0af469e88a59963b` | Commit all 700 new dual ratings and adjudications before comparative runs |
| `c3e78ded96f9a071ff905738c604f29fa2813656` | `460d65abad04f82dd7d081a74c6dcd7d5b8fa96c` | Align repeat scores by CV ID in the paired result export |
| `9cc4ac1584ebc40259e29aa1d5367ee2b8cc1096` | `e10fa82bbae610499e21da606415a5a2c7a952b2` | Record text-free pre- and post-verifier rankings, evidence counts, costs and latency for 430 CV runs |
| `360957ca40e6160828dd3eeab7c1e8efe6bc7e41` | `f45db5259368e4dc7538c0a3b28748f98a03a5c6` | Report the frozen downstream outcomes, run-to-run noise and full experiment bill |
| `ca7d2f3fd8f4b57c0e63dd0ffe83ce065f359613` | `ee51fa5500ab456230e6b105a949fabc07e3fef9` | Add the 100-CV downstream tagger comparison to the P3 report |
| `51de8567ffdb747594b10170f31eebf5216bb6da` | `e7736daeccd55425551540d7bce73e5e1305f24b` | Freeze matched-claim verifier protocol and blinded annotation sample |
| `a4b1164a3447e9ff3a81be7c8c5d9bcb25b8e3dd` | `3d45baa0a657248c3afa73874a7b560ea067ace6` | Freeze optional matched-claim semantic verifier and development selection |
| `0ee707cd27f6304bbf99ed5674e5b458076e3882` | `7fc13a8d6c90371b3ca2923863dbcc838e871f8a` | Record semantic verifier freeze commit and release gate |
| `f907c6e32fbf4e804f43cb67e59470a71aff7f76` | `2181b3a29b3559183040aa563057166820bf2bf3` | Amend verifier protocol for independent model labels and blind adjudication |
| `9d601846f0728c8b4c7fe89167be00bb6e42b88b` | `877bebc0e4f95be2809fa62678de1b30f62656d0` | Preregister dual model annotation decision before test replay |
| `8671e29ef2690cffc824967766848a22253ab450` | `b6c3418d1a29a676f31ae722535345a129e4a5df` | Lock both verified model annotation files before semantic test replay |
| `c48757e54cb9cffe854b808e8d71d0cbd5851c90` | `05dbe5e8ca0ebe4c303d716c8f47faddf2c46b76` | Evaluate the frozen semantic verifier against both model annotations |
| `84af8ec5cd6a792795fad056761cd69cedcd3a66` | `32ea7225fbdaa789c505bf8f65b9e966dd2bb167` | Summarize verifier evidence in P3 and archive the original gap audit |
| `8bbe89ddac3166cbf2c57a54aa34109f428508ce` | `25b9d0fdee5bf710e1ab18cbfd3dcaed12dd95e1` | Clarify the scope of the frozen tagger and verifier comparisons |
| `51333e75d0d1cd0c907786b9d26796159b18459f` | `92ce1398ac2850d78eb2cd40a67dfaddac506280` | Document test reuse and post-repair claim coverage |
| `d5f3189d5b2323c0bb16d3aa906ea0f9f747f6d2` | `c45658856f08de0efb3630e0e51545e1fda80066` | Translate verifier study records and document frozen annotation formats |

The following external dataset and encoder revisions cited in the protocols and results keep the same identifiers: `039a63443fa9b82b1f97d138de11646ec966016f`, `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `86255174c6c378a2b52cd7e81d79002c64d899a6`, `b56a6054c10f1266a141e37c8df66c79ff2863af`. SHA-256 file digests are content checksums and remain as recorded in the original study.
