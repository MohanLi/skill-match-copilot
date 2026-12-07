# Downstream calibration on the frozen pools

The protocol was committed at `254741aa73a14f67f5f51adcc885c7a90a84f2e8` (04:30:00 UTC+8, 2 December 2026). The first live response was logged at 04:30:28. No comparative rankings or faithfulness outcomes were scored. The first ten new pairs have reusable final labels, and the first two original CVs have private, reusable OLD single_verified traces. [Protocol](PROTOCOL.md) · [Pair manifest](../../data/labels_ext/pairs_meta.json) · [Local calibration records](../p3_verifier/LOCAL_FILES.md)

## What was measured

| Work | Physical Messages requests | Metered USD |
|---|---:|---:|
| 10 Opus initial ratings | 10 | 0.164444 |
| 10 Sonnet initial ratings | 10 | 0.084582 |
| Opus adjudication of two disagreements, including one JSON repair | 3 | 0.047412 |
| OLD single_verified, djinni-cv-28678 | 10 | 0.010894 |
| OLD single_verified, djinni-cv-28988 | 8 | 0.009984 |
| **Total** | **41** | **0.317316** |

Costs use Anthropic token usage with official tariffs, rounded up to integer microdollars per physical request for budget enforcement. Before that rounding the same usage prices at $0.3173063. The original logical-call accounting can omit the first response of an internal retry. The experiment reserves full output and estimated input with margin before each physical send and settles it separately. All reservations settled. [Physical call ledger](calibration_calls.csv) · [Measured units and projection](calibration.json) · [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)

All ten new pairs belong to one DevOps CV. The label command took 106.4 s ($0.0296438 per completed pair). OLD single_verified averaged $0.010439 and 37.9 s per CV after loading the models. The two-CV command including startup took 111.8 s. OLD, NEW, labels and the independent OLD repeat use separate response caches. The canonical experiment ledger stays in `.cache/p3_ext/billing.sqlite`; keep that file and the caches for continuation.

| Remaining work after calibration | Units | USD per unit | Projected USD |
|---|---:|---:|---:|
| New label pairs | 690 | 0.0296438 | 20.4542 |
| single_verified, both variants and the OLD repeat | 228 | 0.010439 | 2.3801 |
| multi, both variants | 200 | 0.0042, historical | 0.8400 |
| **Phase two** | | | **23.6743** |

Total projected cost is $23.9916, leaving about $1.01 of headroom. The ten labels and two OLD CVs do not characterize most categories or NEW's tool use. Multi uses the original 30-CV estimate. At serial throughput the label and agent work projects to 6.05 h using measured label and verified timings and historical multi wall time. A rough further 1.78 h for the remaining 1,830 job/variant preparations uses the 35 s between the two ten-job calibration index writes. This small CPU sample includes contention from dev replay. Allow additional time for CV statistics, initialization and provider variability. [Historical multi measurements](../p3/metrics_agent.csv)

## Inputs and replay

All three Drive ZIPs passed CRC validation. Both NEW weight hashes exactly matched the committed seed-42 test-logits JSON sidecars. On CPU all four checkpoint/column combinations had zero differing sentences out of 3,174 dev sentences each. For NEW the committed dev JSONL uses the previous decoder, so its committed dev logits were checked against that JSONL by argmax/repair and then decoded with Viterbi for the reference. No P1 test scoring was performed. [Weights and replay counts](dev_replay.json)

The 100-CV seed-42 sample retained all original 300 ordered pair rows. It adds seven CVs in each original category, 280 same-category, 210 related and 210 other-category pairs. The union contains 925 unique postings. The calibration built OLD skills and embeddings for the 20 postings used by its two original CVs. Pool search in ToolBox takes a direct dot product on the ten selected vectors. The remaining job metadata and the offline span/Jaccard comparison belong to the next phase. The official ESCO vocabulary has 13,891 entries. The two P2/search encoders are pinned at `039a63443fa9b82b1f97d138de11646ec966016f` (ConTeXT) and `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (MiniLM).

## Reproducing the preparation on Windows

The CPU environment used Python 3.12 on a Core Ultra 5 125H, torch 2.11.0+cpu, transformers 5.22.1, pandas 3.0.1, pyarrow 23.0.1 and sentence-transformers 6.2.0. The two Djinni parquet downloads were 237,415,736 bytes (candidate profiles) and 145,859,589 bytes (postings). Public encoder assets totaled 530,482,299 bytes; the ESCO ZIP was 7,472,561 bytes. The models from Drive occupied 1,595,343,607 bytes compressed. Raw texts, weights, Chroma data and live response caches stay in ignored locations. The helper uses requests' certificate verification for ESCO after Windows urllib failed to verify the issuer.

From the repository root using PowerShell and the project Python environment:

~~~powershell
$env:PYTHONUTF8 = '1'
python -m pip install anthropic==1.14.0 python-dotenv==1.2.4 chromadb==1.5.9
python -m scripts.p3_ext_assets
python -m scripts.p3_ext_pairs
python -m scripts.p3_ext_replay
python -m scripts.p3_ext_calibrate prepare
~~~

The two live commands below were completed under the frozen protocol. The response caches and completed calibration records allow continuation without duplicating those calls.

~~~powershell
python -m scripts.p3_ext_calibrate labels --local-files /path/to/private-study
python -m scripts.p3_ext_calibrate agents
~~~
