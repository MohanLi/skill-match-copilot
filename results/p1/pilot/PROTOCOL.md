# Seed-42 JobBERT / DeBERTa pilot

## Data and independence

Use only the official SkillSpan train JSON at revision
`2ccf3de5b5af7a5409b8dd814fb1315dd6e0ae1b` (SHA-256
`5e884c3426087d14fc437d328eb72132082edbfe1e776292ae0e6e9b36c1e1f6`).
The 4,800 records contain 80 contiguous TECH posting blocks (idx 1–80) and
60 HOUSE posting blocks (idx 81–140), consistent with the original paper's
training posting counts. Use (source, idx) as the posting key. A sid is
`train-` followed by the zero-based JSONL line index. No posting crosses sets.
[SkillSpan, Table 2](https://aclanthology.org/2022.naacl-main.366.pdf)

[The split manifest](split.json) contains every sid, the source-specific counts,
the excluded duplicate sids and the CPU sample. With one Python Random(42),
shuffle sorted posting IDs for HOUSE, then TECH. Assign the first 70% of each
source's postings to fit, the next 10% to es and the rest to val. Preserve file
order within each split.

| Split | Sentences | Postings | HOUSE / TECH sentences | HOUSE / TECH postings | Skill spans | Knowledge spans |
|---|---:|---:|---|---|---:|---:|
| fit | 3,318 | 98 | 1,109 / 2,209 | 42 / 56 | 1,553 | 2,164 |
| es | 489 | 14 | 183 / 306 | 6 / 8 | 205 | 250 |
| val | 993 | 28 | 375 / 618 | 12 / 16 | 463 | 555 |

The primary analysis includes all 993 val sentences. Exactly 177 val rows have
the same case-sensitive token sequence as a fit row. A descriptive sensitivity
analysis excludes these rows, leaving 816. By agreement, the val/official-dev
duplicate count and the secondary score excluding duplicates of both fit and
official dev are unavailable. There is no precomputed train-sid mask. Official
dev/test, their predictions and their logits remain sealed throughout.

## Fixed systems

Only seed 42. Fit updates weights, es selects the earliest best epoch, and val
is scored after checkpoint selection. No val-driven changes or extra candidates.

- A retrains two independent `jjzha/jobbert-base-cased` classifiers with the
  existing training loop, each in a fresh process. Pin model revision
  `eee1c8da6200fbaf2e2dcba53d54f6363f7a16dd`. Use 10 epochs, lr 3e-5,
  batch 16, length 128, linear decay with 10% warmup, weight decay 0.01,
  clipping norm 1 and the existing length bucketing and first-subtoken loss.
  Preserve the frozen checkpoint criterion: per-column strict F1 on the
  truncated first-subtoken es predictions with the training loop's argmax.
  Final inference uses legacy windows and hard BIO Viterbi.
- B uses one `microsoft/deberta-v3-base` encoder at revision
  `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`, two independent linear heads
  and two linear-chain CRFs. Keep the original skill and knowledge layers.
  Score first subtokens only. Each head learns start, end and transition
  scores, with sentence-initial I and O-to-I forbidden. Minimize the sum of
  the two per-sentence mean negative log likelihoods in FP32. Use 5 epochs,
  lr 3e-5, batch 32, max length 256, AdamW with weight decay 0.01 on matrix
  parameters, linear decay with 10% warmup, mixed FP16 encoder training and
  no initial gradient clipping. Retain the epoch with the highest unweighted
  mean of the two es strict F1 values under CRF Viterbi. Use first-subtoken
  truncation in training and whole-word subtoken-budget windows for inference,
  retaining the most central occurrence and decoding over each whole sentence.
- The sole numerical fallback for B is one fresh seed-42 restart in FP32
  with gradient clipping at norm 1. Trigger only on nonfinite loss, nonfinite
  unscaled gradients after loss-scaler recovery, or mean training loss exceeding
  four times epoch one's mean in two successive epochs. A recoverable FP16
  scaler overflow may skip an update. Record the trigger and both attempts.
  Stop on repeated failure. Infrastructure failures do not authorize new settings.

B's training budget, learning rate, batch, length and warmup were informed by
the external project's documented setting. Its GitHub repository at
`116a56b6922e91a8fcae91ff5274719b8a7b255c` has no repository license identified
by GitHub and no root LICENSE file. Its model card separately declares
Apache-2.0 for the model. This implementation uses the published settings and
independently implements the model and CRF using PyTorch. Both systems start
from base encoders. [Reference model card](https://github.com/MSR327/skillspan-ner/blob/116a56b6922e91a8fcae91ff5274719b8a7b255c/MODEL_CARD.md)

## Scoring, timing and decision

Compute exact typed span P/R/F1 independently for skill and knowledge with
default-mode seqeval as in `scripts/p1_score_preds.py`. Report all-val,
HOUSE, TECH and the fit-deduplicated sensitivity set. A single seed determines
only whether to continue. It cannot establish an effect across seeds.

Continue to five seeds only if both unrounded conditions hold on all val:
knowledge F1(B) minus F1(A) >= 0.020 and skill F1(B) minus F1(A) >= -0.010.
Otherwise stop and keep the frozen system. Do not launch further seeds.

Use a Colab T4. Record es curves, wall time, peak CUDA allocated memory, numbers
of parameters, hardware, library versions and recovery status. Benchmark both
systems on the same Colab CPU and the manifest's 200 val sids, selected by a
fresh Random(42).sample on ordered val. Use two PyTorch CPU threads, batch 16,
one warmup on the first 16 sentences, then three timed passes over all 200.
Report median wall time including tokenization and word decoding for both
columns, excluding model loading, disk I/O and scoring. A runs its two encoders
sequentially. These CPU measurements describe the Colab machine.

## 运行记录 · Browser Colab, before the B retry

A completed on the code from `29cc57e`. Its all-val scores were already
visible when this entry was made (skill F1 0.5649, knowledge F1 0.6564).
On B's first launch, Transformers called `sys.stdout.isatty()` while loading
the encoder in `AutoModel.from_pretrained`. The pilot's redirected stream
(`Tee`) lacked that method and raised `AttributeError` before the first
training batch. The attempt produced no checkpoint or val output.

B will use the commit containing this entry and the logging fix. The only
runtime code difference from A is the `Tee` wrapper. B's model and training
configuration remain as frozen in `b3b04b1`; the split, seed and decision
rule also remain fixed. This infrastructure failure did not trigger the
protocol's numerical recovery. Keep A's original outputs. Before launching
B once more, rename both `pilot_outputs/B` and `pilot_weights/B` to
`B_attempt1_infra` under their respective parents. If the original Colab
runtime has expired, recover A and the first B log from the Drive backup.
