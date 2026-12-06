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

## Run log · Browser Colab, before the B retry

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

## Run log · B attempt 2, before the next B launch

Attempt 2 ran on a replacement Colab T4 after the original runtime expired,
using the code from `1419a6f` and the same Python, PyTorch, Transformers and
seqeval versions as A. The operator reports a UTC start of
`2026-12-01T14:02:07.739046+00:00` from the first line of
`pilot_outputs/B/run.log` (1,675 bytes, SHA-256 prefix `0f5ce08263e042c5`).
The reported log mtime was 14:02:34 UTC, about 26 seconds after the start;
the process exit time was not independently measured. Preserve the original
bytes under `B_attempt2_infra/run.log`.
A's scores were already known; its four files had yet to be restored on this
runtime.

The encoder loaded, then the first batch stopped at `scaler.unscale_(opt)`
in `fit_model` with `ValueError: Attempting to unscale FP16 gradients.`
The operator checked all 198 encoder parameter tensors: Transformers 5.22.1
loaded the pinned checkpoint in FP16 by default and in FP32 with an explicit
dtype. No optimizer update, checkpoint, es score or val output occurred.
This exception did not trigger the numerical recovery. Preserve both
`pilot_outputs/B` and `pilot_weights/B` as `B_attempt2_infra` under their
respective parents before starting the next run.

B now requests FP32 encoder weights explicitly and checks every floating
parameter of the encoder, heads and CRFs before training. The initial path
still uses FP16 autocast and the scaler; the recovery still uses FP32 and
norm-1 clipping. Model structure, formal training settings, split and gate
remain those fixed in `b3b04b1`.

First run a separate engineering smoke check. The first 96 train sids are all
in frozen fit. Verify membership before opening train, then read and hash
only their byte prefix. Reserve every third row (32) for checkpoint selection,
GPU prediction and CPU timing; use the other 64 for updates. The check never loads
es or val sentences. Both smoke attempts use the formal training loop. After
the initial AMP pass has updated, scored, reloaded its best checkpoint and
predicted, inject one labelled smoke-only trigger to exercise fresh FP32
recovery and clipping. Each pass must complete at least two optimizer steps.
Smoke outputs have separate names and directories and do not enter the A/B
comparison. After smoke passes, launch formal B once at seed 42.

## Run log · Final run and decision

All times below are UTC on 2026-12-01. After the VS Code launch failed during
the sklearn import, A ran in browser Colab from 06:37:30 to 06:53:04. The
first B launch started at 06:53:07 and failed in the logging wrapper. The
second started at 14:02:07 on a new T4 runtime and failed at gradient
unscaling. The operator applied the verified `13e2195` patch in that same
second runtime and archived the failed B directories as `B_attempt2_infra`.

- **14:58:35–14:59:30, fit-only smoke.** GradScaler skipped both batches in
  each of the first four epochs. Both epoch-five updates succeeded. After
  checkpoint selection, save, reload and prediction, the forced recovery ran
  ten FP32 optimizer updates. The run completed GPU predictions for all 32
  fit-check sentences and three CPU timing passes. [Smoke summary](smoke_B/smoke_summary.json)
- **14:59:33–15:07:29, formal B.** The operator launched B once after the
  smoke check. Epoch 1 had nine skipped updates and epochs 2–5 had zero,
  leaving 511 optimizer updates. Epoch 3 had the highest mean es F1. Training
  took 284.7 s and peak CUDA allocation was 11,374,624,256 bytes (10.59 GiB).
  The run completed on the initial AMP path. [Formal B summary](B/summary.json)
- **After B.** The operator restored A's four original files from Drive,
  verified them against the backup and ran the comparison. Local CPU checks
  later reproduced the comparison and independently matched all 48 P/R/F1
  values across both columns, systems and four validation subsets.

### Execution details reported by the operator

1. seqeval 1.2.2 came from PyPI. The wheel embedded in the original browser guide was unused.
2. Drive was mounted read/write to save a copy of the final archive under `smc_runs/`. The operator reports that the existing backup directory was untouched.
3. The second failure log was preserved directly in the final archive. There was no separate log download. Its 1,675 bytes match the previously recorded SHA-256 prefix.
4. Some notebook steps shared a cell and subprocess output was streamed. The operator reports using the specified commands and arguments.
5. A and B used different Colab hosts. Their median CPU times were 69.74 s and 57.32 s, respectively, on the same 200 sentences with two threads. Host differences preclude a direct speed comparison.

Translated from the Chinese original committed at bd1b265; wording translated, content unchanged

**Stop and retain the current frozen system.** On all 993 validation sentences, A and B scored
0.5649 and 0.5880 on skill (Δ +0.0231), and 0.6564 and 0.6513 on knowledge
(Δ −0.0051). The observed skill change passed the −0.010 floor. Knowledge
missed the required +0.020 gain, closing the pilot at seed 42. [Pilot results](RESULT.md)
