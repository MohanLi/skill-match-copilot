# Frozen P1 test protocol

The final system uses separate skill and knowledge BIO taggers initialized from
`jjzha/jobbert-base-cased`. Each run uses the 10-epoch budget, learning rate
`3e-5`, batch size 16, maximum length 128 and the best dev checkpoint. Use
legacy word windows (stride parameter 96) and word-level Viterbi with hard BIO
constraints. Uncovered words are forced to O. Use every seed from 42 through 46
for both columns. The repository default remains `argmax_repair`.

## Selection and scope

All method selection used dev. The prespecified rule required a positive mean
paired dev F1 difference and at least four nonnegative differences in five
seeds for each column. Viterbi passed in both columns at commit `e9e5d62`.
[Dev selection and per-seed results](../train_study/decoding_dev_study.json)

A learned CRF would introduce trainable transition weights and another model
selection experiment. Hard constraints already improved both dev endpoints
with the frozen emissions, so this evaluation does not train a CRF. The
subtoken-window option was implemented separately. All 43 words left uncovered
by legacy windows on dev were outside gold spans in both columns. Restoring
their coverage alone could recover zero gold spans; the final system therefore
uses the evaluated legacy windows.

## Final evaluation

Report strict typed span precision, recall and F1 using exact boundaries and
the default-mode seqeval convention of `scripts/p1_score_preds.py`. List each
seed and report the arithmetic mean and sample standard deviation across the
five seeds. Compare against the committed, seed-matched e10 + argmax_repair
and repro_e4 + argmax_repair scores. Report paired differences, positive seed
counts, two-sided Student t intervals/tests and two-sided exact sign tests
(discard zero differences for the sign test). Interpret these across seeds
conditional on the public evaluation sentences. Source and uncovered-word
breakdowns are descriptive.

Before decoding, require byte-identical replay of all ten committed e10 test
prediction files and matching reference SHA-256 values.
After freezing the decoder, run the final Viterbi test comparison once and
independently verify the saved predictions with seqeval. The earlier four- versus
ten-epoch comparison had already used the same public test split (see the
[committed scores](../train_study/final_scores_5seeds.json) at `86a75ac`).
Keep all ten results regardless of outcome.

## Post hoc dev diagnostic — not used for selection

A left-to-right diagnostic maps an orphan I-X to O and uses the repaired
previous tag for the next transition. Its mean dev F1 was 0.5703 for skill
and 0.6362 for knowledge, above Viterbi (0.5679 and 0.6328) in all ten runs.
This supports a mechanism for the precision gain: promoting a stray I to B
can create a spurious span. The diagnostic does not uniquely attribute the
gain and will not run on test. The frozen decoder is Viterbi.
[Diagnostic figures and per-seed scores](../train_study/decoding_dev_study/diagnostics.json)
