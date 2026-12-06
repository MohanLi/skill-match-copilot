# Learning-rate probe predictions

Each JSONL row contains one SkillSpan sentence. `sid` identifies the sentence and `source` identifies its source. `tokens` preserves the input token sequence. The aligned `gold` and `pred` arrays contain reference and predicted BIO tags, respectively.

Some development sentences contain U+30FC (KATAKANA-HIRAGANA PROLONGED SOUND MARK). JSON represents this token with a Unicode escape. The original tokens and labels are preserved so the saved predictions can be scored against the same input.
