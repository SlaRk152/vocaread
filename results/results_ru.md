| ID | System | Test WER (mixed) | Test CER (mixed) | WER (light) | CER (light) |
|---|---|---|---|---|---|
| R0 | No correction (raw noisy OCR text) | 47.81% | 11.89% | 22.09% | 4.43% |
| R2 | BiGRU + attention seq2seq, Russian (model only) | 13.30% | 3.00% | 5.85% | 1.20% |
| R2+G | R2 + rule-based guard (as used in the bot) | 14.22% | 3.18% | 6.76% | 1.30% |
