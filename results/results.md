| ID | Experiment | Test WER (mixed) | Test CER (mixed) | WER (light) | CER (light) |
|---|---|---|---|---|---|
| E0 | No correction (raw noisy OCR text) | 46.32% | 12.07% | 20.66% | 4.41% |
| E1 | Dictionary spell-checker baseline | 35.78% | 10.98% | 16.10% | 4.20% |
| E2 | BiGRU + attention seq2seq **(best)** | 10.15% | 2.86% | 4.49% | 1.10% |
| E3 | Transformer, light-noise data | 33.43% | 9.96% | 15.61% | 4.14% |
| E4 | Transformer, mixed-noise data | 29.51% | 9.03% | 15.84% | 4.51% |
| E5 | Larger Transformer, mixed-noise data | 23.32% | 6.97% | 11.50% | 3.08% |
