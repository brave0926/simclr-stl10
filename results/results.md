| Method | Labels used | Training | Final test acc (%) |
|--------|-------------|----------|--------------------|
| SimCLR + linear eval | 5,000 (classifier only) | 50 ep. pre-training on 100k unlabeled + 100 ep. linear | **74.40** |
| Supervised (end-to-end) | 5,000 | 50 epochs | 70.47 |
| Random encoder + linear eval (reference) | 5,000 (classifier only) | no pre-training + 100 ep. linear | 37.99 |
