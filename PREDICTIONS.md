# Predictions (written before the official runs)

## Setup: what "similar budget" means here
- Same network: ResNet-18 (torchvision, random init, 11.2M encoder params), same 8,000 test images, seed 0, AMP.
- Same number of epochs: 50.
  - SimCLR: 50 epochs of pre-training on the 100,000 **unlabeled** images (batch 256, two views,
    Adam lr 1e-3, cosine, temperature 0.5), then the encoder is frozen and only a linear layer
    (512 → 10) is trained for 100 epochs on the 5,000 labeled images (cheap: features only).
  - Supervised: ResNet-18 trained end-to-end for 50 epochs on the 5,000 **labeled** images
    (SGD lr 0.05, cosine, crop + flip augmentation).
- Not identical: SimCLR sees 20× more images (100k vs 5k) and does many more updates per epoch,
  but **uses no labels** for them. This is exactly what is being tested: can unlabeled data replace labels?
- Reference row: a **random (untrained) encoder** + the same linear evaluation, to show how much
  the pre-training adds.
- Deviation from the official STL-10 protocol: all 5,000 labeled images used once (no 10 folds).

Rule: with one seed, a gap of about 1%p or less counts as "no difference".

## Q1. Which is better on the test set: SimCLR + linear eval or supervised?
**Prediction:** SimCLR + linear eval is better, by about 5–10%p (roughly 65–75% vs 55–65%).
**Why:** supervised training has only 500 labeled images per class, so a ResNet-18 from scratch
overfits. SimCLR learns features from 100,000 images without labels; a linear layer on good
features needs few labels.

## Q2. How much does SimCLR pre-training add over a random encoder?
**Prediction:** a large gain, more than 30%p (random encoder + linear ≈ 30–35%).
**Why:** random features only capture low-level statistics (colour, brightness); the contrastive
task forces the encoder to learn object shape and parts.

## Q3. Does the supervised model overfit?
**Prediction:** yes. Training accuracy close to 100%, test accuracy much lower (gap > 30%p).
**Why:** 11M parameters and only 5,000 labeled images.

## Q4. How does pre-training behave?
**Prediction:** the NT-Xent loss decreases steadily (starting near log(511) ≈ 6.2), and "partner found"
rises above 80% by epoch 50, without collapsing.
**Why:** with heavy augmentation the task is hard at the start; the encoder gradually learns
features that survive cropping and colour changes.

## Summary
| Question | Prediction |
|---|---|
| Q1 SimCLR vs supervised | SimCLR better by 5–10%p |
| Q2 SimCLR vs random encoder | SimCLR better by > 30%p |
| Q3 Supervised overfitting | train ≈ 100%, train–test gap > 30%p |
| Q4 Pre-training | loss falls steadily, partner found > 80% |
