# YOLOv8 elephant fine-tuning — run 02

**Source folder reported:** `Elephant_Research/YOLOv8_Elephant_Finetune_02` in Google Drive.

The terminal listing showed the following artifact groups:

- Training previews: `train_batch0.jpg`, `train_batch1.jpg`, `train_batch2.jpg`
- Label preview: `labels.jpg`
- Training summary: `results.png`
- Evaluation plots: confusion matrices and Box P/R/F1/PR curves
- Validation previews: `val_batch*_labels.jpg` and `val_batch*_pred.jpg`
- Configuration: `args.yaml`
- Checkpoints: `weights/best.pt` and `weights/last.pt`

The listing confirms filenames, not model quality, dataset size, class mapping, training settings or final metrics. Those details must be read from the actual files before they are documented as results.

## Public-release policy

This repository is public. The following are intentionally ignored by default:

- `weights/` and all model checkpoint formats.
- The original `args.yaml`, which may contain local paths or environment details.
- Train/validation batch-preview JPGs, which may reproduce source images.

Do not use `git add -f` to bypass these protections.

## Candidate public artifacts — only after review

1. A sanitized configuration summary (model family, image size, epochs, batch size, optimizer, seed and dataset split IDs; omit local paths and secrets).
2. Aggregate metrics exported from `results.csv` if available, with the evaluation split clearly identified.
3. Confusion matrix and metric curves after checking that they contain no raw image tiles or sensitive metadata.
4. A provenance note documenting the source dataset, hard-negative split, software versions and checkpoint SHA-256 hashes. Publish hashes, not weights, unless redistribution rights are confirmed.

## Required checks before reporting performance

- Confirm the dataset YAML class names and class IDs.
- Confirm that the hard-test split was not used for training, tuning, early stopping or checkpoint selection.
- Compare the baseline and fine-tuned detector on the same untouched test set.
- Report precision, recall, mAP@0.5 and mAP@0.5:0.95, per-class results, and the false-positive trade-off.
- Record the exact Ultralytics/PyTorch versions and the checkpoint hash.
- Distinguish validation metrics from held-out test metrics.

A successful training run or attractive plot is not, by itself, evidence of improved generalization.
