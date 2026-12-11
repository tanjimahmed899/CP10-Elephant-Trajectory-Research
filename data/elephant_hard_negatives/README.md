# Elephant hard-negative dataset

**Source folder reported:** `Elephant_Research/Hard_Negative_Clean` in Google Drive.

The available directory listing showed:
- `hard_negative_split.csv`
- `train/negative/`
- `hard_test/negative/`

Example filename prefixes in the listing included Tiger, Monkey and Lion. The listing was truncated, so this document does **not** claim a complete image count, species inventory or split balance.

## Public-release policy

This repository is public. Keep the raw image directories and original split CSV local until all of the following are checked:

1. Source and redistribution rights for every image source.
2. Whether images contain people, vehicle plates, private property or sensitive location metadata.
3. Whether the split CSV contains local absolute paths, source URLs with access tokens, personal information or precise coordinates.
4. Whether the hard-test set has been kept separate from training and model-selection decisions.

The raw paths are ignored by the repository's `.gitignore`. Do not force-add them.

## What may be published after review

- A sanitized split manifest with stable, non-identifying sample IDs, split, class label, source attribution and license/permission status.
- Aggregate class and split counts.
- SHA-256 checksums where sharing hashes is permitted.
- A short provenance note describing how negatives were selected.

Do not publish the original images merely because the dataset is called "hard negative". A public GitHub repository is not a private backup. Keep the complete dataset in approved storage and use a controlled share for collaborators when redistribution is not permitted.

## Local folder layout

```
data/elephant_hard_negatives/
├── hard_negative_split.csv   # local-only original; review before making a public copy
├── train/negative/           # raw images; local-only
└── hard_test/negative/       # raw images; local-only
```
