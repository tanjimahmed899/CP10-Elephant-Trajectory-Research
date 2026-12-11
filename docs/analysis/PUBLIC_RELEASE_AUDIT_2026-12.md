# Public-release safety audit

**Audit date:** 2026-12-11  
**Audited ref:** `main` at commit `4241b0454f7335fe9b88c3d985389d1517288901`  
**Repository visibility:** Public  
**Scope:** Current tracked tree and selected text-file contents. Git history, binary payloads and third-party licensing were not fully audited.

## Snapshot

The recursive Git tree contained **1,721 files** with a combined blob-size total of **166,487,113 bytes (158.77 MiB)**. This is the sum of current file sizes, not GitHub's repository-size field.

| File group | Count |
|---|---:|
| CSV | 755 |
| Python | 386 |
| JSON | 273 |
| Markdown | 107 |
| TXT | 85 |
| PNG | 61 |
| NPZ | 20 |
| JPG | 6 |
| DOCX | 4 |
| PDF | 4 |

The `src/original/` directory contains 267 Python scripts, consistent with the README. No current-tree files with the extensions `.pt`, `.pth`, `.ckpt`, `.mp4`, `.mov`, `.avi`, `.pem`, or `.key` were found in the tree listing. This does not prove that secrets are absent from earlier commits.

## Findings requiring action

### 1. Derived wildlife trajectory/spatial artifacts need manual review

The public tree contains BAMBI Flight 6 georeferencing-related outputs, including:

- `experiments/historical_aggregate_evidence/Main Result 2.0/step6d_uncertainty_holdout/bambi_flight6/step6dk_georef/step6dk_track_geometry_summary.csv`
- The two `2s_to_2s_BAMBI_Flight6_secondary_frozen_inference_metadata_LOCKED.csv` and `2s_to_5s_BAMBI_Flight6_secondary_frozen_inference_metadata_LOCKED.csv` files under `.../k3_operational_warning/secondary_frozen_inference_v2/`.

The inspected headers include track identifiers, time windows, x/y ranges, canonical origins and metre-based track extents. The inspected headers did not show latitude/longitude columns. These are still spatial/trajectory-derived animal metadata and need a source-rights and sensitivity decision before being treated as unrestricted public artifacts.

There are also **20 tracked NPZ files**. Their binary contents were not inspected in this GitHub-side review. Review array keys, shapes, coordinate systems, sample identifiers and any embedded metadata locally before confirming they are safe to publish.

### 2. Local absolute paths are present in public text artifacts

Examples include the R9 coordinate-source/build-audit CSVs and the original K3C8 location-fix Python script. These contain Windows drive paths rooted in the research workstation. They are not evidence of a credential leak, but they expose local directory structure and make the archive less portable. Sanitize or regenerate these artifacts with repository-relative paths before a final public release.

The Stage 12 audit script's former Windows-path regular expression expected two backslashes after a drive letter and therefore missed ordinary paths such as `E:\AIUB\...`. This branch updates that check and adds separate detection for spatial-trajectory CSV headers.

### 3. Documents and images need rights/privacy review

The current tree contains four DOCX files, four PDFs, 61 PNGs and six JPGs. The two largest DOCX files are approximately 7.5 MiB each. The audit cannot establish whether these documents contain comments, tracked changes, author metadata, third-party content or material not cleared for public distribution. Image rights and any embedded source-frame/location information also require manual review.

### 4. The build summary is stale

`manifests/BUILD_SUMMARY.json` reports 1,036 files and 136,728,680 bytes. The current tree has 1,721 files and 166,487,113 bytes. The SHA-256 manifest has 1,035 data rows, so it also represents an older snapshot. Regenerate the manifests from a clean clone before using them as a current inventory.

### 5. Main branch protection is not enabled

The repository's only listed branch, `main`, was reported as unprotected. Require pull requests and prevent force-pushes before the next phase of public collaboration.

### 6. No general open-source license is selected

`LICENSE-STATUS.md` correctly states that public visibility does not grant reuse rights. Do not add a license until authorship, co-author/university policy and third-party terms have been checked.

## New detector workstream safeguards

The hard-negative dataset and YOLOv8 fine-tuning run are now documented separately:

- `data/elephant_hard_negatives/README.md`
- `experiments/elephant_detector_finetune_02/README.md`

The raw image directories, original split CSV, raw `args.yaml`, batch-preview images and checkpoint directory are ignored by default. Only sanitized manifests, aggregate metrics and reviewed plots should be considered for public upload. The filenames shown in the terminal listing do not establish dataset rights or model performance.

## Prioritized next steps

1. Review the 20 NPZ files locally and classify them as image-plane, canonicalized or world/georeferenced data.
2. Decide whether the BAMBI spatial/trajectory metadata and the four research documents may remain public.
3. Sanitize local workstation paths in the identified CSVs and scripts.
4. Regenerate the repository inventory and SHA-256 manifests from the current tree.
5. Enable branch protection for `main`.
6. Keep raw hard-negative images, YOLO checkpoints and unreviewed training configuration out of this public repository.

## Limitations

This is a read-only snapshot audit plus a small audit-script correction. It did not inspect all 755 CSV contents, all 273 JSON contents, any NPZ payloads, document internals, image metadata, or the full Git history. A clean result from a heuristic scanner is not proof of safe public release.
