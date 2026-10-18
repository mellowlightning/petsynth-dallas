#!/usr/bin/env bash
# Acquire and pin the source dataset (ds004856 v1.3.0) and the synthesis model.
# Usage: bash scripts/01_download.sh <bids_root> [--get]
#   <bids_root>  where the BIDS dataset should live (e.g. /data/dlbs-taupet)
#   --get        also download T1w and tau PET images (otherwise metadata only)
set -euo pipefail

ROOT=${1:?usage: 01_download.sh <bids_root> [--get]}
GET=${2:-}
SNAPSHOT=1.3.0
MODEL_URL=https://github.com/DeMONLab-BioFINDER/karlsson_synthetic_taupet.git
MAN="$ROOT/derivatives/manifest/provenance"

# 1. Dataset: DataLad clone pinned to the snapshot tag
if [ ! -d "$ROOT/.datalad" ]; then
  datalad clone https://github.com/OpenNeuroDatasets/ds004856.git "$ROOT"
fi
git -C "$ROOT" checkout -q "$SNAPSHOT"
mkdir -p "$MAN"
git -C "$ROOT" rev-parse HEAD > "$MAN/dataset_commit.txt"
echo "$SNAPSHOT" > "$MAN/dataset_snapshot.txt"

if [ "$GET" = "--get" ]; then
  # Only what the project uses: T1w (input) and tau PET (validation)
  ( cd "$ROOT" && datalad get -J 4 sub-*/ses-*/anat/*_T1w.nii.gz sub-*/ses-*/pet/*trc-18FAV1451*_pet.nii.gz )
  ( cd "$ROOT" && find sub-* -name '*.nii.gz' \( -name '*_T1w*' -o -name '*AV1451*' \) -print0 \
      | xargs -0 sha256sum ) > "$MAN/source_sha256.txt"
fi

# 2. Model: pinned commit + weights checksum
MODEL="$ROOT/code/sourcedata/karlsson_synthetic_taupet"
if [ ! -d "$MODEL" ]; then
  git lfs install
  git clone "$MODEL_URL" "$MODEL"
fi
git -C "$MODEL" lfs pull
git -C "$MODEL" rev-parse HEAD > "$MAN/model_commit.txt"
W="$MODEL/pretrained_models/unet_taupet_v1/weights_v1.hdf5"
# A Git LFS pointer is ~130 bytes; the real weights are far larger.
[ "$(stat -c %s "$W")" -gt 1000000 ] || { echo "weights_v1.hdf5 is an LFS pointer, not the weights" >&2; exit 1; }
sha256sum "$W" > "$MAN/model_weights_sha256.txt"

echo "Done. Provenance in $MAN"
