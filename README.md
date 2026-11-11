# DLBS Synthetic Tau PET

Generate synthetic tau PET images for the Dallas Lifespan Brain Study (OpenNeuro ds004856 v1.3.0) with the pretrained Karlsson et al. 3D U-Net (`unet_taupet_v1`), then QC and validate them against measured flortaucipir PET. The outputs feed prediction-powered inference (PPI) work on synthetic images in association studies.

## Layout

The data live on the lab server as a BIDS dataset. This repo is its `code/` directory.

```
dlbs-taupet/                          # BIDS root on the server
  participants.tsv, sub-*/            # ds004856 v1.3.0, unmodified
  derivatives/
    manifest/                         # manifest_sessions.csv + data dictionary
    t1-preproc/                       # skull-stripped T1w, 2 mm MNI (model grid)
    synthetic-taupet/                 # *_desc-syntheticTauPET_pet.nii.gz + JSON
    taupet-suvr/                      # measured tau PET processed to match
    qc/                               # HTML reports and QC metric CSVs
  code/                               # <- this repository
```

## Pipeline

| Step | Script | Status |
|---|---|---|
| 1. Download and pin source data and model | `scripts/01_download.sh` | written, untested on server |
| 2. Session manifest + data dictionary | `scripts/02_build_manifest.py` | **done** |
| 2b. Inventory report | `reports/make_inventory_report.py` | **done** |
| 3. T1w preprocessing + QC images | `scripts/03_preprocess_t1.py` | written; provisional template/crop until authors confirm |
| 4. Inference wrapper (keeps MNI header) | `scripts/04_run_model.py` | written, untested with real weights |
| 5. Synthetic output QC | `scripts/05_qc_synthetic.py` | to do |
| 6. Measured tau PET to SUVR | `scripts/06_process_measured_tau.py` | to do |
| 7. Final longitudinal CSV + dictionary | `scripts/07_assemble.py` | to do |

## Quick start

```bash
conda env create -f environment.yml && conda activate dlbs-taupet
bash scripts/01_download.sh /path/to/dlbs-taupet          # metadata only; add --get for images
python scripts/02_build_manifest.py --bids /path/to/dlbs-taupet \
       --out /path/to/dlbs-taupet/derivatives/manifest
python reports/make_inventory_report.py \
       --manifest /path/to/dlbs-taupet/derivatives/manifest/manifest_sessions.csv \
       --out /path/to/dlbs-taupet/derivatives/qc/inventory_report.html
```

Steps 1 to 2b need no image downloads: a DataLad clone has every path, sidecar and `participants.tsv`.

## Inventory (from step 2)

- 464 participants, 957 subject-wave T1w sessions eligible for synthesis (464 / 300 / 193 across waves 1 to 3)
- 184 measured tau PET scans (waves 2 and 3), 181 with a same-wave T1w, from 154 participants
- Measured tau PET is raw Bq/mL in native space, not SUVR; wave 2 is 4 × 5 min frames (Siemens), wave 3 is 1 × 20 min (GE)
- Within a wave, tau PET follows MRI by a median of 2 years (range 0 to 4)
- No plasma p-tau217 in the public release, so every scan uses the MRI + age model path

## Model notes

- Inputs: T1w MRI, age, optional plasma p-tau217 (sex is not an input)
- Expects a 72 × 90 × 76 grid at 2 mm, a crop of 2 mm MNI space; the crop is not documented
- Training preprocessing: skull stripping + FreeSurfer 6.0, registration to 2 mm MNI
- `generate_multiple_taupet.py` saves outputs with an identity affine; the wrapper must restore the header
- Output is SUVR (inferior cerebellar cortex reference)
- Python 3.9, TensorFlow 2.8.0; weights via Git LFS

## Provenance

Every release records the OpenNeuro snapshot, model commit, weights SHA256, software versions, config checksum and command line (`derivatives/*/manifests/`).

## References

- Karlsson et al. medRxiv preprint: https://www.medrxiv.org/content/10.64898/2026.05.06.26352540v1
- Model repository: https://github.com/DeMONLab-BioFINDER/karlsson_synthetic_taupet
- DLBS on OpenNeuro: https://openneuro.org/datasets/ds004856/versions/1.3.0
