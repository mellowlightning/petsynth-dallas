# PETSynth Dallas

Synthetic tau PET for the Dallas Lifespan Brain Study (DLBS, OpenNeuro ds004856 v1.3.0) using the pretrained Karlsson et al. 3D U-Net (`unet_taupet_v1`), validated against each participant's measured flortaucipir (AV-1451) PET. Outputs feed prediction-powered inference (PPI) work on synthetic imaging data.

## What the pipeline does

`scripts/run_batch.py` takes a list of sessions from the manifest and, for each one, runs every step below. Each step is skipped if its output already exists, so a batch can be stopped and restarted without losing work.

| Step | Script | What it does |
|---|---|---|
| 1 | `run_batch.py` | Downloads the session's T1w MRI and tau PET (plus JSON sidecars) from the public OpenNeuro S3 bucket |
| 2 | FreeSurfer `recon-all -all` | **FreeSurfer 6.0.0**, the version used in the paper: skull strip, segmentation, `aparc+aseg` |
| 3 | `03_preprocess_t1.py` | Registers `brainmask.mgz` to 2 mm MNI (ANTs SyN), crops to the model's 72 × 90 × 76 grid, writes QC images |
| 4 | `04_run_model.py` | Runs the Karlsson model (their code and weights, unchanged) and saves each output with the input's MNI header (their script writes an identity affine) |
| 5 | `06_process_measured_tau.py` | Measured tau PET: duration-weighted frame average, rigid registration to the T1, 7 mm FWHM smoothing, warp to MNI with the step 3 transforms, SUVR (inferior cerebellar cortex), crop to the model grid; then voxelwise comparison with the synthetic scan |

`scripts/02_build_manifest.py` builds `manifest_sessions.csv` (one row per participant and wave) from the dataset's file list and `participants.tsv`; no images needed.

## Setup (once per machine)

Requirements: Linux, FreeSurfer 6.0.0 with a license, conda (Miniforge), git-lfs.

```bash
# FreeSurfer 6.0.0 (must match the paper)
wget https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/6.0.0/freesurfer-Linux-centos6_x86_64-stable-pub-v6.0.0.tar.gz
sudo tar -C /usr/local -xzf freesurfer-Linux-centos6_x86_64-stable-pub-v6.0.0.tar.gz
sudo cp license.txt /usr/local/freesurfer/license.txt
export FREESURFER_HOME=/usr/local/freesurfer && source $FREESURFER_HOME/SetUpFreeSurfer.sh

# Python environments: preprocessing (ANTsPy) and the model (Python 3.9, TensorFlow 2.8.0)
conda env create -f environment-preproc.yml     # -> dlbs-prep
conda env create -f environment-model.yml       # -> taupet

# Model code and weights (424 MB, Git LFS)
git lfs install
git clone https://github.com/DeMONLab-BioFINDER/karlsson_synthetic_taupet.git ~/karlsson_synthetic_taupet

# Dataset file list (metadata only, no images) and the session manifest
git clone --depth 1 --branch 1.3.0 https://github.com/OpenNeuroDatasets/ds004856.git ~/ds004856
conda run -n dlbs-prep python scripts/02_build_manifest.py --bids ~/ds004856 --out ~/dlbs
```

## Running

```bash
# One subject
python scripts/run_batch.py --manifest ~/dlbs/manifest_sessions.csv --subjects sub-2748 --wave 2 --jobs 1

# The 60 wave 2 validation pairs (MRI and measured tau PET mostly within a year)
nohup python scripts/run_batch.py --manifest ~/dlbs/manifest_sessions.csv \
    --wave 2 --pairs-only --jobs 8 --openmp 2 > ~/dlbs/batch.log 2>&1 &

# Every eligible session (957), all waves
nohup python scripts/run_batch.py --manifest ~/dlbs/manifest_sessions.csv \
    --jobs 16 --openmp 2 > ~/dlbs/batch.log 2>&1 &
```

Options: `--root` working folder (default `~/dlbs`), `--jobs` sessions in parallel, `--openmp` threads per FreeSurfer run, `--model-repo` (default `~/karlsson_synthetic_taupet`), `--limit N`, `--subjects sub-XXXX ...`, `--dry-run` to list steps without running.

Run from the conda `base` environment with FreeSurfer sourced; each step calls the right environment itself. Measured-PET processing runs only for sessions that have a tau PET.

**Timing:** almost all time is FreeSurfer, about 6 CPU-hours per session. On a 16-core laptop, 10 sessions at 2 in parallel took about 30 hours. Parallelism scales roughly with cores and memory (about 2 to 3 GB RAM per FreeSurfer run).

## Outputs (under `--root`)

```
sub-XXXX/ses-waveN/{anat,pet}/          downloaded BIDS files
freesurfer/sub-XXXX_ses-waveN/          FreeSurfer subject (stats/ has volumes and thickness)
derivatives/
  t1-preproc/sub-XXXX/ses-waveN/        MNI brain (full and model grid), xfm/, QC images, settings JSON
  synthetic-taupet/sub-XXXX/ses-waveN/pet/*_desc-syntheticTauPET_pet.nii.gz (+ JSON provenance)
  taupet-suvr/sub-XXXX/ses-waveN/       measured SUVR (full and model grid), reference mask,
                                        aparc+aseg in MNI, QC and measured-vs-synthetic images
  batch_summary.csv                     one row per session: medians, Pearson r, mean differences
logs/sub-XXXX_ses-waveN.log             every command and its output
```

All images are 2 mm MNI152NLin6Asym. Synthetic and measured model-grid images line up voxel for voxel.

## Results so far

- Pilot sub-2748 (wave 2, age 73): voxelwise Pearson r = 0.73 between synthetic and measured SUVR within the brain
- First 10 wave 2 pairs: see `derivatives/batch_summary.csv`

## Provisional choices (to confirm with the model authors)

- **MNI template and crop.** The paper says only "2x2x2mm MNI". This uses MNI152NLin6Asym with ANTs SyN and a 72 × 90 × 76 window centred on the template brain mask (start voxel 10, 10, 0; 64 template brain voxels fall outside). Changing either is a flag on `03_preprocess_t1.py` (`--template-t1`, `--crop-start`).
- **Reference region.** Inferior cerebellar cortex approximated as FreeSurfer cerebellar cortex (aseg 8, 47) below its median height in MNI space.
- **Measured PET units.** BIDS sidecars list Bq/mL with 4 × 5 min frames (wave 2); SUVR is the same whether the input is Bq/mL or SUV.

## Data notes

- 464 participants, 957 sessions eligible for synthesis (waves 1 to 3), 181 with a same-wave measured tau PET (60 in wave 2, 121 in wave 3)
- Wave 3 tau PET was a separate 2019 to 2022 study and is typically 2 to 4 years after the MRI; validation currently uses wave 2 only
- No plasma p-tau217 in the public release, so the model runs on MRI + age (missing p-tau217 is set to the training mean, as in the authors' code)

## References

- Karlsson et al., medRxiv: https://www.medrxiv.org/content/10.64898/2026.05.06.26352540v1
- Model code: https://github.com/DeMONLab-BioFINDER/karlsson_synthetic_taupet
- DLBS: https://openneuro.org/datasets/ds004856/versions/1.3.0 and Park et al., Sci Data 2025
