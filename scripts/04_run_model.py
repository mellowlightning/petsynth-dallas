#!/usr/bin/env python3
"""
Run the Karlsson et al. synthetic tau PET U-Net on preprocessed T1s.

A wrapper around the authors' code (their model, weights, scalers and MRI
loader are used unchanged). Differences from generate_multiple_taupet.py:
paths come from arguments, and each output keeps the input image's MNI header
instead of the identity affine the original script writes.

Input CSV columns: label, mri_path, age, plasma_ptau217 (blank if unknown)

Usage
-----
python scripts/04_run_model.py --model-repo ~/karlsson_synthetic_taupet \
    --input-csv ~/dlbs/model_inputs.csv --out-dir ~/dlbs/derivatives/synthetic-taupet
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
import pandas as pd

FILLNA_AGE = 70.08492087077349      # training-set means, from generate_multiple_taupet.py
FILLNA_PLASMA = 0.34589147447495605


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-repo", required=True, help="Clone of karlsson_synthetic_taupet (with LFS weights)")
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    repo = Path(a.model_repo).expanduser().resolve()
    mdir = repo / "pretrained_models" / "unet_taupet_v1"
    weights = mdir / "weights_v1.hdf5"
    if weights.stat().st_size < 1_000_000:
        raise SystemExit("weights_v1.hdf5 is a Git LFS pointer. Run `git lfs pull` in the model repo.")

    sys.path.insert(0, str(repo))
    import tensorflow as tf
    from pretrained_models.unet_taupet_v1.unet3d_v1 import build_tau_pet_unet
    import src.utils.image_helpers as ih

    scaler_age = joblib.load(mdir / "scaler_age.joblib")
    scaler_plasma = joblib.load(mdir / "scaler_plasma.joblib")
    model = build_tau_pet_unet(verbose=False)
    model.load_weights(str(weights))

    try:
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    wsha = sha256(weights)

    df = pd.read_csv(Path(a.input_csv).expanduser())
    out = Path(a.out_dir).expanduser()
    for _, r in df.iterrows():
        mri = Path(str(r["mri_path"])).expanduser()
        age = r.get("age")
        ptau = r.get("plasma_ptau217")
        age_used = FILLNA_AGE if pd.isna(age) else float(age)
        ptau_used = FILLNA_PLASMA if pd.isna(ptau) else float(ptau)
        age_z = scaler_age.transform(pd.DataFrame({"age_imputed": [age_used]}))[0, 0]
        ptau_z = scaler_plasma.transform(pd.DataFrame({"plasma_ptau217_imputed": [ptau_used]}))[0, 0]

        x = ih.load_and_preprocess_nifti(str(mri))            # authors' z-scoring
        if x.shape[:3] != (72, 90, 76):
            raise SystemExit(f"{mri} has shape {x.shape[:3]}, expected (72, 90, 76)")
        pred = model([x[None], np.array([[ptau_z]], np.float32), np.array([[age_z]], np.float32)],
                     training=False)[0, ..., 0].numpy()

        ref = nib.load(str(mri))                               # keep the MNI header
        img = nib.Nifti1Image(pred.astype(np.float32), ref.affine, ref.header)
        img.header.set_data_dtype(np.float32)
        label = r["label"]
        sub = label.split("_")[0]
        ses = next((p for p in label.split("_") if p.startswith("ses-")), "")
        odir = out / sub / ses / "pet"
        odir.mkdir(parents=True, exist_ok=True)
        stem = f"{label}_space-MNI152NLin6Asym_res-2_desc-syntheticTauPET_pet"
        nib.save(img, str(odir / f"{stem}.nii.gz"))
        (odir / f"{stem}.json").write_text(json.dumps({
            "Units": "SUVR (inferior cerebellar cortex reference, per model training)",
            "Synthetic": True,
            "SourceMRI": str(mri),
            "AgeUsed": age_used, "AgeImputed": bool(pd.isna(age)),
            "PlasmaPtau217Used": ptau_used, "PlasmaPtau217Imputed": bool(pd.isna(ptau)),
            "ModelRepoCommit": commit, "WeightsSHA256": wsha,
            "TensorFlowVersion": tf.__version__,
            "Created": datetime.now().isoformat(timespec="seconds"),
        }, indent=2))
        print(f"{label}: wrote {odir / stem}.nii.gz  (range {pred.min():.2f} to {pred.max():.2f})")


if __name__ == "__main__":
    main()
