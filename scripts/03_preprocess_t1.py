#!/usr/bin/env python3
"""
T1w preprocessing for the Karlsson synthetic tau PET model.

Takes a finished FreeSurfer 6.0 subject, registers its skull-stripped brain
(brainmask.mgz) to 2 mm MNI space, crops it to the 72 x 90 x 76 grid the model
expects and writes a QC image.

PROVISIONAL: the paper does not document its MNI template, registration type
or crop. Defaults here are MNI152NLin6Asym (the FSL "MNI152 2mm" template),
SyN nonlinear registration and a window centred on the template brain mask.
Every choice is recorded in the output JSON so it can be changed once the
authors confirm.

Usage
-----
python scripts/03_preprocess_t1.py \
    --fs-subject-dir ~/dlbs/freesurfer/sub-2748_ses-wave2 \
    --out-dir ~/dlbs/derivatives/t1-preproc/sub-2748/ses-wave2
"""
import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import ants
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

GRID = (72, 90, 76)
TEMPLATE = "MNI152NLin6Asym"


def get_template(template_t1, template_mask):
    """Template T1 and brain mask, from paths or TemplateFlow."""
    if template_t1 and template_mask:
        return template_t1, template_mask
    from templateflow import api as tf
    t1 = tf.get(TEMPLATE, resolution=2, desc=None, suffix="T1w", extension=".nii.gz")
    mask = tf.get(TEMPLATE, resolution=2, desc="brain", suffix="mask", extension=".nii.gz")
    return str(t1), str(mask)


def crop_window(mask_data, grid, start=None):
    """Start index of a grid-sized window, centred on the mask's bounding box."""
    if start is not None:
        return tuple(start)
    idx = np.argwhere(mask_data > 0)
    lo, hi = idx.min(0), idx.max(0)
    centre = (lo + hi) / 2.0
    s = []
    for c, g, n in zip(centre, grid, mask_data.shape):
        s0 = int(round(c - g / 2.0))
        s.append(min(max(s0, 0), n - g))
    return tuple(s)


def qc_png(brain, mask, path, title):
    """Three orthogonal slices of the brain with the template brain outline in red."""
    b, m = brain.get_fdata(), mask.get_fdata()
    cx, cy, cz = (np.array(b.shape) // 2)
    views = [(b[cx, :, :].T, m[cx, :, :].T, "sagittal"),
             (b[:, cy, :].T, m[:, cy, :].T, "coronal"),
             (b[:, :, cz].T, m[:, :, cz].T, "axial")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), facecolor="black")
    for ax, (img, msk, name) in zip(axes, views):
        ax.imshow(img, cmap="gray", origin="lower")
        ax.contour(msk, levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(name, color="white", fontsize=9)
        ax.axis("off")
    fig.suptitle(title, color="white", fontsize=10)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fs-subject-dir", required=True, help="FreeSurfer subject folder (has mri/brainmask.mgz)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", help="Output prefix, e.g. sub-2748_ses-wave2 (default: FS folder name)")
    ap.add_argument("--transform", default="SyN", choices=["SyN", "Affine", "Rigid"],
                    help="ANTs registration type (paper does not say; default SyN)")
    ap.add_argument("--crop-start", type=int, nargs=3, help="Override crop start voxel (x y z)")
    ap.add_argument("--template-t1", help="Template T1 path (default: TemplateFlow MNI152NLin6Asym 2mm)")
    ap.add_argument("--template-mask", help="Template brain mask path")
    a = ap.parse_args()

    fs = Path(a.fs_subject_dir).expanduser()
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    label = a.label or fs.name
    space = f"space-{TEMPLATE}_res-2"

    # 1. FreeSurfer skull-stripped brain -> NIfTI (keeps scanner-space header)
    mgz = fs / "mri" / "brainmask.mgz"
    if not mgz.exists():
        raise SystemExit(f"Missing {mgz}. Did recon-all finish?")
    native = out / f"{label}_desc-brain_T1w.nii.gz"
    img = nib.load(str(mgz))
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine), str(native))

    # 2. Register to the 2 mm template
    t1_path, mask_path = get_template(a.template_t1, a.template_mask)
    tmpl = ants.image_read(t1_path)
    tmask = ants.image_read(mask_path)
    fixed = tmpl * tmask
    moving = ants.image_read(str(native))
    reg = ants.registration(fixed=fixed, moving=moving, type_of_transform=a.transform)
    warped = ants.apply_transforms(fixed=fixed, moving=moving,
                                   transformlist=reg["fwdtransforms"], interpolator="linear")
    warped = warped * (warped > 0)  # interpolation can leave tiny negatives
    full = out / f"{label}_{space}_desc-brain_T1w.nii.gz"
    ants.image_write(warped, str(full))

    xfm_dir = out / "xfm"
    xfm_dir.mkdir(exist_ok=True)
    kept = []
    for t in reg["fwdtransforms"]:
        dst = xfm_dir / f"{label}_from-T1w_to-{TEMPLATE}_{Path(t).name}"
        shutil.copy(t, dst)
        kept.append(dst.name)

    # 3. Crop to the model grid, keeping a correct affine
    full_img = nib.load(str(full))
    mask_img = nib.load(mask_path)
    mdata = np.asarray(mask_img.dataobj)
    assert full_img.shape == mdata.shape, "template and output grids differ"
    s = crop_window(mdata, GRID, a.crop_start)
    sl = tuple(slice(s[i], s[i] + GRID[i]) for i in range(3))
    cropped = full_img.slicer[sl]
    cmask = mask_img.slicer[sl]
    lost = int((mdata > 0).sum() - (np.asarray(cmask.dataobj) > 0).sum())

    model_dir = out / "model_input"
    model_dir.mkdir(exist_ok=True)
    jade = model_dir / "jademarec.nii.gz"          # filename the model code expects
    nib.save(cropped, str(jade))
    nib.save(cropped, str(out / f"{label}_{space}_desc-modelgrid_T1w.nii.gz"))
    assert nib.load(str(jade)).shape == GRID

    # 4. QC
    qc_png(full_img, mask_img, out / f"{label}_desc-regQC.png",
           f"{label}: registered brain (grey) vs template brain outline (red)")
    qc_png(cropped, cmask, out / f"{label}_desc-cropQC.png",
           f"{label}: model input 72x90x76 ({lost} template brain voxels outside crop)")

    meta = {
        "label": label,
        "source": str(mgz),
        "template": TEMPLATE, "template_t1": t1_path, "template_mask": mask_path,
        "registration": a.transform, "transforms": kept,
        "model_grid": GRID, "crop_start_voxel": list(s),
        "template_brain_voxels_outside_crop": lost,
        "provisional": "template, registration type and crop are not documented by the model authors",
        "antspy_version": ants.__version__, "nibabel_version": nib.__version__,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out / f"{label}_desc-preproc_T1w.json").write_text(json.dumps(meta, indent=2))
    print(f"Model input: {jade}")
    print(f"Crop start {s}; template brain voxels outside crop: {lost}")
    print(f"Check the QC images in {out}")


if __name__ == "__main__":
    main()
