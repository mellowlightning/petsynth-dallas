#!/usr/bin/env python3
"""
Process a measured (real) tau PET scan into the same space as the synthetic
scan, then compare the two.

Steps, following the Karlsson et al. README ("summed, rigid co-registration
to MRI, smoothing to FWHM = 7 mm, registered to 2x2x2mm MNI"):
  1. Average the frames into one 3D image (duration-weighted)
  2. Rigid-register the PET to the same session's FreeSurfer T1 (nu.mgz)
  3. Smooth with a 7 mm FWHM Gaussian
  4. Warp to 2 mm MNI with the T1 -> MNI transforms saved by 03_preprocess_t1.py
  5. Divide by the mean of the inferior cerebellar cortex to get SUVR
  6. Crop to the model's 72 x 90 x 76 grid so it lines up voxel for voxel
     with the synthetic scan
  7. Optional: compare with the synthetic scan (correlation, mean difference,
     side-by-side image)

Step 5 works whether the input is raw Bq/mL or SUV: either way, dividing by
the reference region gives SUVR.

PROVISIONAL: the inferior cerebellar cortex is approximated as FreeSurfer
cerebellar cortex (aseg labels 8 and 47) below its median height in MNI space.

Usage
-----
python scripts/06_process_measured_tau.py \
    --pet ~/dlbs/sub-2748/ses-wave2/pet/sub-2748_ses-wave2_trc-18FAV1451_run-1_pet.nii.gz \
    --fs-subject-dir ~/dlbs/freesurfer/sub-2748_ses-wave2 \
    --t1-preproc-dir ~/dlbs/derivatives/t1-preproc/sub-2748/ses-wave2 \
    --out-dir ~/dlbs/derivatives/taupet-suvr/sub-2748/ses-wave2 \
    --synthetic ~/dlbs/derivatives/synthetic-taupet/sub-2748/ses-wave2/pet/sub-2748_ses-wave2_space-MNI152NLin6Asym_res-2_desc-syntheticTauPET_pet.nii.gz
"""
import argparse
import glob
import json
from datetime import datetime
from pathlib import Path

import ants
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

SPACE = "space-MNI152NLin6Asym_res-2"
CEREBELLUM_CORTEX = (8, 47)  # FreeSurfer aseg: Left/Right-Cerebellum-Cortex


def mgz_to_nii(src, dst, dtype=np.float32):
    img = nib.load(str(src))
    nib.save(nib.Nifti1Image(np.asarray(img.dataobj).astype(dtype), img.affine), str(dst))
    return dst


def average_frames(pet_path, out_path):
    """Duration-weighted mean over frames. Returns info about the input."""
    img = nib.load(str(pet_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    side = Path(str(pet_path).replace(".nii.gz", ".json"))
    meta = json.loads(side.read_text()) if side.exists() else {}
    if data.ndim == 4 and data.shape[3] > 1:
        dur = np.asarray(meta.get("FrameDuration", [1] * data.shape[3]), dtype=float)
        if len(dur) != data.shape[3]:
            dur = np.ones(data.shape[3])
        data = np.tensordot(data, dur / dur.sum(), axes=([3], [0]))
    elif data.ndim == 4:
        data = data[..., 0]
    nib.save(nib.Nifti1Image(data.astype(np.float32), img.affine), str(out_path))
    return {"input_shape": list(img.shape), "units": meta.get("Units"),
            "frames": int(img.shape[3]) if len(img.shape) == 4 else 1,
            "frame_duration_s": meta.get("FrameDuration")}


def find_xfms(xfm_dir):
    """T1 -> MNI transforms in ANTs apply order: [warp, affine]."""
    warp = [p for p in glob.glob(str(Path(xfm_dir) / "*Warp.nii.gz")) if "Inverse" not in p]
    aff = glob.glob(str(Path(xfm_dir) / "*GenericAffine.mat"))
    if not aff:
        raise SystemExit(f"No affine transform found in {xfm_dir}")
    return (warp[:1] if warp else []) + aff[:1]


def views(vol, z_shift=0):
    c = np.array(vol.shape) // 2
    return [vol[c[0]], vol[:, c[1]], vol[:, :, max(c[2] + z_shift, 0)]]


def overlay_png(t1, pet, path, title, ref=None, vmin=0.8, vmax=1.8):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor="black")
    refs = views(ref, -12) if ref is not None else [None] * 3
    for ax, s, p, r in zip(axes, views(t1, -12), views(pet, -12), refs):
        ax.imshow(s.T, cmap="gray", origin="lower")
        ax.imshow(np.ma.masked_where(s.T == 0, p.T), cmap="hot", origin="lower",
                  alpha=0.6, vmin=vmin, vmax=vmax)
        if r is not None and r.any():
            ax.contour(r.T, levels=[0.5], colors="cyan", linewidths=0.8)
        ax.axis("off")
    fig.suptitle(title, color="white", fontsize=10)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def compare_png(t1, real, synth, path, title, vmin=0.8, vmax=1.8):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), facecolor="black")
    for row, (vol, name) in enumerate([(real, "measured"), (synth, "synthetic")]):
        for ax, s, p in zip(axes[row], views(t1, -12), views(vol, -12)):
            ax.imshow(s.T, cmap="gray", origin="lower")
            ax.imshow(np.ma.masked_where(s.T == 0, p.T), cmap="hot", origin="lower",
                      alpha=0.6, vmin=vmin, vmax=vmax)
            ax.axis("off")
        axes[row, 0].set_title(name, color="white", fontsize=10, loc="left")
    fig.suptitle(title, color="white", fontsize=11)
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pet", required=True, help="Measured tau PET NIfTI (JSON sidecar next to it)")
    ap.add_argument("--fs-subject-dir", required=True)
    ap.add_argument("--t1-preproc-dir", required=True, help="Output folder of 03_preprocess_t1.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--synthetic", help="Synthetic tau PET to compare against (optional)")
    ap.add_argument("--label", help="Output prefix (default: from the t1-preproc JSON)")
    ap.add_argument("--fwhm", type=float, default=7.0)
    a = ap.parse_args()

    fs = Path(a.fs_subject_dir).expanduser()
    pre = Path(a.t1_preproc_dir).expanduser()
    out = Path(a.out_dir).expanduser()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)

    pre_json = next(pre.glob("*_desc-preproc_T1w.json"), None)
    if pre_json is None:
        raise SystemExit(f"No *_desc-preproc_T1w.json in {pre}; run 03_preprocess_t1.py first")
    pmeta = json.loads(pre_json.read_text())
    label = a.label or pmeta["label"]
    s = pmeta["crop_start_voxel"]
    grid = pmeta["model_grid"]
    crop = tuple(slice(s[i], s[i] + grid[i]) for i in range(3))

    # 1. One 3D image
    pet3d = work / f"{label}_desc-mean_pet.nii.gz"
    info = average_frames(Path(a.pet).expanduser(), pet3d)
    print(f"PET input {info['input_shape']} ({info['frames']} frame(s)), units: {info['units']}")

    # 2. Rigid PET -> T1 (nu.mgz keeps the scalp, which helps PET-MRI alignment)
    nu = mgz_to_nii(fs / "mri" / "nu.mgz", work / "nu.nii.gz")
    fixed_t1 = ants.image_read(str(nu))
    pet = ants.image_read(str(pet3d))
    rig = ants.registration(fixed=fixed_t1, moving=pet, type_of_transform="Rigid")
    pet_t1 = ants.apply_transforms(fixed=fixed_t1, moving=pet,
                                   transformlist=rig["fwdtransforms"], interpolator="linear")

    # 3. Smooth in T1 space
    pet_t1s = ants.smooth_image(pet_t1, a.fwhm, sigma_in_physical_coordinates=True, FWHM=True)

    # 4. T1 -> MNI with the saved transforms
    tmpl = ants.image_read(pmeta["template_t1"])
    xfms = find_xfms(pre / "xfm")
    pet_mni = ants.apply_transforms(fixed=tmpl, moving=pet_t1s, transformlist=xfms, interpolator="linear")
    aseg = ants.image_read(str(mgz_to_nii(fs / "mri" / "aparc+aseg.mgz", work / "aparc+aseg.nii.gz", np.int32)))
    aseg_mni = ants.apply_transforms(fixed=tmpl, moving=aseg, transformlist=xfms, interpolator="genericLabel")
    pet_mni_path = work / f"{label}_{SPACE}_desc-smooth_pet.nii.gz"
    aseg_mni_path = out / f"{label}_{SPACE}_desc-aparcaseg_dseg.nii.gz"
    ants.image_write(pet_mni, str(pet_mni_path))
    ants.image_write(aseg_mni, str(aseg_mni_path))

    # 5. SUVR: inferior cerebellar cortex
    pimg = nib.load(str(pet_mni_path))
    pdata = pimg.get_fdata()
    lab = np.asarray(nib.load(str(aseg_mni_path)).dataobj).astype(int)
    cb = np.isin(lab, CEREBELLUM_CORTEX)
    if cb.sum() < 50:
        raise SystemExit("Cerebellar cortex mask is nearly empty; check the FreeSurfer run")
    zworld = nib.affines.apply_affine(pimg.affine, np.argwhere(cb))[:, 2]
    ref = np.zeros_like(cb)
    ref[tuple(np.argwhere(cb)[zworld < np.median(zworld)].T)] = True
    ref_mean = float(pdata[ref].mean())
    suvr = (pdata / ref_mean).astype(np.float32)
    full = nib.Nifti1Image(suvr, pimg.affine)
    nib.save(full, str(out / f"{label}_{SPACE}_desc-SUVR_pet.nii.gz"))
    nib.save(nib.Nifti1Image(ref.astype(np.uint8), pimg.affine),
             str(out / f"{label}_{SPACE}_desc-infcereb_mask.nii.gz"))

    # 6. Model grid
    real_grid = full.slicer[crop]
    real_path = out / f"{label}_{SPACE}_desc-SUVRmodelgrid_pet.nii.gz"
    nib.save(real_grid, str(real_path))
    t1g = nib.load(str(pre / "model_input" / "jademarec.nii.gz")).get_fdata()
    rdata = real_grid.get_fdata()
    brain = t1g > 0
    overlay_png(t1g, rdata, out / f"{label}_desc-measuredQC.png",
                f"{label}: measured tau PET SUVR (0.8 to 1.8); cyan = reference region",
                ref=ref[crop])

    result = {
        "label": label, "input": str(Path(a.pet).expanduser()), **info,
        "steps": ["duration-weighted frame mean", "rigid to FreeSurfer nu.mgz (ANTs)",
                  f"Gaussian smoothing FWHM {a.fwhm} mm", "T1->MNI transforms from 03_preprocess_t1.py",
                  "SUVR: inferior cerebellar cortex", "crop to model grid"],
        "reference_region": "FreeSurfer cerebellar cortex (aseg 8, 47) below its median z in MNI (provisional)",
        "reference_voxels": int(ref.sum()), "reference_mean_input_units": ref_mean,
        "suvr_in_brain_median": float(np.median(rdata[brain])),
        "suvr_in_brain_p95": float(np.percentile(rdata[brain], 95)),
        "crop_start_voxel": s, "template_t1": pmeta["template_t1"],
        "antspy_version": ants.__version__,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"Measured SUVR in brain: median {result['suvr_in_brain_median']:.2f}, "
          f"95th percentile {result['suvr_in_brain_p95']:.2f}")

    # 7. Compare with synthetic
    if a.synthetic:
        sdata = nib.load(str(Path(a.synthetic).expanduser())).get_fdata()
        if sdata.shape != rdata.shape:
            raise SystemExit(f"Synthetic {sdata.shape} and measured {rdata.shape} grids differ")
        r = float(np.corrcoef(rdata[brain], sdata[brain])[0, 1])
        diff = sdata[brain] - rdata[brain]
        result["comparison"] = {
            "synthetic": str(Path(a.synthetic).expanduser()),
            "voxels_compared": int(brain.sum()),
            "pearson_r_in_brain": r,
            "mean_synthetic_minus_measured": float(diff.mean()),
            "mean_absolute_difference": float(np.abs(diff).mean()),
            "synthetic_in_brain_median": float(np.median(sdata[brain])),
        }
        compare_png(t1g, rdata, sdata, out / f"{label}_desc-measuredVsSynthetic.png",
                    f"{label}: measured vs synthetic tau SUVR (r = {r:.2f} across {brain.sum()} brain voxels)")
        print(f"Measured vs synthetic: r = {r:.2f}, mean difference {diff.mean():+.3f}, "
              f"mean absolute difference {np.abs(diff).mean():.3f}")

    (out / f"{label}_{SPACE}_desc-SUVR_pet.json").write_text(json.dumps(result, indent=2))
    print(f"Done. Outputs and QC images in {out}")


if __name__ == "__main__":
    main()
