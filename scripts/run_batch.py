#!/usr/bin/env python3
"""
Run the full pipeline for many sessions: download -> FreeSurfer -> MNI
registration -> synthetic tau PET -> measured tau PET SUVR + comparison.

Every step is skipped if its output already exists, so the batch can be
stopped and restarted (closing the window, restarting the PC) without
losing finished work. Run it from the (base) conda environment; each step
calls the right environment itself.

Usage
-----
# preview what would run for the first 10 wave 2 validation pairs
python ~/dlbs-synthetic-taupet/scripts/run_batch.py \
    --manifest ~/dlbs/manifest_sessions.csv --wave 2 --pairs-only --limit 10 --dry-run

# run them, 2 at a time
nohup python ~/dlbs-synthetic-taupet/scripts/run_batch.py \
    --manifest ~/dlbs/manifest_sessions.csv --wave 2 --pairs-only --limit 10 --jobs 2 \
    > ~/dlbs/batch.log 2>&1 &

Results: ~/dlbs/derivatives/batch_summary.csv (one row per session, with the
measured vs synthetic correlation) and a log per session in ~/dlbs/logs/.
"""
import argparse
import csv
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org/ds004856"
SPACE = "space-MNI152NLin6Asym_res-2"


def sh(cmd, log, dry):
    """Run one command, appending its output to the session log."""
    line = " ".join(str(c) for c in cmd)
    with open(log, "a") as f:
        f.write(f"\n[{datetime.now():%H:%M:%S}] $ {line}\n")
        if dry:
            return
        f.flush()
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"step failed (exit {r.returncode}): {cmd[0]} ... see {log}")


def fetch(rel, root, dry):
    """Download a BIDS file (and its JSON sidecar) unless already present."""
    for p in (rel, rel.replace(".nii.gz", ".json")):
        dst = root / p
        if dst.exists() or dry:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{S3}/{p}", dst)
    return root / rel


def run_session(row, a, root, scripts):
    label = f"{row['participant_id']}_{row['session_id']}"
    sub, ses = row["participant_id"], row["session_id"]
    log = root / "logs" / f"{label}.log"
    log.parent.mkdir(exist_ok=True)
    fsdir = root / "freesurfer" / label
    pre = root / "derivatives" / "t1-preproc" / sub / ses
    syn = root / "derivatives" / "synthetic-taupet" / sub / ses / "pet" / \
        f"{label}_{SPACE}_desc-syntheticTauPET_pet.nii.gz"
    real = root / "derivatives" / "taupet-suvr" / sub / ses
    t0 = time.time()

    # 1. Download
    t1 = fetch(row["t1w_path"], root, a.dry_run)
    pet = fetch(row["taupet_path"], root, a.dry_run) if row.get("taupet_path") else None

    # 2. FreeSurfer (full run: the reference region needs aparc+aseg)
    if not (fsdir / "scripts" / "recon-all.done").exists():
        if fsdir.exists() and not a.dry_run:          # half-finished run: start clean
            subprocess.run(["rm", "-rf", str(fsdir)])
        sh(["recon-all", "-sd", root / "freesurfer", "-s", label, "-i", t1,
            "-all", "-openmp", a.openmp], log, a.dry_run)

    # 3. Register to MNI and crop
    if not (pre / "model_input" / "jademarec.nii.gz").exists():
        sh(["conda", "run", "-n", a.prep_env, "python", scripts / "03_preprocess_t1.py",
            "--fs-subject-dir", fsdir, "--out-dir", pre, "--label", label], log, a.dry_run)

    # 4. Synthetic tau PET
    if not syn.exists():
        csv_in = root / "logs" / f"{label}_model_input.csv"
        if not a.dry_run:
            age = row.get("age_mri") or ""
            csv_in.write_text("label,mri_path,age,plasma_ptau217\n"
                              f"{label},{pre / 'model_input' / 'jademarec.nii.gz'},{age},\n")
        sh(["conda", "run", "-n", a.model_env, "python", scripts / "04_run_model.py",
            "--model-repo", a.model_repo, "--input-csv", csv_in,
            "--out-dir", root / "derivatives" / "synthetic-taupet"], log, a.dry_run)

    # 5. Measured tau PET + comparison
    result = real / f"{label}_{SPACE}_desc-SUVR_pet.json"
    if pet is not None and not result.exists():
        sh(["conda", "run", "-n", a.prep_env, "python", scripts / "06_process_measured_tau.py",
            "--pet", pet, "--fs-subject-dir", fsdir, "--t1-preproc-dir", pre,
            "--out-dir", real, "--synthetic", syn, "--label", label], log, a.dry_run)

    out = {"label": label, "age_mri": row.get("age_mri"), "sex": row.get("sex"),
           "minutes": round((time.time() - t0) / 60, 1), "status": "done"}
    if result.exists():
        m = json.loads(result.read_text())
        c = m.get("comparison", {})
        out.update({
            "measured_suvr_median": round(m.get("suvr_in_brain_median", float("nan")), 3),
            "synthetic_suvr_median": round(c.get("synthetic_in_brain_median", float("nan")), 3),
            "pearson_r": round(c.get("pearson_r_in_brain", float("nan")), 3),
            "mean_diff_synth_minus_measured": round(c.get("mean_synthetic_minus_measured", float("nan")), 3),
            "mean_abs_diff": round(c.get("mean_absolute_difference", float("nan")), 3),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="manifest_sessions.csv from 02_build_manifest.py")
    ap.add_argument("--root", default="~/dlbs", help="Working folder (data, freesurfer, derivatives)")
    ap.add_argument("--wave", type=int, choices=[1, 2, 3])
    ap.add_argument("--pairs-only", action="store_true", help="Only sessions with a measured tau PET")
    ap.add_argument("--subjects", nargs="*", help="Only these participant_ids, e.g. sub-2748")
    ap.add_argument("--limit", type=int, help="Only the first N sessions")
    ap.add_argument("--jobs", type=int, default=2, help="Sessions run at once (FreeSurfer is memory-heavy)")
    ap.add_argument("--openmp", type=int, default=4, help="CPU threads per FreeSurfer run")
    ap.add_argument("--model-repo", default="~/karlsson_synthetic_taupet")
    ap.add_argument("--prep-env", default="dlbs-prep")
    ap.add_argument("--model-env", default="taupet")
    ap.add_argument("--dry-run", action="store_true", help="List the sessions and steps without running")
    a = ap.parse_args()

    root = Path(a.root).expanduser()
    a.model_repo = Path(a.model_repo).expanduser()
    scripts = Path(__file__).resolve().parent
    with open(Path(a.manifest).expanduser()) as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("eligible") == "True"]
    if a.wave:
        rows = [r for r in rows if r["wave"] == str(a.wave)]
    if a.pairs_only:
        rows = [r for r in rows if r.get("has_taupet_pair") == "True"]
    if a.subjects:
        rows = [r for r in rows if r["participant_id"] in set(a.subjects)]
    rows = rows[: a.limit] if a.limit else rows
    print(f"{len(rows)} sessions, {a.jobs} at a time" + (" (dry run)" if a.dry_run else ""), flush=True)

    summary = root / "derivatives" / "batch_summary.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    done = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(run_session, r, a, root, scripts): r for r in rows}
        for fut in as_completed(futs):
            r = futs[fut]
            label = f"{r['participant_id']}_{r['session_id']}"
            try:
                res = fut.result()
                extra = f"r = {res['pearson_r']}" if "pearson_r" in res else ""
                print(f"[{datetime.now():%m-%d %H:%M}] OK   {label} ({res['minutes']} min) {extra}", flush=True)
            except Exception as e:
                res = {"label": label, "status": f"failed: {e}"}
                print(f"[{datetime.now():%m-%d %H:%M}] FAIL {label}: {e}", flush=True)
            done.append(res)
            if not a.dry_run:
                cols = sorted({k for d in done for k in d}, key=lambda k: (k != "label", k))
                with open(summary, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=cols)
                    w.writeheader()
                    w.writerows(done)
    ok = [d for d in done if d.get("status") == "done"]
    print(f"Finished: {len(ok)} ok, {len(done) - len(ok)} failed. Summary: {summary}", flush=True)


if __name__ == "__main__":
    main()
