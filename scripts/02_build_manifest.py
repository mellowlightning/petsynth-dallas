#!/usr/bin/env python3
"""
Build the subject-session manifest for the DLBS synthetic tau PET project.

One row per (participant, wave) that has any imaging or a recorded MRI age.
Reads only metadata: the BIDS file tree, JSON sidecars and participants.tsv.
No image data needs to be downloaded, so this runs on a DataLad clone
before `datalad get`.

Usage
-----
python scripts/02_build_manifest.py --bids /path/to/ds004856 --out derivatives/manifest
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path

import pandas as pd

WAVES = [1, 2, 3]


def read_sidecar(path):
    """Return the JSON sidecar as a dict, or {} if missing/unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def to_num(x):
    """participants.tsv codes missing as 'n/a', 'NA' or 'xx'."""
    return pd.to_numeric(x, errors="coerce")


def run_number(path):
    m = re.search(r"_run-(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else 0


def find(bids, sub, wave, pattern):
    """Image files (not sidecars) matching a pattern, sorted by run."""
    hits = glob.glob(os.path.join(bids, sub, f"ses-wave{wave}", pattern))
    return sorted(hits, key=run_number)


def scanner(sidecar):
    parts = [sidecar.get("Manufacturer"), sidecar.get("ManufacturersModelName")]
    return " ".join(p for p in parts if p) or None


def build(bids):
    parts = pd.read_csv(os.path.join(bids, "participants.tsv"), sep="\t", dtype=str)
    rows = []
    for _, p in parts.iterrows():
        sub = p["participant_id"]
        for w in WAVES:
            t1s = find(bids, sub, w, "anat/*_T1w.nii.gz")
            tau = find(bids, sub, w, "pet/*trc-18FAV1451*_pet.nii.gz")
            amy = find(bids, sub, w, "pet/*trc-18FAV45*_pet.nii.gz")
            age_mri = to_num(p.get(f"AgeMRI_W{w}"))
            if not (t1s or tau or amy) and pd.isna(age_mri):
                continue

            # Rule from the analysis plan: if several T1 runs exist, use the last one.
            t1 = t1s[-1] if t1s else None
            t1_json = read_sidecar(t1.replace(".nii.gz", ".json")) if t1 else {}
            tau_path = tau[-1] if tau else None
            tau_json = read_sidecar(tau_path.replace(".nii.gz", ".json")) if tau_path else {}
            age_tau = to_num(p.get(f"AgePETTau_W{w}"))

            row = {
                "participant_id": sub,
                "session_id": f"ses-wave{w}",
                "wave": w,
                "sex": p.get("Sex"),
                # T1 (model input)
                "t1w_path": os.path.relpath(t1, bids) if t1 else None,
                "t1w_n_runs": len(t1s),
                "t1w_scanner": scanner(t1_json),
                "t1w_protocol": t1_json.get("ProtocolName"),
                "age_mri": age_mri,
                "age_source": f"participants.tsv:AgeMRI_W{w}",
                # Plasma p-tau217 is not in the public release
                "ptau217_value": pd.NA,
                "ptau217_assay": pd.NA,
                # Measured tau PET (validation target)
                "taupet_path": os.path.relpath(tau_path, bids) if tau_path else None,
                "taupet_scanner": scanner(tau_json),
                "taupet_units": tau_json.get("Units"),
                "taupet_n_frames": len(tau_json.get("FrameDuration", [])) or None,
                "taupet_frame_ms": ";".join(str(int(float(x))) for x in tau_json.get("FrameDuration", [])) or None,
                "taupet_injection_offset_min": (-float(tau_json["InjectionStart"]) / 60000) if "InjectionStart" in tau_json else None,
                "age_taupet": age_tau,
                "mri_to_taupet_years": (age_tau - age_mri) if pd.notna(age_tau) and pd.notna(age_mri) else pd.NA,
                # Amyloid PET (not used by the model, kept for downstream analyses)
                "amypet_path": os.path.relpath(amy[-1], bids) if amy else None,
                "age_amypet": to_num(p.get(f"AgePETAmy_W{w}")),
            }

            # Eligibility for synthesis: readable T1 + age. (Readability and visual QC
            # are checked later in preprocessing; here we only gate on presence.)
            reasons = []
            if not t1:
                reasons.append("no_T1w")
            if pd.isna(age_mri):
                reasons.append("no_MRI_age")
            row["eligible"] = not reasons
            row["exclusion_reason"] = ";".join(reasons) or None
            row["has_taupet_pair"] = bool(t1 and tau_path)

            # Pipeline status columns, filled by later stages
            for col in ("preproc_status", "inference_status", "qc_status"):
                row[col] = "pending" if row["eligible"] else "n/a"
            rows.append(row)

    df = pd.DataFrame(rows).sort_values(["participant_id", "wave"]).reset_index(drop=True)
    assert not df.duplicated(["participant_id", "session_id"]).any(), "duplicate sessions"
    return df


DICTIONARY = [
    ("participant_id", "BIDS subject label", "sub-<id>"),
    ("session_id", "BIDS session label", "ses-wave1, ses-wave2, ses-wave3"),
    ("wave", "DLBS wave number", "1, 2, 3"),
    ("sex", "Biological sex from participants.tsv", "m = male, f = female"),
    ("t1w_path", "Selected T1w MPRAGE, relative to BIDS root (last run if several)", "path"),
    ("t1w_n_runs", "Number of T1w runs found in the session", "integer"),
    ("t1w_scanner", "MRI manufacturer and model from the T1w sidecar", "text"),
    ("t1w_protocol", "MRI protocol name from the T1w sidecar", "text"),
    ("age_mri", "Age at this wave's MRI (years, integer in source)", "numeric"),
    ("age_source", "Column the MRI age was taken from", "text"),
    ("ptau217_value", "Plasma p-tau217; not in the public release", "NA"),
    ("ptau217_assay", "Assay for p-tau217", "NA"),
    ("taupet_path", "Measured flortaucipir (AV-1451) PET, relative to BIDS root", "path"),
    ("taupet_scanner", "PET manufacturer and model from the sidecar", "text"),
    ("taupet_units", "Image units from the sidecar (raw activity, not SUVR)", "Bq/mL"),
    ("taupet_n_frames", "Number of frames stored in the PET image", "integer"),
    ("taupet_frame_ms", "Frame durations in ms, semicolon separated", "text"),
    ("taupet_injection_offset_min", "Minutes from injection to scan start", "numeric"),
    ("age_taupet", "Age at this wave's tau PET (years)", "numeric"),
    ("mri_to_taupet_years", "age_taupet minus age_mri (integer ages, so +/- 1 year resolution)", "numeric"),
    ("amypet_path", "Measured florbetapir (AV-45) PET, relative to BIDS root", "path"),
    ("age_amypet", "Age at this wave's amyloid PET (years)", "numeric"),
    ("eligible", "Session can be sent to synthesis (has T1w and MRI age)", "True, False"),
    ("exclusion_reason", "Why a session is not eligible", "no_T1w; no_MRI_age"),
    ("has_taupet_pair", "Session has both a T1w and a measured tau PET", "True, False"),
    ("preproc_status", "T1 preprocessing state", "pending, done, failed, n/a"),
    ("inference_status", "Model inference state", "pending, done, failed, n/a"),
    ("qc_status", "Output QC state", "pending, pass, fail, n/a"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bids", required=True, help="Path to the ds004856 v1.3.0 BIDS root")
    ap.add_argument("--out", required=True, help="Output directory")
    a = ap.parse_args()

    Path(a.out).mkdir(parents=True, exist_ok=True)
    df = build(a.bids)
    df.to_csv(os.path.join(a.out, "manifest_sessions.csv"), index=False)
    pd.DataFrame(DICTIONARY, columns=["variable", "description", "levels"]).to_csv(
        os.path.join(a.out, "manifest_data_dictionary.csv"), index=False)
    missing = set(df.columns) - {d[0] for d in DICTIONARY}
    assert not missing, f"undocumented columns: {missing}"

    print(f"{len(df)} sessions, {df.participant_id.nunique()} participants, "
          f"{int(df.eligible.sum())} eligible for synthesis, "
          f"{int(df.has_taupet_pair.sum())} with a measured tau PET pair")


if __name__ == "__main__":
    main()
