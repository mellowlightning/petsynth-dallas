#!/usr/bin/env python3
"""
HTML inventory report for the DLBS synthetic tau PET project.

Reads the manifest built by scripts/02_build_manifest.py and writes a single
self-contained HTML file (figures embedded) summarizing what is available
for synthesis and validation.

Usage
-----
python reports/make_inventory_report.py --manifest outputs/manifest/manifest_sessions.csv \
    --out outputs/reports/inventory_report.html
"""
import argparse
import base64
import io
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TRAIN_MEAN_AGE = 70.08  # fillna_age in generate_multiple_taupet.py (training-set mean)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150,
})


def fig_to_img(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{b64}">'


def sessions_by_wave(d):
    e = d[d.eligible]
    t1 = e.groupby("wave").size()
    tau = d[d.has_taupet_pair].groupby("wave").size().reindex(t1.index, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    x = range(len(t1))
    w = 0.36
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], t1.values, w, color=BLUE, label="T1w sessions (synthesis input)")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], tau.values, w, color=ORANGE, label="…with measured tau PET (validation)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 6, f"{int(b.get_height())}",
                    ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(list(x), [f"Wave {w}" for w in t1.index])
    ax.set_ylabel("Sessions")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_ylim(0, t1.max() * 1.18)
    return fig_to_img(fig, "Eligible T1w sessions and tau PET pairs by wave")


def age_hists(d):
    e = d[d.eligible]
    p = d[d.has_taupet_pair]
    bins = range(20, 101, 5)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharex=True)
    for ax, s, col, title in ((axes[0], e.age_mri, BLUE, f"All eligible T1w sessions (n={len(e)})"),
                              (axes[1], p.age_mri, ORANGE, f"Sessions with tau PET (n={len(p)})")):
        ax.hist(s, bins=bins, color=col, edgecolor="white", linewidth=1.5)
        ax.axvline(TRAIN_MEAN_AGE, color=INK, linestyle=(0, (3, 3)), linewidth=1)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("Age at MRI (years)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Sessions")
    axes[0].legend(handles=[plt.Line2D([], [], color=INK, linestyle=(0, (3, 3)), linewidth=1)],
                   labels=["model training mean age (70)"], frameon=False, fontsize=8, loc="upper left")
    return fig_to_img(fig, "Age at MRI for eligible sessions and tau PET sessions")


def gap_bar(d):
    g = d.loc[d.has_taupet_pair, "mri_to_taupet_years"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    bars = ax.bar([str(int(i)) for i in g.index], g.values, 0.6, color=ORANGE)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{int(b.get_height())}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xlabel("Tau PET age minus MRI age, same wave (years)")
    ax.set_ylabel("Sessions")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, g.max() * 1.18)
    return fig_to_img(fig, "Years between MRI and tau PET within a wave")


def table(df):
    return '<div class="wrap">' + df.to_html(index=False, border=0, classes="t", na_rep="", escape=False) + "</div>"


def build_html(d):
    e = d[d.eligible]
    pairs = d[d.has_taupet_pair]
    gap = pairs.mri_to_taupet_years
    waves_per_sub = e.groupby("participant_id").size().value_counts().sort_index()

    flow = pd.DataFrame([
        ("Participants in participants.tsv", d.participant_id.nunique()),
        ("Subject-wave rows in manifest", len(d)),
        ("Eligible for synthesis (T1w + MRI age)", len(e)),
        ("&nbsp;&nbsp;&nbsp;↳ excluded: no T1w and no MRI age at that wave", int((~d.eligible).sum())),
        ("Sessions with ≥2 T1w runs (last run used)", int((d.t1w_n_runs > 1).sum())),
        ("Measured tau PET scans", int(d.taupet_path.notna().sum())),
        ("&nbsp;&nbsp;&nbsp;↳ with a same-wave T1w (validation pairs)", len(pairs)),
        ("&nbsp;&nbsp;&nbsp;↳ participants contributing pairs", pairs.participant_id.nunique()),
        ("&nbsp;&nbsp;&nbsp;↳ participants with pairs at both waves 2 and 3", int((pairs.groupby('participant_id').size() == 2).sum())),
    ], columns=["", "Count"])

    long = pd.DataFrame({"Waves with an eligible T1w": waves_per_sub.index,
                         "Participants": waves_per_sub.values})

    scan_tau = (d[d.taupet_path.notna()]
                .groupby(["wave", "taupet_scanner", "taupet_frame_ms"], dropna=False).size()
                .reset_index(name="Scans")
                .assign(taupet_frame_ms=lambda x: x.taupet_frame_ms.str.split(";").map(lambda f: f"{len(f)} × {int(f[0])//60000} min"))
                .rename(columns={"wave": "Wave", "taupet_scanner": "Scanner", "taupet_frame_ms": "Frames"}))

    t1_scan = e.groupby(["t1w_scanner", "t1w_protocol"]).size().reset_index(name="Sessions")
    t1_scan.columns = ["Scanner", "Protocol", "Sessions"]

    css = """
    :root{--ink:#0b0b0b;--ink2:#52514e;--rule:#e4e3df;--bg:#fcfcfb;--blue:#2a78d6;--orange:#eb6834}
    body{background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0}
    main{max-width:880px;margin:0 auto;padding:32px 16px 64px}
    h1{font-size:26px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 8px;padding-top:12px;border-top:1px solid var(--rule)}
    .sub{color:var(--ink2);margin:0 0 20px}
    .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}
    .kpi{border:1px solid var(--rule);border-radius:8px;padding:12px 14px;background:#fff}
    .kpi b{display:block;font-size:26px} .kpi span{color:var(--ink2);font-size:13px}
    table.t{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}
    table.t th,table.t td{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:left}
    table.t th{color:var(--ink2);font-weight:600}
    .wrap{overflow-x:auto} table.t td{overflow-wrap:anywhere}
    img{max-width:100%;height:auto;margin:8px 0}
    .note{background:#fff;border-left:3px solid var(--orange);padding:10px 14px;margin:12px 0}
    ol li,ul li{margin:4px 0} code{background:#f0efec;padding:1px 4px;border-radius:3px;font-size:13px}
    """

    kpis = "".join(f'<div class="kpi"><b>{v}</b><span>{k}</span></div>' for k, v in [
        ("participants", d.participant_id.nunique()),
        ("T1w sessions to synthesize", len(e)),
        ("tau PET validation pairs", len(pairs)),
        ("median MRI-to-tau gap (yrs)", f"{gap.median():.0f}"),
    ])

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DLBS Data Inventory</title><style>{css}</style></head><body><main>
<h1>DLBS data inventory for synthetic tau PET</h1>
<p class="sub">OpenNeuro ds004856 v1.3.0 · Karlsson et al. U-Net taupet v1 · generated {date.today():%B %d, %Y} from metadata only (no images downloaded)</p>
<div class="kpis">{kpis}</div>

<h2>1. Cohort flow</h2>
{table(flow)}

<h2>2. Sessions by wave</h2>
{sessions_by_wave(d)}
<p>Every eligible session gets a synthetic scan. Measured tau PET exists only at waves 2 and 3, so validation is limited to {len(pairs)} sessions from {pairs.participant_id.nunique()} people.</p>
{table(long)}

<h2>3. Age coverage</h2>
{age_hists(d)}
<p>DLBS runs from age {int(e.age_mri.min())} to {int(e.age_mri.max())}. The model was trained on Alzheimer's cohorts with a mean age of 70, so synthetic scans for younger adults are an extrapolation. Tau PET sessions skew older ({pairs.age_mri.median():.0f} median vs {e.age_mri.median():.0f} overall), so validation will say little about the young end.</p>

<h2>4. MRI and tau PET are not acquired together</h2>
{gap_bar(d)}
<div class="note">Within a wave, tau PET came a median of {gap.median():.0f} years after the MRI (range {gap.min():.0f} to {gap.max():.0f}); only {int((gap == 0).sum())} of {len(pairs)} pairs share the same age. Ages are whole years, so these gaps are ±1 year. The synthetic scan reflects the brain at MRI time, so this gap is error that sits in the validation comparison, not in the model.</div>

<h2>5. Scanners and acquisition</h2>
<p><b>T1w MRI (model input):</b></p>
{table(t1_scan)}
<p><b>Measured tau PET (validation target):</b> all images are raw activity in Bq/mL in native space, starting 80 min after injection. None are SUVR images.</p>
{table(scan_tau)}
<p>The two PET scanners differ by wave, so any wave 2 vs wave 3 difference in validation is confounded with scanner. Wave 2 frames must be summed before SUVR.</p>

<h2>6. What the model expects (from the repository)</h2>
<ul>
<li><b>Inputs:</b> T1w MRI, age and optional plasma p-tau217. Sex is not an input. DLBS has no p-tau217, so every scan uses the MRI + age path (the script fills missing p-tau217 with the training mean).</li>
<li><b>Input CSV:</b> columns <code>file_names, age, plasma_ptau217, study</code>; the MRI is read from <code>&lt;mri_root&gt;/&lt;file_names&gt;/jademarec.nii.gz</code>.</li>
<li><b>Image grid:</b> 72 × 90 × 76 voxels at 2 mm. That is a crop of standard 2 mm MNI space (91 × 109 × 91), and the crop is not documented; the example images have blank headers.</li>
<li><b>Preprocessing used in training:</b> skull stripping and FreeSurfer 6.0 segmentation, then registration to 2 mm MNI. No container or script for this step ships with the repo.</li>
<li><b>Output:</b> written with an identity affine (<code>np.eye(4)</code>), so synthetic scans lose their MNI header. Our wrapper must copy the input header onto each output.</li>
<li><b>Output units:</b> SUVR with inferior cerebellar cortex reference (from the preprint).</li>
<li><b>Environment:</b> Python 3.9, TensorFlow 2.8.0. The weights file is in Git LFS.</li>
</ul>

<h2>7. Open questions</h2>
<ol>
<li>Exact MNI template and 72 × 90 × 76 bounding box: ask the Karlsson authors or reverse-engineer from their training pipeline.</li>
<li>How far apart can MRI and tau PET be to count as a validation pair? (Most are 1 to 3 years.)</li>
<li>Run FreeSurfer 6.0 to match training, or use a faster skull stripper and check equivalence?</li>
<li>Has DLBS already QC'd the T1w scans, or do we build exclusions ourselves?</li>
<li>Which server and GPU should production runs use?</li>
</ol>

<h2>8. Next steps</h2>
<ol>
<li>Pilot: download 3 to 5 T1w scans, preprocess, run the model on CPU, check outputs.</li>
<li>Write the T1 preprocessing script with an HTML QC report (MNI contour overlays).</li>
<li>Write the inference wrapper (manifest → model CSV, header fix, logging, restartable).</li>
<li>Write the tau PET pipeline: sum frames, co-register to T1, MNI 2 mm, SUVR, 7 mm smoothing.</li>
</ol>
</main></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.manifest)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(build_html(d))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
