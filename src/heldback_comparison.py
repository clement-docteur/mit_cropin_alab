"""Score our 6 features on the team's sealed QC held-back half, next to SAG and Lean 4.

The team's combined-model search (combined_model/) and Phase 7 (feature_exploration/) were judged once on a held-back
half of Cropin's QC polygons. To compare our 6-feature model on the same footing, this script:
  1. rebuilds that split exactly from their code (feature_exploration/scripts/p0_prepare.py and p0_qc_split.py):
     dedup within 100 m, then 0.25 deg blocks, seed 2026, the most balanced of 2,000 random block halves;
  2. trains each model on MapBiomas reference points using their training rules where our data allow it:
     interpreter agreement >= 2 and summer (Dec-Mar) NDVI > 0.6, and leaves out points in their MapBiomas lockbox blocks
     (0.5 deg blocks, 20% per state, seed 2026), so their sealed set stays sealed;
  3. uses their cutoff rule: 5% forest error on out-of-fold MapBiomas scores (5-fold CV by 0.5 deg block);
  4. scores once on the held-back half: AUC with a 0.25 deg block-bootstrap 95% CI, forest errors out of the forest
     polygons, plantation recall, and paired AUC differences against SAG and Lean 4.
The team's own held-back numbers (their features, 3-year as-of windows) are printed alongside for reference. They can't be
paired with ours. Our feature windows are fixed 2019-2022 monthly medians (gee/05).
Caveat: we looked at all QC polygons while developing our features (notebook 04 chose them on reference points only, but
the QC results were seen), so our held-back score is somewhat optimistic, like the team's own note on theirs.
Output is aggregate only. Run:  .venv/bin/python src/heldback_comparison.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_analysis import DATA, make_model, threshold_hiding_at_most  # noqa: E402
from winter_vs_lean4 import L4, SHORT, features  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious macOS matmul warnings (see CLAUDE.md)
TEAM_SEED, N_BOOT = 2026, 2000
SETS = {"SAG Oct-Jan (Cropin window)": ["SAG_octjan"], "SAG Sep-Nov": ["SAG_son"],
        "Lean 4 (rebuilt on our data)": L4, "Our 6 features": SHORT,
        "Lean 4 + our winter red-edge pair": L4 + ["B6_winter", "B8A_winter"],
        "Lean 4 + same pair in Oct-Jan (control)": L4 + ["B6_octjan", "B8A_octjan"]}
TEAM = {"REF: SAG": "0.825 [0.75-0.89], 3/59, 53%", "I2 (14 features)": "0.874 [0.82-0.92], 2/59, 46%",
        "B5 (random forest + AlphaEarth)": "0.928 [0.89-0.96], 2/59, 62%", "Lean 4 (Phase 7)": "0.829 [0.77-0.88], 3/59, 50%"}


def dedup(d, radius_m=100):
    """Copied from the team's p0_prepare.py so the split matches exactly."""
    lat0 = np.deg2rad(d.lat.mean())
    x = d.lon.values * 111320 * np.cos(lat0); y = d.lat.values * 110540
    keep = np.ones(len(d), bool); order = np.argsort(d.id.values)
    for i in order:
        if not keep[i]:
            continue
        dist = np.hypot(x - x[i], y - y[i])
        for j in np.where((dist < radius_m) & (np.arange(len(d)) != i) & keep)[0]:
            keep[j] = False
            if d.label.values[j] != d.label.values[i]:
                keep[i] = False
    return d[keep]


def team_qc_split():
    g = json.load(open(DATA / "raw/cropin_qc/cropin_brazil_qc_forest_plantation_1.geojson"))
    rows = []
    for i, f in enumerate(g["features"]):
        geom = f["geometry"]
        ring = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
        xs, ys = np.array([p[0] for p in ring]), np.array([p[1] for p in ring])
        rows.append(dict(id=i, lon=xs[:-1].mean(), lat=ys[:-1].mean(), qc_label=f["properties"].get("qc_label")))
    qc = pd.DataFrame(rows)
    qc["label"] = qc.qc_label.str.lower().str.startswith("plant").astype(int)
    qc = dedup(qc).reset_index(drop=True)
    qc["block"] = np.floor(qc.lon / 0.25).astype(int).astype(str) + "_" + np.floor(qc.lat / 0.25).astype(int).astype(str)
    blocks, rng = qc.block.unique(), np.random.default_rng(TEAM_SEED)
    nf, npl = (qc.label == 0).sum(), (qc.label == 1).sum()
    best = None
    for _ in range(2000):
        dev = set(rng.choice(blocks, size=len(blocks) // 2, replace=False))
        m = qc.block.isin(dev)
        score = abs((qc[m].label == 0).sum() - nf / 2) + abs((qc[m].label == 1).sum() - npl / 2)
        if best is None or score < best[0]:
            best = (score, dev)
    qc["split"] = np.where(qc.block.isin(best[1]), "dev", "heldback")
    return qc


def team_lockbox_blocks(ref):
    """Approximate their MapBiomas lockbox: their draw ran on their own point set, so this can't be exact. Used only
    to leave those areas out of training, which is the conservative direction."""
    b = np.floor(ref.lon / 0.5).astype(int).astype(str) + "_" + np.floor(ref.lat / 0.5).astype(int).astype(str)
    blk = pd.DataFrame({"block": b, "state": ref.state}).groupby("block").state.agg(lambda s: s.mode()[0]).reset_index()
    rng, lock = np.random.default_rng(TEAM_SEED), []
    for _, g in blk.groupby("state"):
        lock += list(rng.choice(g.block.values, size=int(round(0.2 * len(g))), replace=False))
    return b.isin(lock).values, b.values


def main():
    import glob
    ref = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(str(DATA / "gee_exports/ref_s2_bands_by_month_*.csv")))])
    pts = pd.read_csv(DATA / "processed/mapbiomas_ref_south.csv").set_index("id")
    ref = ref.set_index("id").join(pts[["lat", "lon", "agree2020"]])
    fr = features(ref).assign(y=(ref.label == "plantation").astype(int), lat=ref.lat, lon=ref.lon, state=ref.state,
                              agree=ref.agree2020)
    fr["NDVI_su"] = features(ref)["NDVI_su"]
    need = sorted(set(sum(SETS.values(), [])))
    fr = fr.dropna(subset=need + ["NDVI_su"])
    lock, blk = team_lockbox_blocks(fr)
    keep = (~lock) & (fr.agree >= 2).values & (fr.NDVI_su > 0.6).values
    tr, g_tr = fr[keep], blk[keep]
    print(f"training points: {len(tr)} of {len(fr)} ({tr.y.sum()} plantation) after their rules: agreement >= 2, "
          f"summer NDVI > 0.6, lockbox-area blocks left out ({lock.sum()} points)")

    split = team_qc_split()
    print("rebuilt team QC split:", split.groupby(["split", "label"]).size().unstack().rename(
        columns={0: "forest", 1: "plantation"}).to_dict("index"), "| team reported dev 58 F / 149 P, held-back 59 F / 148 P")
    raw = pd.read_csv(DATA / "gee_exports/qc_s2_bands_by_month.csv").set_index("id")
    hb = split[split.split == "heldback"].set_index("id")
    fq = features(raw.loc[hb.index]).assign(y=hb.label, block=hb.block).dropna(subset=need)
    yq, nf = fq.y.values, int((fq.y == 0).sum())
    print(f"held-back polygons scored: {len(fq)} ({nf} forest, {int(yq.sum())} plantation); "
          f"{len(hb) - len(fq)} dropped for missing seasons")

    P, rows = {}, []
    for name, cols in SETS.items():
        oof = np.zeros(len(tr))
        for a, b in GroupKFold(5).split(tr, tr.y, g_tr):
            oof[b] = make_model().fit(tr[cols].values[a], tr.y.values[a]).predict_proba(tr[cols].values[b])[:, 1]
        t = threshold_hiding_at_most(oof[tr.y.values == 0], 0.05)
        p = make_model().fit(tr[cols].values, tr.y.values).predict_proba(fq[cols].values)[:, 1]
        P[name] = p
        flag = p >= t
        rows.append({"model": name, "MapBiomas OOF AUC": round(roc_auc_score(tr.y, oof), 3), "held-back AUC": p,
                     "forest errors": f"{int(flag[yq == 0].sum())}/{nf}",
                     "plantation recall": f"{100 * flag[yq == 1].mean():.0f}%"})

    rng = np.random.default_rng(0)
    blocks = fq.block.values
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    boots = []
    while len(boots) < N_BOOT:
        s = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        if yq[s].min() != yq[s].max():
            boots.append(s)
    for r in rows:
        p = r["held-back AUC"]
        bs = [roc_auc_score(yq[s], p[s]) for s in boots]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        r["held-back AUC"] = f"{roc_auc_score(yq, p):.3f} [{lo:.2f}-{hi:.2f}]"
    pd.set_option("display.width", 250)
    print("\nOUR PIPELINE (2019-2022 monthly medians), team's split and cutoff rule:")
    print(pd.DataFrame(rows).set_index("model").to_string())

    print("\nPaired AUC differences on the held-back half (0.25 deg block bootstrap, 95% CI, one-sided p = share <= 0):")
    for a, b in [("SAG Oct-Jan (Cropin window)", "Our 6 features"), ("SAG Sep-Nov", "Our 6 features"),
                 ("Lean 4 (rebuilt on our data)", "Our 6 features"),
                 ("Lean 4 (rebuilt on our data)", "Lean 4 + our winter red-edge pair"),
                 ("Lean 4 (rebuilt on our data)", "Lean 4 + same pair in Oct-Jan (control)"),
                 ("Lean 4 + same pair in Oct-Jan (control)", "Lean 4 + our winter red-edge pair"),
                 ("SAG Oct-Jan (Cropin window)", "Lean 4 (rebuilt on our data)")]:
        d = np.array([roc_auc_score(yq[s], P[b][s]) - roc_auc_score(yq[s], P[a][s]) for s in boots])
        x = roc_auc_score(yq, P[b]) - roc_auc_score(yq, P[a])
        print(f"  {b:34s} - {a:28s}: {x:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], "
              f"p {np.mean(d <= 0):.3f}")

    print("\nTEAM'S OWN held-back results (their features and windows; AUC [CI], forest errors, recall), for reference:")
    for k, v in TEAM.items():
        print(f"  {k:34s} {v}")


if __name__ == "__main__":
    main()
