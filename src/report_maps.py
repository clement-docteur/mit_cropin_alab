"""Map figures for the final report, from the gee/11 exports (public data only, no Cropin locations).

r11_mapbiomas_landscape  True colour next to MapBiomas over a plantation landscape in Parana.
r12_harvest_rotation     Hansen year of tree loss over the same landscape: blocks cut in different years.
r13_plantation_map       A 5 km x 5 km zoom: true colour, MapBiomas 10 m, SAG alone and our model, each at
                         its frozen cutoff, on tree pixels (summer NDVI > 0.6, the master table's tree filter).

The model is the final 13-feature ridge ("Red features: ridge LR", fit for mb_test/region_test). It is
refit here from the master table with the same recipe (median imputation, standardisation, class and
QC weights, C = 0.1) and checked against the published coefficients and the mb_test and region_test
results before use. The cutoff is the frozen one from validation (0.0728 on P(forest)).

The pixel features use the team's own formulas (combined_model/master_v5/features.py). Before drawing
the map, the same code runs on the gee/11 check export (the inputs at the 2,290 MapBiomas reference
points) and is compared with the master table, feature by feature and call by call.

Inputs (local, gitignored): data/processed/master_features_v5.csv,
  data/gee_exports/report_maps/{rm_land_20m*.tif, rm_zoom_10m*.tif, rm_zoom_30m*.tif,
                                rm_check_10m.csv, rm_check_30m.csv}
Usage: .venv/bin/python src/report_maps.py [model | check | maps]   (default: all three)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_analysis import PAL, ROOT, set_style  # noqa: E402

sys.path.insert(0, str(ROOT / "combined_model" / "master_v5"))
import features as F  # noqa: E402  (Nathan's definitions, imported unchanged)
import harvest_core as H  # noqa: E402

OUT = ROOT / "figures" / "report"
EXP = ROOT / "data" / "gee_exports" / "report_maps"
MASTER = ROOT / "data" / "processed" / "master_features_v5.csv"
COEF = ROOT / "models_trained_new_data/results_validation/red_features_model/red_models_coefficients.csv"
ASOF, C_RIDGE, T_FOREST, MAX_FOREST_ERROR = 2022, 0.1, 0.07281061950997735, 0.05
MONTHS, WINTER, SUMMER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12], [4, 5, 6, 7, 8, 9], [1, 2, 3, 12]
NODATA = -32768


# ================================================================== model
def sample_weights(d):
    """models_trained_new_data/common.py: class balance, then QC rows carry half the training weight."""
    y, qc = d["label_forest"].to_numpy(), d["is_qc"].to_numpy()
    w = np.where(y == 1, len(y) / (2 * (y == 1).sum()), len(y) / (2 * (y == 0).sum()))
    w[qc] *= w[~qc].sum() / w[qc].sum()
    return w


class Ridge:
    """Same recipe as common.Fitted(d, cols, "lr", penalty="l2", C=0.1). .p_forest(df) = P(forest)."""

    def __init__(self, d, cols):
        self.cols = cols
        X = d[cols].to_numpy(float)
        self.med = np.nanmedian(X, axis=0)
        self.sc = StandardScaler().fit(self._fill(X))
        self.lr = LogisticRegression(C=C_RIDGE, max_iter=5000).fit(
            self.sc.transform(self._fill(X)), d["label_forest"], sample_weight=sample_weights(d))

    def _fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def p_forest(self, d):
        return self.lr.predict_proba(self.sc.transform(self._fill(d[self.cols].to_numpy(float))))[:, 1]


def threshold_max_forest_error(p, y, max_rate=MAX_FOREST_ERROR):
    pf = np.sort(p[y == 1])
    return pf[int(np.floor(max_rate * len(pf) + 1e-9))]


def load_master():
    df = pd.read_csv(MASTER, low_memory=False)
    df["label_forest"] = 1 - df["label"]
    df["filter_pass"] = df["filter_pass"].astype(str).eq("True")
    df["is_qc"] = df["set"].isin(["qc", "qcnov"])
    return df


def sag_cutoff(train):
    """SAG alone (common.SagAlone) as in 01_train_validate: out-of-fold over the QC folds, median imputed
    per fold, direction set on training QC, cutoff = at most 5% of QC training forests called plantation."""
    qc = train["is_qc"].to_numpy()
    oof = np.full(len(train), np.nan)
    for k in range(5):
        va = qc & (train["cv_fold"] == k).to_numpy()
        near = ~qc & train["cell05"].isin(set(train.loc[va, "cell05"])).to_numpy()
        tr = ~va & ~near
        s_tr = train.loc[tr, "nc_A_SAG"].to_numpy(float)
        med = np.nanmedian(s_tr)
        y_tr, s_trq = train.loc[tr & qc, "label_forest"], train.loc[tr & qc, "nc_A_SAG"].fillna(med)
        sign = 1.0 if np.corrcoef(y_tr, s_trq)[0, 1] >= 0 else -1.0
        oof[va] = sign * train.loc[va, "nc_A_SAG"].fillna(med).to_numpy()
    t = threshold_max_forest_error(oof[qc], train.loc[qc, "label_forest"].to_numpy())
    return sign, t


def build_model(verbose=True):
    df = load_master()
    coef = pd.read_csv(COEF, index_col=0)["ridge LR"]
    cols = list(coef.index)
    train = df[df["role"] == "train"].reset_index(drop=True)
    m = Ridge(train, cols)
    diff = np.abs(m.lr.coef_[0] - coef.to_numpy()).max()
    assert diff < 1e-3, f"refit does not match the published coefficients (max diff {diff:.4f})"
    sag_sign, sag_t = sag_cutoff(train)

    def calls(flag, y):
        return f"{flag[y == 0].sum()}/{(y == 0).sum()} plantations caught, {flag[y == 1].sum()}/{(y == 1).sum()} forests"
    mb = df[(df["role"] == "mb_test") & df["filter_pass"]]
    rg = df[(df["role"] == "region_test") & df["filter_pass"]]
    got = {"mb": calls(m.p_forest(mb) < T_FOREST, mb["label_forest"].to_numpy()),
           "region": calls(m.p_forest(rg) < T_FOREST, rg["label_forest"].to_numpy())}
    assert got["mb"].startswith("163/175") and got["mb"].endswith("8/757 forests"), got["mb"]
    assert got["region"].endswith("22/24480 forests"), got["region"]
    qc = df[df["role"] == "qc_test"]
    s = sag_sign * qc["nc_A_SAG"].fillna(train["nc_A_SAG"].median()).to_numpy()
    got["sag_qc"] = calls(s < sag_t, qc["label_forest"].to_numpy())
    if verbose:
        print(f"ridge refit: max coefficient difference {diff:.1e}")
        print(f"  mb_test     {got['mb']}  (published: 163/175, 8/757)")
        print(f"  region_test {got['region']}  (published: 22/24,480 forests)")
        print(f"SAG alone: forest if {'+' if sag_sign > 0 else '-'}SAG >= {sag_t:.3f}; "
              f"qc_test {got['sag_qc']}  (published: 59/110, 4/59)")
    return m, (sag_sign, sag_t), df


# ================================================================== features from the gee/11 inputs
def _scaled(tab, name, factor):
    v = tab[name].to_numpy(float)
    v[v == NODATA] = np.nan
    return v / factor


def features_from_inputs(t10, t30):
    """t10, t30: DataFrames (one row per point or pixel) with the gee/11 band names. Returns the 13
    model features plus nc_A_SAG and su_NDVI, using features.py for every definition."""
    year = np.array([y for y in range(ASOF - 2, ASOF + 1) for m in MONTHS])
    month = np.array([m for y in range(ASOF - 2, ASOF + 1) for m in MONTHS])
    win = np.isin(month, WINTER)

    def stack(idx, factor, keep):
        cols = [f"{idx}_{y}_{m:02d}" for y, m in zip(year[keep], month[keep])]
        return np.stack([_scaled(t10, c, factor) for c in cols], axis=1)
    calendar = lambda y, m: y
    summer = lambda y, m: y if m == 12 else y - 1
    out = pd.DataFrame(index=t10.index)
    for name, idx, factor in [("mm_SAG_win", "SAG", 100), ("nc_wi3_NDMI", "NDMI", 1e4),
                              ("mm_NDVI_win", "NDVI", 1e4), ("mm_B8A_win", "B8A", 1e4)]:
        out[name] = F._seasonal(stack(idx, factor, win), year[win], month[win], WINTER, calendar, ASOF)
    out["nc_su3_NDMI"] = F._seasonal(stack("NDMI", 1e4, np.ones_like(win)), year, month, SUMMER, summer, ASOF)
    out["nc_E_eth_sd50"] = _scaled(t10, "eth_sd50", 100)
    out["nc_nfw"] = _scaled(t10, "nfw", 1)
    out["nc_A_SAG"] = _scaled(t10, "sg_SAG", 100)
    out["su_NDVI"] = _scaled(t10, "su_NDVI", 1e4)

    n = len(t30)
    nbr = np.full((n, len(F.YEARS)), np.nan)
    ndvi = np.full((n, len(F.YEARS)), np.nan)
    for j, y in enumerate(F.YEARS):
        if y <= ASOF:
            nbr[:, j] = _scaled(t30, f"NBR_{y}", 1e4)
        if ASOF - 24 <= y <= ASOF:
            ndvi[:, j] = _scaled(t30, f"NDVI_{y}", 1e4)
    std, frac = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):           # rh_s_std and rh_s_frac_below_forest exactly as harvest_core.pixel_features
        v = nbr[i][np.isfinite(nbr[i])]
        if len(v) >= 8:
            ys = H.despike(v)
            std[i], frac[i] = ys.std(), np.mean(ys < F.CANOPY)
    h = pd.DataFrame({"rh_s_std": std, "rh_s_frac_below_forest": frac,
                      "nc_D_years_continuous_forest": F.landsat_history(nbr, ndvi, ASOF)["nc_D_years_continuous_forest"],
                      "lh_natural_run_years": F.land_history(
                          t30[[f"mb_{y}" for y in range(1985, ASOF + 1)]].to_numpy(float), ASOF)["lh_natural_run_years"],
                      "nc_hansen_tc2000": t30["tc2000"].to_numpy(float),
                      "nc_D_h_total_loss_px": _scaled(t30, "loss150", 100)}, index=t30.index)
    return out, h


# ================================================================== check against the master table
def check(m, sag, df):
    t10 = pd.read_csv(EXP / "rm_check_10m.csv").drop_duplicates("id").set_index("id")
    t30 = pd.read_csv(EXP / "rm_check_30m.csv").drop_duplicates("id").set_index("id")
    ids = t10.index.intersection(t30.index)
    s2, hist = features_from_inputs(t10.loc[ids], t30.loc[ids])
    mine = s2.join(hist)
    ref = df[df["set"] == "mb"].assign(id=lambda d: d["id"].astype(int)).set_index("id")
    ids = mine.index.intersection(ref.index)
    mine, ref = mine.loc[ids], ref.loc[ids]
    rows = []
    for c in m.cols + ["nc_A_SAG"]:
        a, b = mine[c].to_numpy(float), ref[c].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        sd = np.nanstd(b)
        rows.append({"feature": c, "points": int(ok.sum()), "rank corr": spearmanr(a[ok], b[ok])[0],
                     "median |diff| / SD": np.median(np.abs(a[ok] - b[ok])) / sd,
                     "within 0.1 SD": np.mean(np.abs(a[ok] - b[ok]) <= 0.1 * sd)})
    tab = pd.DataFrame(rows).set_index("feature")
    pm, pr = m.p_forest(mine), m.p_forest(ref)
    call_m, call_r = pm < T_FOREST, pr < T_FOREST
    sm = sag[0] * mine["nc_A_SAG"].to_numpy() < sag[1]
    sr = sag[0] * ref["nc_A_SAG"].to_numpy() < sag[1]
    print(f"\nCheck on {len(ids)} MapBiomas reference points (gee/11 inputs + features.py vs master table):")
    print(tab.round(3).to_string())
    print(f"model: rank corr of P(forest) {spearmanr(pm, pr)[0]:.3f}; same call at the cutoff "
          f"{np.mean(call_m == call_r):.1%} ({(call_m != call_r).sum()} points differ)")
    print(f"SAG alone: same call {np.mean(sm == sr):.1%}")
    return tab


# ================================================================== GeoTIFF reading
def read_tif(prefix, names):
    """Read a gee/11 GeoTIFF export (one or several tiles) into {band: 2-D array} plus the geotransform."""
    import tifffile
    files = sorted(EXP.glob(f"{prefix}*.tif"))
    assert files, f"no {prefix}*.tif in {EXP}"
    tiles = []
    for f in files:
        with tifffile.TiffFile(f) as tf:
            page = tf.pages[0]
            sx, sy = page.tags["ModelPixelScaleTag"].value[:2]
            x0, y0 = page.tags["ModelTiepointTag"].value[3:5]
            a = tf.asarray()
        if a.ndim == 3 and a.shape[0] == len(names) and a.shape[-1] != len(names):
            a = np.moveaxis(a, 0, -1)
        assert a.shape[-1] == len(names), f"{f.name}: {a.shape[-1]} bands, expected {len(names)}"
        tiles.append((x0, y0, a))
    X0, Y0 = min(t[0] for t in tiles), max(t[1] for t in tiles)
    W = max(round((t[0] - X0) / sx) + t[2].shape[1] for t in tiles)
    Hh = max(round((Y0 - t[1]) / sy) + t[2].shape[0] for t in tiles)
    full = np.full((Hh, W, len(names)), NODATA, dtype=np.int32)
    for x0, y0, a in tiles:
        r, c = round((Y0 - y0) / sy), round((x0 - X0) / sx)
        full[r:r + a.shape[0], c:c + a.shape[1]] = a
    return {n: full[..., i] for i, n in enumerate(names)}, (X0, Y0, sx, sy)


def names10():
    n = ["R", "G", "B", "mb10_2022", "sg_SAG", "su_NDVI", "eth_sd50", "nfw"]
    for y in range(ASOF - 2, ASOF + 1):
        for mth in MONTHS:
            tag = f"_{y}_{mth:02d}"
            n += [f"SAG{tag}", f"NDMI{tag}", f"NDVI{tag}", f"B8A{tag}"] if mth in WINTER else [f"NDMI{tag}"]
    return n


def names30():
    return ([f"NBR_{y}" for y in range(1985, ASOF + 1)] + [f"NDVI_{y}" for y in range(ASOF - 24, ASOF + 1)]
            + [f"mb_{y}" for y in range(1985, ASOF + 1)] + ["tc2000", "loss150"])


NAMES_LAND = ["R", "G", "B", "mb30_2020", "mb10_2022", "lossyear", "tc2000"]


# ================================================================== drawing helpers
def rgb(b, lo=0, hi=1500, gamma=0.9):
    a = np.stack([b["R"], b["G"], b["B"]], -1).astype(float)
    a[a == NODATA] = np.nan
    return np.clip((a - lo) / (hi - lo), 0, 1) ** gamma


def faded(img, keep=0.35):
    """Greyscale, lightened true colour as a quiet background."""
    g = np.nanmean(img, axis=-1, keepdims=True)
    return np.repeat(1 - keep + keep * g, 3, axis=-1)


def scale_bar(ax, px_m, shape, km, color="white"):
    h, w = shape[:2]
    L = km * 1000 / px_m
    x, y = w * 0.05, h * 0.93
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=3, foreground="#222222")]
    ax.plot([x, x + L], [y, y], color="white", lw=3, solid_capstyle="butt",
            path_effects=[pe.Stroke(linewidth=5, foreground="#222222"), pe.Normal()])
    ax.text(x + L / 2, y - h * 0.025, f"{km:g} km", color="white", ha="center", va="bottom", fontsize=8.5,
            fontweight="bold", path_effects=halo)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)


def clean(ax, title):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#BBBBBB")
    ax.set_title(title, loc="left", fontsize=10)


FOREST_CL, PLANT_CL = {3}, {9}
OTHER_RGB = np.array([0.90, 0.90, 0.88])


def class_rgb(cls, bg=None):
    """MapBiomas classes: forest blue, plantation burgundy, everything else light grey (or the faded bg)."""
    out = np.repeat(OTHER_RGB[None, None, :], cls.shape[0] * cls.shape[1], 0).reshape(*cls.shape, 3) if bg is None else bg.copy()
    out[np.isin(cls, list(FOREST_CL))] = mpl_rgb(PAL["forest"])
    out[np.isin(cls, list(PLANT_CL))] = mpl_rgb(PAL["plantation"])
    return out


def mpl_rgb(hexcol):
    from matplotlib.colors import to_rgb
    return np.array(to_rgb(hexcol))


def call_rgb(tree, plant, bg):
    out = bg.copy()
    out[tree & ~plant] = mpl_rgb(PAL["forest"])
    out[tree & plant] = mpl_rgb(PAL["plantation"])
    return out


def legend_calls(fig, labels, y=-0.02):
    fig.legend(handles=[Patch(color=PAL["plantation"], label=labels[0]), Patch(color=PAL["forest"], label=labels[1]),
                        Patch(color=OTHER_RGB, ec="#BBBBBB", label=labels[2])],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, y), fontsize=9)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ================================================================== the three maps
def zoom_box_in_land(gt_land, gt_zoom, zshape):
    X0, Y0, sx, sy = gt_land
    x0, y0, zx, zy = gt_zoom
    return ((x0 - X0) / sx, (Y0 - y0) / sy, zshape[1] * zx / sx, zshape[0] * zy / sy)


def loss150_from_land(land, gtl, gt30, shape30):
    """Hansen loss (years ASOF-19..ASOF) within 150 m of each 30 m pixel, in 30 m-pixel equivalents, x100.

    The gee/11 `loss150` band came out as 0/1 (only the centre pixel's loss, not a 150 m count), so it is
    rebuilt here from the 20 m `lossyear` band of the landscape export: count 20 m loss pixels whose
    centres are within 150 m, times (20/30)^2.
    """
    from scipy.ndimage import convolve
    ly = land["lossyear"]
    lost = ((ly >= ASOF - 19 - 2000) & (ly <= ASOF - 2000) & (ly != NODATA)).astype(float)
    X0, Y0, sx, sy = gtl
    r = int(150 // sx)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = ((xx * sx) ** 2 + (yy * sy) ** 2 <= 150 ** 2).astype(float)
    count = convolve(lost, disk, mode="constant") * (sx * sy) / 900
    x0, y0, SX, SY = gt30
    cols = ((x0 + (np.arange(shape30[1]) + 0.5) * SX - X0) // sx).astype(int)
    rows = ((Y0 - (y0 - (np.arange(shape30[0]) + 0.5) * SY)) // sy).astype(int)
    assert cols.min() >= r and rows.min() >= r and cols.max() < ly.shape[1] - r and rows.max() < ly.shape[0] - r
    return np.round(count[np.ix_(rows, cols)] * 100)


def maps(m, sag):
    land, gtl = read_tif("rm_land_20m", NAMES_LAND)
    z10, gt10 = read_tif("rm_zoom_10m", names10())
    z30, gt30 = read_tif("rm_zoom_30m", names30())
    z30["loss150"] = loss150_from_land(land, gtl, gt30, z30["tc2000"].shape)
    box = zoom_box_in_land(gtl, gt10, z10["R"].shape)

    # ---- r11 MapBiomas over the landscape
    tc = rgb(land)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    axes[0].imshow(tc)
    clean(axes[0], "Sentinel-2, 2022 (true colour)")
    axes[1].imshow(class_rgb(land["mb30_2020"]))
    clean(axes[1], "MapBiomas Collection 9 (30 m), 2020")
    axes[2].imshow(class_rgb(land["mb10_2022"]))
    clean(axes[2], "MapBiomas 10 m (Collection 4), 2022")
    for ax in axes:
        scale_bar(ax, gtl[2], tc.shape, 2, color="white" if ax is axes[0] else PAL["ink"])
    fig.legend(handles=[Patch(color=PAL["plantation"], label="Plantation (class 9)"),
                        Patch(color=PAL["forest"], label="Forest (class 3)"),
                        Patch(color=OTHER_RGB, ec="#BBBBBB", label="Everything else")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), fontsize=9)
    share = {k: f"{np.isin(land[k], [9]).mean():.0%} plantation, {np.isin(land[k], [3]).mean():.0%} forest"
             for k in ["mb30_2020", "mb10_2022"]}
    print("r11 area shares:", share)
    fig.suptitle("What MapBiomas sees over a plantation landscape in Paraná", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    save(fig, "r11_mapbiomas_landscape")

    # ---- r12 harvest rotation
    ly = land["lossyear"].astype(float)
    ly[(ly <= 0) | (ly == NODATA)] = np.nan
    years = np.arange(2001, 2026)
    cmap = ListedColormap(plt.get_cmap("cividis")(np.linspace(0, 1, len(years))))
    norm = BoundaryNorm(np.arange(2000.5, 2026.5), cmap.N)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), gridspec_kw={"wspace": 0.04})
    axes[0].imshow(tc)
    clean(axes[0], "Sentinel-2, 2022 (true colour)")
    axes[1].imshow(faded(tc))
    im = axes[1].imshow(2000 + ly, cmap=cmap, norm=norm, interpolation="nearest")
    clean(axes[1], "Year of tree loss (Hansen, 2001–2025)")
    for ax in axes:
        scale_bar(ax, gtl[2], tc.shape, 2, color="white" if ax is axes[0] else PAL["ink"])
    cb = fig.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02, ticks=[2001, 2005, 2010, 2015, 2020, 2025])
    cb.set_label("Year the trees were cleared")
    lost = np.isfinite(ly)
    print(f"r12: {lost.mean():.0%} of the landscape lost tree cover at least once in 2001-2025; "
          f"{len(np.unique(ly[lost]))} different loss years")
    fig.suptitle("Plantations are cut in blocks, a few each year; native forest stays uncut",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, "r12_harvest_rotation")

    # ---- r13 our plantation map
    H10, W10 = z10["R"].shape
    flat10 = pd.DataFrame({k: v.ravel() for k, v in z10.items() if k not in ("R", "G", "B")})
    flat30 = pd.DataFrame({k: v.ravel() for k, v in z30.items()})
    s2, hist = features_from_inputs(flat10, flat30)
    # each 10 m pixel takes the 30 m pixel it falls in
    x0, y0, sx, sy = gt10
    X0, Y0, SX, SY = gt30
    cols = np.clip(((x0 + (np.arange(W10) + 0.5) * sx - X0) // SX).astype(int), 0, z30["tc2000"].shape[1] - 1)
    rows = np.clip(((Y0 - (y0 - (np.arange(H10) + 0.5) * sy)) // SY).astype(int), 0, z30["tc2000"].shape[0] - 1)
    idx30 = (rows[:, None] * z30["tc2000"].shape[1] + cols[None, :]).ravel()
    feats = s2.join(hist.iloc[idx30].reset_index(drop=True))
    p_forest = m.p_forest(feats).reshape(H10, W10)
    tree = (feats["su_NDVI"].to_numpy() > 0.6).reshape(H10, W10)
    ours = p_forest < T_FOREST
    sag_plant = (sag[0] * feats["nc_A_SAG"].to_numpy() < sag[1]).reshape(H10, W10)
    mb_plant = z10["mb10_2022"] == 9

    tc = rgb(z10)
    bg = faded(tc)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10.8), gridspec_kw={"wspace": 0.04, "hspace": 0.12})
    axes = axes.ravel()
    axes[0].imshow(tc)
    clean(axes[0], "Sentinel-2, 2022 (true colour)")
    for ax, plant, title in [(axes[1], mb_plant, "MapBiomas 10 m, 2022"),
                             (axes[2], sag_plant, "SAG alone (Cropin's signal) at its cutoff"),
                             (axes[3], ours, "Our model at its frozen cutoff")]:
        ax.imshow(call_rgb(tree, plant, bg))
        clean(ax, f"{title}\n{plant[tree].mean():.0%} of tree pixels called plantation")
    for ax in axes:
        scale_bar(ax, gt10[2], tc.shape, 1, color="white" if ax is axes[0] else PAL["ink"])
    legend_calls(fig, ["Called plantation", "Tree pixel not called plantation", "Not a tree pixel (summer NDVI ≤ 0.6)"])
    agree = np.mean(ours[tree] == mb_plant[tree])
    print(f"r13: tree pixels {tree.mean():.0%} of the area; called plantation: MapBiomas "
          f"{mb_plant[tree].mean():.1%}, SAG {sag_plant[tree].mean():.1%}, ours {ours[tree].mean():.1%}; "
          f"ours agrees with MapBiomas on {agree:.1%} of tree pixels")
    fig.suptitle("Our plantation map next to MapBiomas and SAG, 5 km × 5 km in Paraná",
                 x=0.01, y=0.95, ha="left", fontsize=12, fontweight="bold")
    save(fig, "r13_plantation_map")

    # landscape overview with the zoom box, for the r13 caption (small inset figure)
    fig, ax = plt.subplots(figsize=(4, 4.4))
    ax.imshow(rgb(land))
    ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec="#FFD400", lw=2))
    clean(ax, "Zoom area within the landscape")
    scale_bar(ax, gtl[2], land["R"].shape, 2)
    save(fig, "r13b_zoom_locator")


if __name__ == "__main__":
    pick = set(sys.argv[1:]) or {"model", "check", "maps"}
    set_style()
    model, sag, master = build_model()
    if "check" in pick:
        check(model, sag, master)
    if "maps" in pick:
        maps(model, sag)
