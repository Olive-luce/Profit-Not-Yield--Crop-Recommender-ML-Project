"""Reproduce the report's dataset audit, error analysis and figures.

Run:  python "Project Report/analysis.py"
Reads the cleaned panels and NASA POWER cache, trains the 13-crop LightGBM
model, prints the metrics used in the paper and writes the figures to the
same folder.
"""
from __future__ import annotations

import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import linregress
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)

CROPS = ["aus", "aman", "boro", "jute", "potato", "onion", "garlic", "tomato",
         "cabbage", "cauliflower", "radish", "beans", "laushak"]
FIELD = ["aus", "aman", "boro", "jute", "potato"]
SEASON = {c: "Rabi" for c in ["boro", "potato", "onion", "garlic", "tomato",
                              "cabbage", "cauliflower", "radish", "beans", "laushak"]}
SEASON.update({"aus": "Kharif 1", "jute": "Kharif 1", "aman": "Kharif 2"})
ORDER = ["aus", "aman", "boro", "jute", "potato", "onion", "garlic", "tomato",
         "cabbage", "cauliflower", "radish", "beans", "laushak"]
COL = {"Rabi": "#2c7557", "Kharif 1": "#b5852f", "Kharif 2": "#2f6f7c"}
GOLD, FOREST, LEAF, TEAL, RED = "#b5852f", "#1e4b38", "#2c7557", "#2f6f7c", "#a33a2a"
WINDOWS = {
    "aus": [(0, m) for m in (3, 4, 5, 6, 7)],
    "jute": [(0, m) for m in (3, 4, 5, 6, 7)],
    "aman": [(0, m) for m in (7, 8, 9, 10, 11)],
    "boro": [(-1, 12)] + [(0, m) for m in (1, 2, 3, 4, 5)],
}
for c in ["potato", "onion", "garlic", "tomato", "cabbage", "cauliflower", "radish", "beans", "laushak"]:
    WINDOWS[c] = [(-1, 11), (-1, 12)] + [(0, m) for m in (1, 2, 3)]

WEATHER_FEATS = ["tmax", "tmin", "tmean", "rh", "solar", "rain", "dtr",
                 "tmean_early", "tmean_mid", "tmean_late", "rain_early", "rain_mid", "rain_late"]

ALIAS = {
    "Barisal": "Barishal", "Bogra": "Bogura", "Chittagong": "Chattogram",
    "Comilla": "Cumilla", "Jessore": "Jashore", "Jhalokati": "Jhalokati",
    "Jhallokati": "Jhalokati",
    "Khagrachhari": "Khagrachhari", "Khagrachari": "Khagrachhari",
    "Moulvibazar": "Moulvibazar", "Maulvibazar": "Moulvibazar",
    "Netrokona": "Netrokona", "Netrakona": "Netrokona",
    "Coxs Bazar": "Cox's Bazar",
}

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.family": "DejaVu Sans",
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "legend.frameon": False,
})


def canon(name: str) -> str:
    s = str(name).strip()
    return ALIAS.get(s, s)


def load_panel():
    f = pd.read_csv("data/bangladesh_crop_climate_dataset_v1.0/data/crops_district.csv")
    f["district"] = f["district"].map(canon)
    f["crop"] = f["crop"].str.lower().str.strip()
    f["year"] = f["year"].astype(int)
    unit = f["production_unit"].astype(str).str.lower()
    prod_t = np.where(unit.isin(["bale", "bales"]), f["production"] * 0.18, f["production"])
    f = pd.DataFrame({"district": f["district"], "year": f["year"], "crop": f["crop"],
                      "yield_t_ha": prod_t / f["area_ha"]})
    f = f.dropna(subset=["district", "crop", "year", "yield_t_ha"])
    f = f[(f["year"] >= 2004) & (f["year"] <= 2025) & (f["yield_t_ha"] > 0)]
    lo = f.groupby("crop")["yield_t_ha"].transform(lambda x: x.quantile(0.005))
    hi = f.groupby("crop")["yield_t_ha"].transform(lambda x: x.quantile(0.995))
    f = f[(f["yield_t_ha"] >= lo) & (f["yield_t_ha"] <= hi)]

    v = pd.read_csv("data/BBS_vegetables_2014_2024.csv")
    v["district"] = v["District"].map(canon)
    v["crop"] = v["Crop"].str.lower().str.strip()
    v["year"] = v["Year"].astype(int)
    v["yield_t_ha"] = v["Production (M.Ton)"] / (v["Area (Acres)"] * 0.4046856)
    v = v[["district", "year", "crop", "yield_t_ha"]].dropna()
    v = v[(v["year"] >= 2014) & (v["year"] <= 2024) & (v["yield_t_ha"] > 0)]
    lo = v.groupby("crop")["yield_t_ha"].transform(lambda x: x.quantile(0.005))
    hi = v.groupby("crop")["yield_t_ha"].transform(lambda x: x.quantile(0.995))
    v = v[(v["yield_t_ha"] >= lo) & (v["yield_t_ha"] <= hi)]

    p = pd.concat([f, v], ignore_index=True)
    p["season"] = p["crop"].map(SEASON)
    return p.sort_values(["district", "crop", "year"]).reset_index(drop=True), len(f), len(v)


def load_weather():
    frames = []
    for path in glob.glob("cache/power_*_2003_2025.csv"):
        d = pd.read_csv(path)
        d["district"] = os.path.basename(path)[6:-13]
        frames.append(d)
    w = pd.concat(frames, ignore_index=True)
    w["rain_mm"] = w["PRECTOTCORR"]
    return w


def add_weather(panel):
    wx = {d: g.set_index(["year", "month"]).sort_index() for d, g in load_weather().groupby("district")}
    slug = {re.sub(r"[^a-z]", "", d.lower()): d for d in wx}
    rows = []
    for r in panel.itertuples():
        dkey = slug.get(re.sub(r"[^a-z]", "", str(r.district).lower()))
        if dkey is None:
            continue
        idx = [(r.year + off, mo) for off, mo in WINDOWS[r.crop]]
        w = wx[dkey].reindex(idx)
        if w["T2M"].isna().all():
            continue
        f = {"tmax": w.T2M_MAX.mean(), "tmin": w.T2M_MIN.mean(), "tmean": w.T2M.mean(),
             "rh": w.RH2M.mean(), "solar": w.ALLSKY_SFC_SW_DWN.mean(), "rain": w.rain_mm.sum(min_count=1)}
        f["dtr"] = f["tmax"] - f["tmin"]
        for name, part in zip(("early", "mid", "late"), np.array_split(np.arange(len(idx)), 3)):
            f[f"tmean_{name}"] = w.T2M.iloc[part].mean()
            f[f"rain_{name}"] = w.rain_mm.iloc[part].sum(min_count=1)
        rows.append({"district": r.district, "year": r.year, "crop": r.crop,
                     "season": r.season, "yield_t_ha": r.yield_t_ha, **f})
    return pd.DataFrame(rows).sort_values(["district", "crop", "year"]).reset_index(drop=True)


def make_lgb():
    return lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31,
                             min_child_samples=20, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)


def make_ridge(num):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["district", "crop"]),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num)])
    return Pipeline([("pre", pre), ("reg", RidgeCV(alphas=np.logspace(-2, 3, 12)))])


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ok = ~pd.isna(p) & ~pd.isna(y)
    y, p = y[ok], p[ok]
    return {"n": len(y), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p)),
            "MAPE": float(100 * np.mean(np.abs((y - p) / y))), "Bias": float(np.mean(y - p))}


def categorical_frames(tr, te, cols, cats):
    a, b = tr[cols].copy(), te[cols].copy()
    for c in cats:
        a[c] = pd.Categorical(a[c].astype(str), categories=cats[c])
        b[c] = pd.Categorical(b[c].astype(str), categories=cats[c])
    return a, b


def dataset_audit(panel, field_clean, veg_clean, weather_missing, eval_rows):
    fraw = pd.read_csv("data/bangladesh_crop_climate_dataset_v1.0/data/crops_district.csv")
    vraw = pd.read_csv("data/BBS_vegetables_2014_2024.csv")
    raw = len(fraw) + len(vraw)
    clean = len(panel)
    dups = int(fraw.duplicated(["district", "year", "crop"]).sum() + vraw.duplicated(["District", "Year", "Crop"]).sum())
    miss = int(fraw.isna().sum().sum() + vraw.isna().sum().sum())
    bad = int(((fraw["area_ha"] <= 0) | (fraw["production"] <= 0)).sum()
              + ((vraw["Area (Acres)"] <= 0) | (vraw["Production (M.Ton)"] <= 0)).sum())
    stats = []
    for crop, d in panel.groupby("crop"):
        yrs = d["year"].nunique()
        med = d.groupby("year")["yield_t_ha"].median()
        lr = linregress(med.index.values, med.values)
        stats.append({
            "crop": crop, "season": SEASON[crop], "n": len(d),
            "districts": d["district"].nunique(), "year0": int(d.year.min()), "year1": int(d.year.max()),
            "years": yrs, "grid_coverage": len(d) / (64 * yrs),
            "mean": d.yield_t_ha.mean(), "median": d.yield_t_ha.median(),
            "cv": 100 * d.yield_t_ha.std() / d.yield_t_ha.mean(),
            "min": d.yield_t_ha.min(), "max": d.yield_t_ha.max(),
            "trend": lr.slope, "trend_r2": lr.rvalue ** 2,
            "trend_pct_decade": 100 * lr.slope * 10 / d.yield_t_ha.mean(),
        })
    stats = pd.DataFrame(stats).set_index("crop").reindex(ORDER).reset_index()
    expected = sum(64 * d["year"].nunique() for _, d in panel.groupby("crop"))
    audit = {
        "raw_rows": raw, "clean_rows": clean, "removed": raw - clean,
        "removed_pct": 100 * (raw - clean) / raw,
        "field_raw": len(fraw), "field_clean": len(field_clean),
        "veg_raw": len(vraw), "veg_clean": len(veg_clean),
        "duplicates": dups, "missing_values": miss, "nonpositive": bad,
        "weather_missing": weather_missing, "eval_rows": eval_rows,
        "grid_coverage": clean / expected, "median_cv": float(stats.cv.median()),
        "districts": int(panel.district.nunique()), "crops": int(panel.crop.nunique()),
        "year0": int(panel.year.min()), "year1": int(panel.year.max()),
    }
    return audit, stats


def fig_data_overview(panel, stats):
    mat = panel.pivot_table(index="crop", columns="year", values="yield_t_ha",
                            aggfunc="count").reindex(ORDER).fillna(0)
    years = sorted(panel.year.unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    im = ax.imshow(mat[years].values, aspect="auto", cmap="YlGn", vmin=0, vmax=64, interpolation="nearest")
    ax.set_xticks(range(0, len(years), 2))
    ax.set_xticklabels(years[::2], rotation=90, fontsize=7)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER, fontsize=8)
    ax.axhline(4.5, color="white", lw=2)
    if 2014 in years:
        ax.axvline(years.index(2014) - 0.5, color=RED, ls="--", lw=1.2)
        ax.text(years.index(2014) + 0.2, -0.9, "vegetables from 2014", color=RED, fontsize=7)
    ax.set_title("(a) Observations per crop and year")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cb.set_label("rows", fontsize=7)

    ax = axes[1]
    data = [panel.loc[panel.crop == c, "yield_t_ha"].values for c in ORDER]
    bp = ax.boxplot(data, patch_artist=True, widths=0.65, showfliers=False,
                    medianprops=dict(color="#222", lw=1))
    for patch, c in zip(bp["boxes"], ORDER):
        patch.set_facecolor(COL[SEASON[c]])
        patch.set_alpha(0.65)
    ax.set_yscale("log")
    ax.set_xticks(range(1, len(ORDER) + 1))
    ax.set_xticklabels(ORDER, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Yield (t/ha, log scale)")
    ax.set_title("(b) Yield distribution by crop")
    ax.yaxis.set_major_locator(MaxNLocator(6))
    handles = [Patch(facecolor=COL[s], alpha=0.65, label=s) for s in ["Kharif 1", "Kharif 2", "Rabi"]]
    ax.legend(handles=handles, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_data_overview.png"), bbox_inches="tight")
    plt.close(fig)


def fig_yield_trends(panel):
    fig, axes = plt.subplots(4, 4, figsize=(13, 8.2))
    for ax, crop in zip(axes.flat, ORDER):
        d = panel[panel.crop == crop].groupby("year").yield_t_ha.median()
        lr = linregress(d.index.values, d.values)
        ax.plot(d.index, d.values, "o-", color=COL[SEASON[crop]], ms=3, lw=1.6)
        ax.plot(d.index, lr.intercept + lr.slope * d.index, "--", color="#333", lw=1)
        ax.set_title(f"{crop}  ({lr.slope:+.2f} t/ha/yr, $R^2$={lr.rvalue ** 2:.2f})", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(ORDER):]:
        ax.axis("off")
    fig.supylabel("Median yield (t/ha)", fontsize=9)
    fig.suptitle("National median yield by crop; dashed line is the OLS trend", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_yield_trends.png"), bbox_inches="tight")
    plt.close(fig)


def fig_economics(panel):
    pc = pd.read_csv("outputs/prices_costs.csv").set_index("crop")
    med = panel.groupby("crop").yield_t_ha.median()
    e = pd.DataFrame({"price": pc.price_tk_per_kg, "cost": pc.cost_tk_per_ha, "yield": med})
    e["revenue"] = 1000 * e["yield"] * e["price"]
    e["profit"] = e["revenue"] - e["cost"]
    e["bcr"] = e["revenue"] / e["cost"]
    e = e.reindex(ORDER).sort_values("profit", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)
    colors = [COL[SEASON[c]] for c in e.index]
    panels = [("price", "(a) Producer price (Tk/kg)", "{:.1f}"),
              ("cost", "(b) Cost (thousand Tk/ha)", "{:.0f}"),
              ("profit", "(c) Profit at median yield (thousand Tk/ha)", "{:.0f}")]
    for ax, (col, title, fmt) in zip(axes, panels):
        vals = e[col] / (1000 if col != "price" else 1)
        ax.barh(e.index, vals, color=colors, alpha=0.88)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Tk/kg" if col == "price" else "thousand Tk/ha")
        vmax = vals.max()
        for i, (v, b) in enumerate(zip(vals, e["bcr"])):
            txt = fmt.format(v) + (f"  BCR {b:.1f}" if col == "profit" else "")
            ax.text(v + vmax * 0.015, i, txt, va="center", fontsize=7)
        ax.set_xlim(0, vmax * 1.32 if col == "profit" else vmax * 1.18)
    handles = [Patch(facecolor=COL[s], label=s) for s in ["Kharif 1", "Kharif 2", "Rabi"]]
    axes[0].legend(handles=handles, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_economics.png"), bbox_inches="tight")
    plt.close(fig)


def fig_model_errors(overall, by_crop, importance):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.25, 1.05]})
    show = ["Naive district-crop mean", "LightGBM, weather + year", "LightGBM, year only",
            "Ridge, weather + year + lags"]
    short = ["Naive", "LGBM\nweather+year", "LGBM\nyear only", "Ridge\n+lags"]
    d = overall.set_index("model").loc[show]
    x = np.arange(len(show))
    w = 0.38
    ax = axes[0]
    ax.bar(x - w / 2, d.RMSE, w, color=FOREST, label="RMSE")
    ax.bar(x + w / 2, d.MAE, w, color=GOLD, label="MAE")
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(x[i], max(r.RMSE, r.MAE) + 0.12, f"$R^2$={r.R2:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7)
    ax.set_ylabel("Error (t/ha)")
    ax.set_title("(a) Model comparison")
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[1]
    c = by_crop.sort_values("RMSE")
    ax.barh(c.crop, c.RMSE, color=[COL[SEASON[x]] for x in c.crop], alpha=0.88)
    for i, (_, r) in enumerate(c.iterrows()):
        ax.text(r.RMSE + 0.08, i, f"{r.RMSE:.2f} ({r.MAPE:.0f}%)", va="center", fontsize=7)
    ax.set_xlabel("RMSE (t/ha), MAPE in parentheses")
    ax.set_title("(b) Per-crop error")
    ax.set_xlim(0, c.RMSE.max() * 1.32)

    ax = axes[2]
    imp = importance.sort_values("gain", ascending=False).head(12).iloc[::-1]
    color = [GOLD if f == "year" else TEAL if f in ("district", "crop") else LEAF for f in imp.feature]
    ax.barh(imp.feature, imp.gain * 100, color=color, alpha=0.9)
    ax.set_xlabel("Gain (% of total)")
    ax.set_title("(c) Feature importance")
    handles = [Patch(facecolor=TEAL, label="district/crop"), Patch(facecolor=GOLD, label="year"),
               Patch(facecolor=LEAF, label="weather")]
    ax.legend(handles=handles, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_model_errors.png"), bbox_inches="tight")
    plt.close(fig)


def fig_error_diagnostics(test, by_year):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    ax = axes[0]
    for s in ["Kharif 1", "Kharif 2", "Rabi"]:
        d = test[test.season == s]
        ax.scatter(d.yield_t_ha, d["pred"], s=6, alpha=0.32, color=COL[s], label=s, edgecolors="none")
    lim = [0.4, 45]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual yield (t/ha)")
    ax.set_ylabel("Predicted yield (t/ha)")
    ax.set_title("(a) Predicted vs actual")
    ax.legend(fontsize=7, loc="upper left", markerscale=2)
    r = scores(test.yield_t_ha, test["pred"])
    ax.text(0.97, 0.04, f"RMSE {r['RMSE']:.2f}\nn={r['n']}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.8))

    ax = axes[1]
    ax.hist(test.resid, bins=70, color=FOREST, alpha=0.75)
    ax.axvline(0, color="k", lw=1)
    ax.axvline(test.resid.mean(), color=RED, ls="--", lw=1.2,
               label=f"bias {test.resid.mean():+.2f} t/ha")
    ax.set_xlim(-8, 8)
    ax.set_xlabel("Residual, actual $-$ predicted (t/ha)")
    ax.set_ylabel("Observations")
    ax.set_title("(b) Residual distribution")
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[2]
    y = by_year.sort_values("year")
    ax.plot(y.year, y.RMSE, "o-", color=FOREST, lw=1.8, label="RMSE")
    ax.plot(y.year, y.Bias, "s--", color=GOLD, lw=1.8, label="Bias")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Test year")
    ax.set_ylabel("t/ha")
    ax.set_title("(c) Error by year")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_error_diagnostics.png"), bbox_inches="tight")
    plt.close(fig)


def fig_pipeline():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, color, fs=7.4):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                           fc=color, ec="white", lw=1.4, alpha=0.92)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.20, title, ha="center", va="top",
                fontsize=fs + 0.8, fontweight="bold", color="white")
        ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top",
                fontsize=fs, color="white", linespacing=1.35)

    def arrow(x, y, dx, dy):
        ax.add_patch(FancyArrowPatch((x, y), (x + dx, y + dy), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.4, color="#555"))

    box(0.15, 3.9, 2.55, 1.75, "Data",
        "Crop-climate panel (5 crops)\nBBS vegetables (8 crops)\nNASA POWER weather\nFAOSTAT prices + BBS costs", FOREST)
    box(3.05, 3.9, 2.55, 1.75, "Harmonise",
        "District-name alias map\nJute bales -> tonnes\n0.5-99.5% yield envelope\n96.5% grid coverage", TEAL)
    box(5.95, 3.9, 2.55, 1.75, "Features",
        "13 seasonal weather means\nEarly / mid / late windows\nDistrict + crop categorical\nPrior-year district-crop mean", LEAF)
    box(8.85, 3.9, 3.0, 1.75, "Models",
        "LightGBM, detrended log yield\nPrice-weighted rows\nNaive district-crop mean\nConvex 50/50 blend", GOLD)

    box(8.85, 1.55, 3.0, 1.55, "Profit layer",
        "pi = 1000*y*p - c\nBCR and profit per month\nTier-2 low-confidence screen\n2026 climate scenario", "#7a4a1f")
    box(4.65, 1.55, 3.75, 1.55, "Decision analysis",
        "Forecast-skill blend w in [0,1]\nRegret in Tk/ha on 2018-2025\n10-year rank-robustness replay\nTop-1 / top-3 hit rates", RED)
    box(0.15, 1.55, 4.05, 1.55, "Output",
        "192 district-season recommendations\n64 districts x 3 seasons x 13 crops\nRobust alternative per row\nStatic dashboard", FOREST)

    box(0.15, 0.15, 11.7, 0.95, "", 
        "Validation: walk-forward 2018-2025   |   10-year rank-robustness replay   |   paired bootstrap   |   RMSE / MAE / MAPE / bias / coverage",
        "#333333", fs=7.6)

    arrow(2.70, 4.78, 0.35, 0); arrow(5.60, 4.78, 0.35, 0); arrow(8.50, 4.78, 0.35, 0)
    arrow(10.35, 3.90, 0, -0.80); arrow(8.85, 2.33, -0.45, 0); arrow(4.65, 2.33, -0.45, 0)
    arrow(2.2, 2.33, 0, -0.43)

    ax.text(6, 5.95, "From district data to a profit-ranked, uncertainty-aware recommendation",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1e4b38")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_pipeline.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_skill():
    d = pd.read_csv("outputs/skill_value_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.plot(d.weight_model, d.regret_tk_ha / 1000, "o-", color=FOREST, lw=2)
    i = d.regret_tk_ha.idxmin()
    ax.scatter(d.weight_model[i], d.regret_tk_ha[i] / 1000, s=60, color=GOLD, zorder=5)
    ax.annotate(f"w={d.weight_model[i]:.2f}\n{d.regret_tk_ha[i]:,.0f} Tk/ha",
                (d.weight_model[i], d.regret_tk_ha[i] / 1000), textcoords="offset points",
                xytext=(10, 12), fontsize=7)
    ax.axvline(0.5, color="#999", ls="--", lw=1)
    ax.set_xlabel("Weight on ML forecast, w")
    ax.set_ylabel("Mean regret (thousand Tk/ha)")
    ax.set_title("(a) Decision cost of forecast error")

    ax = axes[1]
    ax.plot(d.weight_model, d.top1_hit, "o-", color=GOLD, lw=2, label="Top-1 hit")
    ax.plot(d.weight_model, d.captured_yield, "s-", color=TEAL, lw=2, label="Captured yield")
    ax.axvline(0.5, color="#999", ls="--", lw=1)
    ax.set_xlabel("Weight on ML forecast, w")
    ax.set_ylabel("Score")
    ax.set_ylim(0.62, 0.88)
    ax.set_title("(b) Ranking quality")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "skill_curve.png"), bbox_inches="tight")
    plt.close(fig)


def fig_backtest():
    d = pd.read_csv("outputs/backtest_by_season.csv")
    seasons = ["Kharif 1", "Rabi"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(seasons))
    w = 0.35
    for ax, metric, title, scale in [
            (axes[0], "top1_hit", "(a) Top-1 hit rate", 1),
            (axes[1], "regret_tk_ha", "(b) Regret (thousand Tk/ha, log scale)", 1000)]:
        for j, (m, color, lab) in enumerate([("LightGBM", FOREST, "LightGBM"),
                                            ("naive mean", GOLD, "Naive mean")]):
            vals = [d[(d.season == s) & (d.model == m)][metric].iloc[0] / scale for s in seasons]
            bars = ax.bar(x + (j - 0.5) * w, vals, w, color=color, label=lab, alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v * (1.03 if scale == 1 else 1.12),
                        f"{v:.2f}" if scale == 1 else f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(seasons)
        ax.set_title(title)
        if scale != 1:
            ax.set_yscale("log")
            ax.set_ylim(1, 120)
        else:
            ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, loc="lower right" if scale == 1 else "lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_backtest.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    panel, nf, nv = load_panel()
    data = add_weather(panel)
    data["lag1"] = data.groupby(["district", "crop"])["yield_t_ha"].shift(1)
    data["roll3"] = data.groupby(["district", "crop"])["yield_t_ha"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    eval_data = data.dropna(subset=["yield_t_ha", "lag1", "roll3"]).copy()

    audit, crop_stats = dataset_audit(panel, panel[panel.crop.isin(FIELD)],
                                      panel[~panel.crop.isin(FIELD)], len(panel) - len(data), len(eval_data))
    print("\n=== DATASET AUDIT ===")
    for k, v in audit.items():
        print(f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}")
    print("\n=== CROP STATS ===")
    print(crop_stats.round(3).to_string(index=False))

    train = eval_data[eval_data.year < 2018].copy()
    test = eval_data[eval_data.year >= 2018].copy()
    print(f"\neval rows={len(eval_data)} train={len(train)} test={len(test)}")

    def naive_predict(tr, te):
        m = tr.groupby(["district", "crop"])["yield_t_ha"].mean()
        c = tr.groupby("crop")["yield_t_ha"].mean()
        return np.array([m.get((d, k), c.get(k, np.nan)) for d, k in zip(te.district, te.crop)])

    preds = {"Naive district-crop mean": naive_predict(train, test)}
    cats = {c: sorted(data[c].astype(str).unique()) for c in ["district", "crop"]}
    deployed = None
    for name, num in (("LightGBM, weather + year", WEATHER_FEATS + ["year"]),
                      ("LightGBM, year only", ["year"])):
        X = ["district", "crop"] + num
        Xtr, Xte = categorical_frames(train, test, X, cats)
        g = make_lgb().fit(Xtr, train.yield_t_ha)
        preds[name] = g.predict(Xte)
        if name == "LightGBM, weather + year":
            deployed = g
            importance = pd.DataFrame({"feature": g.feature_name_,
                                       "gain": g.booster_.feature_importance(importance_type="gain")})
            importance["gain"] = importance["gain"] / importance["gain"].sum()
    for name, num in (("Ridge, weather + year", WEATHER_FEATS + ["year"]),
                      ("Ridge, weather + year + lags", WEATHER_FEATS + ["year", "lag1", "roll3"])):
        X = ["district", "crop"] + num
        tr = train.dropna(subset=num)
        te = test.dropna(subset=num)
        r = make_ridge(num).fit(tr[X], tr.yield_t_ha)
        preds[name] = pd.Series(r.predict(te[X]), index=te.index).reindex(test.index).values

    overall = pd.DataFrame([{"model": k, **scores(test.yield_t_ha, v)} for k, v in preds.items()])
    print("\n=== OVERALL ===")
    print(overall.round(3).to_string(index=False))

    test = test.copy()
    test["pred"] = preds["LightGBM, weather + year"]
    test["naive"] = preds["Naive district-crop mean"]
    test["resid"] = test.yield_t_ha - test.pred
    test["ape"] = (test.resid.abs() / test.yield_t_ha) * 100

    by = {}
    for key in ["crop", "season", "year"]:
        rows = []
        for name, d in test.groupby(key):
            rows.append({key: name, **scores(d.yield_t_ha, d.pred)})
        by[key] = pd.DataFrame(rows)
        print(f"\n=== BY {key.upper()} ===")
        print(by[key].round(3).to_string(index=False))

    # unseen-district skill
    print("\n=== GROUPKFOLD BY DISTRICT ===")
    gkf = GroupKFold(n_splits=5)
    gk = []
    for name, num in (("LightGBM, weather + year", WEATHER_FEATS + ["year"]),
                      ("LightGBM, year only", ["year"])):
        X = ["district", "crop"] + num
        pred = np.full(len(eval_data), np.nan)
        for tr, te in gkf.split(eval_data, groups=eval_data.district):
            Xtr, Xte = categorical_frames(eval_data.iloc[tr], eval_data.iloc[te], X, cats)
            g = make_lgb().fit(Xtr, eval_data.iloc[tr].yield_t_ha)
            pred[te] = g.predict(Xte)
        s = scores(eval_data.yield_t_ha, pred)
        gk.append({"model": name, **s})
        print(name, {k: round(v, 3) for k, v in s.items()})

    r = scores(test.yield_t_ha, test.pred)
    print("\n=== RESIDUAL / COVERAGE ===")
    print({k: round(v, 3) for k, v in r.items()})
    print("within 10%", round((test.ape <= 10).mean(), 3),
          "within 25%", round((test.ape <= 25).mean(), 3))

    key = {
        "audit": audit,
        "crop_stats": crop_stats.round(6).to_dict(orient="records"),
        "overall": overall.round(6).to_dict(orient="records"),
        "by_crop": by["crop"].round(6).to_dict(orient="records"),
        "by_season": by["season"].round(6).to_dict(orient="records"),
        "by_year": by["year"].round(6).to_dict(orient="records"),
        "groupkfold": pd.DataFrame(gk).round(6).to_dict(orient="records"),
        "within10": float((test.ape <= 10).mean()), "within25": float((test.ape <= 25).mean()),
        "importance": importance.sort_values("gain", ascending=False).head(15).round(6).to_dict(orient="records"),
        "top_features": importance.sort_values("gain", ascending=False).head(8).feature.tolist(),
    }
    with open(os.path.join(HERE, "report_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(key, fh, indent=2)

    fig_pipeline()
    fig_data_overview(panel, crop_stats)
    fig_yield_trends(panel)
    fig_economics(panel)
    fig_model_errors(overall, by["crop"], importance)
    fig_error_diagnostics(test, by["year"])
    fig_skill()
    fig_backtest()
    print("\nwrote figures + report_metrics.json")


if __name__ == "__main__":
    main()
