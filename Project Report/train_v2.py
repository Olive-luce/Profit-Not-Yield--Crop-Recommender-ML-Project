"""Train and evaluate the revised yield model (v2).

Fixes two problems in the original training setup:
  1. tree models cannot extrapolate `year`, so a fixed 2018 split clamps every
     later test year to 2017;
  2. pooled squared error is dominated by high-yield crops even though the
     product is a within-district-season ranking.

v2 predicts log yield detrended by a per-crop log-linear trend, adds the
prior-year district-crop mean as a feature, drops `year` from the tree, and
optionally weights rows by producer price. Evaluation is walk-forward with
ranking and regret metrics. Also writes a 2026 Tier-1 ranking to outputs_v2/.

Run:  python "Project Report/train_v2.py"
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(ROOT)

spec = importlib.util.spec_from_file_location("analysis_mod", HERE / "analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

WEATHER = A.WEATHER_FEATS
CROPS = A.CROPS
SEASON = A.SEASON
TEST_YEARS = list(range(2018, 2026))
COORDS = {
    "Barguna": (22.15, 90.12), "Barishal": (22.70, 90.37), "Bhola": (22.69, 90.65),
    "Jhalokati": (22.64, 90.20), "Patuakhali": (22.36, 90.33), "Pirojpur": (22.58, 89.97),
    "Bandarban": (22.20, 92.22), "Brahmanbaria": (23.96, 91.11), "Chandpur": (23.23, 90.65),
    "Chattogram": (22.34, 91.83), "Cumilla": (23.46, 91.18), "Cox's Bazar": (21.45, 91.98),
    "Feni": (23.02, 91.40), "Khagrachhari": (23.12, 91.98), "Lakshmipur": (22.94, 90.84),
    "Noakhali": (22.87, 91.10), "Rangamati": (22.65, 92.17), "Dhaka": (23.81, 90.41),
    "Faridpur": (23.60, 89.84), "Gazipur": (24.00, 90.42), "Gopalganj": (23.01, 89.83),
    "Kishoreganj": (24.43, 90.78), "Madaripur": (23.17, 90.20), "Manikganj": (23.86, 90.00),
    "Munshiganj": (23.55, 90.53), "Narayanganj": (23.63, 90.50), "Narsingdi": (23.92, 90.72),
    "Rajbari": (23.76, 89.64), "Shariatpur": (23.24, 90.43), "Tangail": (24.25, 89.92),
    "Bagerhat": (22.65, 89.79), "Chuadanga": (23.64, 88.85), "Jashore": (23.17, 89.21),
    "Jhenaidah": (23.54, 89.17), "Khulna": (22.82, 89.55), "Kushtia": (23.90, 89.12),
    "Magura": (23.49, 89.42), "Meherpur": (23.76, 88.63), "Narail": (23.17, 89.50),
    "Satkhira": (22.72, 89.07), "Jamalpur": (24.92, 89.94), "Mymensingh": (24.75, 90.41),
    "Netrokona": (24.87, 90.73), "Sherpur": (25.02, 90.02), "Bogura": (24.85, 89.37),
    "Joypurhat": (25.10, 89.02), "Naogaon": (24.80, 88.94), "Natore": (24.42, 89.00),
    "Chapai Nawabganj": (24.60, 88.28), "Pabna": (24.00, 89.25), "Rajshahi": (24.37, 88.60),
    "Sirajganj": (24.45, 89.70), "Dinajpur": (25.63, 88.64), "Gaibandha": (25.33, 89.53),
    "Kurigram": (25.81, 89.65), "Lalmonirhat": (25.99, 89.45), "Nilphamari": (25.93, 88.86),
    "Panchagarh": (26.34, 88.55), "Rangpur": (25.75, 89.25), "Thakurgaon": (26.03, 88.47),
    "Habiganj": (24.38, 91.42), "Moulvibazar": (24.48, 91.77), "Sunamganj": (25.07, 91.40),
    "Sylhet": (24.90, 91.87),
}
DURATION = {"aman": 5, "aus": 5, "beans": 6, "boro": 6, "cabbage": 6,
            "cauliflower": 6, "garlic": 5, "jute": 7, "laushak": 6,
            "onion": 7, "potato": 5, "radish": 6, "tomato": 6}
# walk-forward optimum of the revised-model / naive blend (see blend table)
BLEND_W = 0.5

pc = pd.read_csv("outputs/prices_costs.csv").set_index("crop")
PRICE = pc["price_tk_per_kg"].to_dict()
COST = pc["cost_tk_per_ha"].to_dict()


def build_data():
    panel, nf, nv = A.load_panel()
    data = A.add_weather(panel)
    data = data.sort_values(["district", "crop", "year"]).reset_index(drop=True)
    data["log_yield"] = np.log(data["yield_t_ha"].where(data["yield_t_ha"] > 0))

    # expanding mean of prior years only, per district-crop
    data["hist_mean"] = data.groupby(["district", "crop"])["yield_t_ha"].transform(
        lambda s: s.shift(1).expanding().mean())
    # fallback: national crop mean over prior years
    cy = data.groupby(["crop", "year"], as_index=False)["yield_t_ha"].mean()
    cy = cy.sort_values(["crop", "year"])
    cy["crop_hist_mean"] = cy.groupby("crop")["yield_t_ha"].transform(
        lambda s: s.shift(1).expanding().mean())
    data = data.merge(cy[["crop", "year", "crop_hist_mean"]], on=["crop", "year"], how="left")
    data["hist_mean"] = data["hist_mean"].fillna(data["crop_hist_mean"])
    data["log_hist"] = np.log(data["hist_mean"].where(data["hist_mean"] > 0))
    data["price"] = data["crop"].map(PRICE)
    data["cost"] = data["crop"].map(COST)

    eval_data = data.dropna(subset=["log_yield", "log_hist", "price", "cost"]).copy()
    return data, eval_data, (nf, nv)


def make_v2():
    return lgb.LGBMRegressor(
        n_estimators=600, learning_rate=0.025, num_leaves=15,
        min_child_samples=30, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=2.0, random_state=SEED, verbose=-1)


def categories(data):
    return {c: sorted(data[c].astype(str).unique()) for c in ["district", "crop"]}


def frame(df, cols, cats):
    x = df[cols].copy()
    for c in ["district", "crop"]:
        x[c] = pd.Categorical(x[c].astype(str), categories=cats[c])
    return x


def fit_trends(train):
    trends = {}
    for crop, d in train.groupby("crop"):
        d = d.dropna(subset=["log_yield"])
        if d["year"].nunique() >= 3:
            slope, intercept = np.polyfit(d["year"], d["log_yield"], 1)
        else:
            slope, intercept = 0.0, float(d["log_yield"].mean())
        trends[crop] = (float(intercept), float(slope))
    return trends


def add_trend(df, trends):
    return np.array([trends[c][0] + trends[c][1] * y
                     for c, y in zip(df["crop"], df["year"])])


def fit_current(train, cats):
    cols = ["district", "crop"] + WEATHER + ["year"]
    model = A.make_lgb().fit(frame(train, cols, cats), train["yield_t_ha"])
    return model, cols


def fit_v2(train, cats, trends, weighted):
    tr = train.copy()
    tr["target"] = tr["log_yield"].values - add_trend(tr, trends)
    cols = ["district", "crop", "log_hist"] + WEATHER
    w = None
    if weighted:
        w = tr["price"].values / np.mean(tr["price"].values)
    model = make_v2().fit(frame(tr, cols, cats), tr["target"], sample_weight=w)
    return model, cols


def predict_v2(model, cols, cats, df, trends):
    ly = add_trend(df, trends) + model.predict(frame(df, cols, cats))
    return np.clip(np.exp(ly), 0.1, 60.0)


def naive_predict(train, test):
    m = train.groupby(["district", "crop"])["yield_t_ha"].mean()
    c = train.groupby("crop")["yield_t_ha"].mean()
    return np.array([m.get((d, k), c.get(k, np.nan))
                     for d, k in zip(test["district"], test["crop"])])


def scores(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    return {"n": int(len(y)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p)),
            "MAPE": float(100 * np.mean(np.abs((y - p) / y))),
            "Bias": float(np.mean(y - p))}


def group_metrics(df, models):
    rows = []
    for (district, season, year), g in df.groupby(["district", "season", "year"]):
        if len(g) < 2:
            continue
        actual = 1000 * g["yield_t_ha"].values * g["price"].values - g["cost"].values
        best = actual.max()
        best_idx = actual.argmax()
        for model in models:
            pred = 1000 * g[model].values * g["price"].values - g["cost"].values
            idx = int(pred.argmax())
            rho = np.nan
            if len(g) >= 3 and np.std(pred) > 0 and np.std(actual) > 0:
                rho = float(spearmanr(actual, pred).statistic)
            rows.append({"group": f"{district}|{season}|{year}", "district": district,
                         "season": season, "year": int(year), "model": model,
                         "top1": int(idx == best_idx),
                         "top3": int(best_idx in np.argsort(-pred)[:3]),
                         "regret": float(best - actual[idx]), "spearman": rho})
    return pd.DataFrame(rows)


def paired_bootstrap(groups, a, b, col, n=2000):
    x = groups[groups.model == a].set_index("group")[col]
    y = groups[groups.model == b].set_index("group")[col]
    diff = (x - y).dropna().values
    if len(diff) == 0:
        return None
    rng = np.random.default_rng(SEED)
    boot = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(n)])
    return {"mean": float(diff.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def check_history(data):
    """One row must not use its own or future yields."""
    row = data.dropna(subset=["hist_mean"]).sample(1, random_state=SEED).iloc[0]
    prior = data[(data.district == row.district) & (data.crop == row.crop)
                 & (data.year < row.year)]["yield_t_ha"]
    expected = prior.mean() if len(prior) else data[(data.crop == row.crop)
                                                    & (data.year < row.year)]["yield_t_ha"].mean()
    assert abs(row.hist_mean - expected) < 1e-6, (row.hist_mean, expected)


def scenario_weather(data, years):
    districts = sorted(data["district"].unique())
    combos = pd.MultiIndex.from_product([districts, CROPS],
                                        names=["district", "crop"]).to_frame(index=False)
    frames = []
    for year in years:
        d = combos.copy()
        d["year"] = year
        d["yield_t_ha"] = np.nan
        d["season"] = d["crop"].map(SEASON)
        frames.append(d)
    wx = A.add_weather(pd.concat(frames, ignore_index=True))
    cols = [c for c in WEATHER if c in wx.columns]
    return wx[["district", "crop", "season", "year"] + cols]


def hist_means(data):
    last = data[data["year"] <= 2025]
    hist = last.groupby(["district", "crop"])["yield_t_ha"].mean()
    crop_mean = last.groupby("crop")["yield_t_ha"].mean()
    return hist, crop_mean


def attach_hist(df, hist, crop_mean):
    df = df.copy()
    df["hist_mean"] = [hist.get((d, c), crop_mean[c])
                       for d, c in zip(df["district"], df["crop"])]
    df["log_hist"] = np.log(df["hist_mean"].where(df["hist_mean"] > 0))
    df["price"] = df["crop"].map(PRICE)
    df["cost"] = df["crop"].map(COST)
    return df


def fit_final(eval_data, cats):
    trends = fit_trends(eval_data)
    model, cols = fit_v2(eval_data, cats, trends, weighted=True)
    return model, cols, trends


def add_profit(df, model, cols, cats, trends):
    df = df.copy()
    df["yield_t_ha"] = predict_v2(model, cols, cats, df, trends)
    df["naive_yield"] = df["hist_mean"]
    df["blend_yield"] = BLEND_W * df["yield_t_ha"] + (1 - BLEND_W) * df["naive_yield"]
    for prefix in ["yield_t_ha", "blend_yield"]:
        df[f"profit_{prefix}"] = 1000 * df[prefix] * df["price"] - df["cost"]
    df["profit_tk_ha"] = df["profit_blend_yield"]
    df["benefit_cost_ratio"] = (1000 * df["blend_yield"] * df["price"]) / df["cost"]
    df["profit_per_month"] = df["profit_tk_ha"] / df["crop"].map(DURATION)
    df["rank"] = df.groupby(["district", "season"])["profit_tk_ha"].rank(
        ascending=False, method="first").astype(int)
    return df


def build_2026(data, eval_data, cats):
    hist, crop_mean = hist_means(data)
    wx = scenario_weather(data, range(2016, 2026))
    cols = [c for c in WEATHER if c in wx.columns]
    wx = wx.groupby(["district", "crop"], as_index=False)[cols].mean()
    sc = attach_hist(wx, hist, crop_mean)
    sc["season"] = sc["crop"].map(SEASON)
    sc["year"] = 2026
    model, cols, trends = fit_final(eval_data, cats)
    return add_profit(sc, model, cols, cats, trends)


def robustness(data, eval_data, cats, best):
    """Replay 2016-2025 weather through the deployed blend and count win rates."""
    hist, crop_mean = hist_means(data)
    wx = scenario_weather(data, range(2016, 2026))
    wx = attach_hist(wx, hist, crop_mean)
    model, cols, trends = fit_final(eval_data, cats)
    wx = add_profit(wx, model, cols, cats, trends)
    # re-rank within each district-season-year (add_profit ranks the pooled frame)
    wx["win"] = wx.groupby(["district", "season", "year"])["profit_tk_ha"].transform(
        lambda s: (s == s.max()).astype(float))
    per = wx.groupby(["district", "season", "crop"]).agg(
        win_rate=("win", "mean"), profit_p10=("profit_tk_ha", lambda s: s.quantile(0.1)),
        profit_worst=("profit_tk_ha", "min")).reset_index()

    rec = best[["district", "season", "crop"]].rename(columns={"crop": "recommended"})
    chosen = rec.merge(per, left_on=["district", "season", "recommended"],
                       right_on=["district", "season", "crop"], how="left")
    chosen = chosen.drop(columns=["crop"])
    chosen = chosen.rename(columns={"win_rate": "recommended_win_rate",
                                    "profit_p10": "recommended_p10",
                                    "profit_worst": "recommended_worst"})
    robust = per.loc[per.groupby(["district", "season"])["win_rate"].idxmax()]
    robust = robust.rename(columns={"crop": "robust_crop", "win_rate": "robust_win_rate",
                                    "profit_p10": "robust_p10", "profit_worst": "robust_worst"})
    out = chosen.merge(robust, on=["district", "season"], how="left")
    out["same_as_robust"] = out["recommended"] == out["robust_crop"]
    return out, per


def fig_compare(by_year, groups, blend):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    models = ["naive", "current_fixed", "current", "v2"]
    labels = {"naive": "Naive mean", "current_fixed": "Original, fixed split",
              "current": "Original, walk-forward", "v2": "Revised v2"}
    colors = {"naive": A.GOLD, "current_fixed": "#999999", "current": A.TEAL, "v2": A.FOREST}
    for ax, metric, title, scale in [
            (axes[0], "RMSE", "(a) Yield error by test year", 1),
            (axes[1], "top1", "(b) Top-1 hit rate", 1),
            (axes[2], "regret", "(c) Mean regret (thousand Tk/ha)", 1000)]:
        if metric in ("top1", "regret"):
            d = groups.groupby(["model", "year"])[metric].mean().reset_index()
        else:
            d = by_year
        for m in models:
            s = d[d.model == m].sort_values("year")
            ax.plot(s.year, s[metric] / scale, "o-", lw=1.8, ms=4,
                    color=colors[m], label=labels[m])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Test year")
        if metric == "top1":
            ax.set_ylim(0, 1)
        ax.legend(fontsize=7, loc="best")

    ax = axes[3]
    ax.plot(blend.weight, blend.regret / 1000, "o-", color=A.FOREST, lw=2)
    i = blend.regret.idxmin()
    ax.scatter(blend.weight[i], blend.regret[i] / 1000, s=55, color=A.GOLD, zorder=5)
    ax.annotate(f"w={blend.weight[i]:.2f}", (blend.weight[i], blend.regret[i] / 1000),
                textcoords="offset points", xytext=(8, 8), fontsize=7)
    ax.set_xlabel("Weight on revised model, w")
    ax.set_ylabel("Mean regret (thousand Tk/ha)")
    ax.set_title("(d) Revised-model blend", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_v2_walkforward.png", bbox_inches="tight")
    plt.close(fig)


def fig_model(overall, by_crop, importance, coverage):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    labels = {"naive": "Naive", "current_fixed": "Fixed split",
              "current": "Walk-fwd", "v2": "v2", "v2w": "v2w",
              "blend_0.50": "Blend"}
    d = overall[overall.model.isin(labels)]
    x = np.arange(len(d))
    axes[0].bar(x - 0.2, d.RMSE, 0.4, color=A.TEAL, label="RMSE")
    axes[0].bar(x + 0.2, d.MAE, 0.4, color=A.GOLD, label="MAE")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[m] for m in d.model], rotation=35, ha="right")
    axes[0].set_ylabel("t/ha")
    axes[0].set_title("(a) Error by model", fontsize=9)
    axes[0].legend(fontsize=7)

    d = by_crop.sort_values("RMSE")
    axes[1].barh(d.crop, d.RMSE, color=[A.COL[SEASON[c]] for c in d.crop])
    axes[1].set_xlabel("RMSE (t/ha)")
    axes[1].set_title("(b) Error by crop", fontsize=9)
    axes[1].tick_params(labelsize=7)

    imp = importance.head(10).iloc[::-1]
    axes[2].barh(imp.feature, imp.gain, color=A.LEAF)
    axes[2].set_xlabel("Gain (%)")
    axes[2].set_title("(c) v2 feature importance", fontsize=9)
    axes[2].tick_params(labelsize=7)

    cov = coverage
    axes[3].bar(["5%", "10%", "25%"], cov, color=[A.TEAL, A.FOREST, A.GOLD])
    for i, v in enumerate(cov):
        axes[3].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    axes[3].set_ylim(0, 1)
    axes[3].set_ylabel("Share of rows")
    axes[3].set_title("(d) Prediction within tolerance", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_v2_model.png", bbox_inches="tight")
    plt.close(fig)


def fig_diagnostics(test, by_year):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for s in ["Kharif 1", "Kharif 2", "Rabi"]:
        d = test[test.season == s]
        axes[0].scatter(d["yield_t_ha"], d["deploy"], s=6, alpha=0.3,
                        color=A.COL[s], label=s, edgecolors="none")
    lim = [0.4, 45]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlim(lim); axes[0].set_ylim(lim)
    axes[0].set_xlabel("Actual yield (t/ha)"); axes[0].set_ylabel("Predicted (t/ha)")
    axes[0].set_title("(a) Deployed blend, walk-forward", fontsize=9)
    axes[0].legend(fontsize=7, markerscale=2)

    resid = test["yield_t_ha"] - test["deploy"]
    axes[1].hist(resid, bins=50, color=A.TEAL, alpha=0.85)
    axes[1].axvline(resid.mean(), color=A.GOLD, lw=1.5,
                    label=f"mean {resid.mean():+.2f}")
    axes[1].set_xlabel("Actual $-$ predicted (t/ha)")
    axes[1].set_title("(b) Residuals", fontsize=9)
    axes[1].legend(fontsize=7)

    d = by_year.sort_values("year")
    axes[2].bar(d.year, d.RMSE, color=A.LEAF, alpha=0.85, label="RMSE")
    ax2 = axes[2].twinx()
    ax2.plot(d.year, d.Bias, "o-", color=A.GOLD, lw=1.5, ms=4, label="Bias")
    ax2.axhline(0, color="k", lw=0.6, ls=":")
    axes[2].set_xlabel("Test year")
    axes[2].set_ylabel("RMSE (t/ha)")
    ax2.set_ylabel("Bias (t/ha)")
    axes[2].set_title("(c) Error by year", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_v2_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def fig_map(best, coords):
    seasons = ["Kharif 1", "Kharif 2", "Rabi"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, s in zip(axes, seasons):
        d = best[best.season == s]
        crops = list(d.crop.value_counts().index)
        cmap = plt.get_cmap("tab20")
        for i, crop in enumerate(crops):
            dd = d[d.crop == crop]
            ax.scatter([coords[x][1] for x in dd.district],
                       [coords[x][0] for x in dd.district],
                       s=26, color=cmap(i % 20), label=f"{crop} ({len(dd)})",
                       edgecolors="white", linewidths=0.4)
        ax.set_title(s, fontsize=9)
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(fontsize=6.5, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(HERE / "best_crop_map_v2.png", bbox_inches="tight")
    plt.close(fig)


def fig_robust(rob):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    seasons = ["Kharif 1", "Kharif 2", "Rabi"]
    data = [rob.loc[rob.season == s, "recommended_win_rate"].dropna() for s in seasons]
    bp = axes[0].boxplot(data, tick_labels=seasons, patch_artist=True, widths=0.55)
    for patch, s in zip(bp["boxes"], seasons):
        patch.set_facecolor(A.COL[s]); patch.set_alpha(0.7)
    axes[0].set_ylabel("Win rate of recommended crop")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("(a) Ten-year replay", fontsize=9)

    agree = rob.groupby("season")["same_as_robust"].mean().reindex(seasons)
    overall = rob["same_as_robust"].mean()
    axes[1].bar(list(agree.index) + ["Overall"],
                list(agree.values) + [overall],
                color=[A.COL[s] for s in agree.index] + ["#8a8a8a"])
    for i, v in enumerate(list(agree.values) + [overall]):
        axes[1].text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=7)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Recommended = most robust")
    axes[1].set_title("(b) Agreement with robust crop", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "robustness_summary_v2.png", bbox_inches="tight")
    plt.close(fig)


def main():
    data, eval_data, (nf, nv) = build_data()
    check_history(data)
    print(f"panel field={nf} veg={nv} | eval rows={len(eval_data)}")
    assert eval_data["year"].min() >= 2004
    assert eval_data["log_hist"].notna().all()

    cats = categories(eval_data)
    all_test = eval_data[eval_data["year"] >= 2018].copy()

    # original model under the report's fixed split (train < 2018)
    tr0 = eval_data[eval_data["year"] < 2018]
    m0, cols0 = fit_current(tr0, cats)
    all_test["current_fixed"] = m0.predict(frame(all_test, cols0, cats))

    # walk-forward predictions
    for col in ["naive", "current", "v2", "v2w"]:
        all_test[col] = np.nan
    for t in TEST_YEARS:
        tr = eval_data[eval_data["year"] < t]
        te = all_test[all_test["year"] == t]
        trends = fit_trends(tr)
        all_test.loc[te.index, "naive"] = naive_predict(tr, te)
        mc, cc = fit_current(tr, cats)
        all_test.loc[te.index, "current"] = mc.predict(frame(te, cc, cats))
        mv, cv = fit_v2(tr, cats, trends, weighted=False)
        all_test.loc[te.index, "v2"] = predict_v2(mv, cv, cats, te, trends)
        mw, cw = fit_v2(tr, cats, trends, weighted=True)
        all_test.loc[te.index, "v2w"] = predict_v2(mw, cw, cats, te, trends)
        print(f"  {t}: train={len(tr)} test={len(te)}")

    models = ["naive", "current_fixed", "current", "v2", "v2w"]
    overall = pd.DataFrame([{"model": m, **scores(all_test["yield_t_ha"], all_test[m])}
                            for m in models])
    by_year = pd.DataFrame([{"year": t, "model": m, **scores(g["yield_t_ha"], g[m])}
                            for t, g in all_test.groupby("year") for m in models])
    groups = group_metrics(all_test, models)

    summary = groups.groupby("model").agg(
        groups=("group", "nunique"), top1=("top1", "mean"), top3=("top3", "mean"),
        regret=("regret", "mean"), spearman=("spearman", "mean")).reset_index()
    print("\n=== OVERALL YIELD ===")
    print(overall.round(3).to_string(index=False))
    print("\n=== RANKING / DECISION ===")
    print(summary.round(3).to_string(index=False))

    # choose the better v2 variant by mean regret
    v2_best = "v2" if summary.set_index("model").loc["v2", "regret"] <= \
        summary.set_index("model").loc["v2w", "regret"] else "v2w"
    print(f"\nchosen v2 variant: {v2_best}")

    # blend the revised forecast with the naive mean on profit-equivalent yield
    blend_ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    blend_cols = []
    for w in blend_ws:
        col = f"blend_{w:.2f}"
        all_test[col] = w * all_test[v2_best] + (1 - w) * all_test["naive"]
        blend_cols.append(col)
    blend_groups = group_metrics(all_test, blend_cols)
    blend = blend_groups.groupby("model").agg(
        top1=("top1", "mean"), top3=("top3", "mean"),
        regret=("regret", "mean"), spearman=("spearman", "mean")).reset_index()
    blend["weight"] = [float(c.split("_")[1]) for c in blend.model]
    blend = blend.sort_values("weight").reset_index(drop=True)
    blend_overall = pd.DataFrame([{"model": c, **scores(all_test["yield_t_ha"], all_test[c])}
                                  for c in blend_cols])
    print("\n=== V2 + NAIVE BLEND ===")
    print(blend[["weight", "top1", "top3", "regret", "spearman"]].round(3).to_string(index=False))
    print(blend_overall.round(3).to_string(index=False))

    boot = {m: paired_bootstrap(groups, v2_best, m, "regret")
            for m in ["naive", "current_fixed", "current"]}
    for m, v in boot.items():
        print(f"regret {v2_best} - {m}: {v['mean']:,.0f} "
              f"[{v['ci95'][0]:,.0f}, {v['ci95'][1]:,.0f}]")

    # deployment rule and per-season decision metrics
    all_test["deploy"] = all_test[f"blend_{BLEND_W:.2f}"]
    deploy_groups = group_metrics(all_test, ["deploy"])
    boot_deploy = {m: paired_bootstrap(
        pd.concat([deploy_groups, groups[groups.model == m]]), "deploy", m, "regret")
        for m in ["naive", v2_best]}
    for m, v in boot_deploy.items():
        print(f"regret deploy - {m}: {v['mean']:,.0f} "
              f"[{v['ci95'][0]:,.0f}, {v['ci95'][1]:,.0f}]")

    season = pd.concat([groups[groups.model.isin(["naive", v2_best])],
                        deploy_groups]).groupby(["model", "season"]).agg(
        top1=("top1", "mean"), top3=("top3", "mean"),
        regret=("regret", "mean"), n=("group", "nunique")).reset_index()
    print("\n=== BY SEASON ===")
    print(season.round(3).to_string(index=False))

    by_crop = pd.DataFrame([{"crop": c, **scores(g["yield_t_ha"], g["deploy"])}
                            for c, g in all_test.groupby("crop")])
    by_season_yield = pd.DataFrame([{"season": s, **scores(g["yield_t_ha"], g["deploy"])}
                                    for s, g in all_test.groupby("season")])
    ape = np.abs(all_test["yield_t_ha"] - all_test["deploy"]) / all_test["yield_t_ha"]
    coverage = [float(np.mean(ape <= t)) for t in (0.05, 0.10, 0.25)]
    print("coverage within 5/10/25%:", [round(c, 3) for c in coverage])

    model, cols, _ = fit_final(eval_data, cats)
    gain = model.feature_importances_.astype(float)
    importance = pd.DataFrame({"feature": cols, "gain": 100 * gain / gain.sum()})
    importance = importance.sort_values("gain", ascending=False).reset_index(drop=True)
    by_year_deploy = pd.DataFrame([{"year": t, **scores(g["yield_t_ha"], g["deploy"])}
                                   for t, g in all_test.groupby("year")])

    # 2026 ranking with the revised model
    sc = build_2026(data, eval_data, cats)
    assert len(sc) == 64 * 13, len(sc)
    assert (sc["profit_tk_ha"] == 1000 * sc["blend_yield"] * sc["price"] - sc["cost"]).all()
    assert (sc["blend_yield"] == BLEND_W * sc["yield_t_ha"]
            + (1 - BLEND_W) * sc["naive_yield"]).all()
    out = Path("outputs_v2")
    out.mkdir(exist_ok=True)
    sc.to_csv(out / "recommendations_2026.csv", index=False)
    best = sc.loc[sc.groupby(["district", "season"])["profit_tk_ha"].idxmax()].copy()
    rob, per = robustness(data, eval_data, cats, best)
    best = best.merge(rob.drop(columns=["recommended"]), on=["district", "season"], how="left")
    best = best.sort_values(["season", "district"])
    best.to_csv(out / "best_crop_by_season.csv", index=False)
    per.to_csv(out / "robustness_by_crop.csv", index=False)

    counts = best.groupby(["season", "crop"]).size().reset_index(name="districts")
    means = best.groupby("crop").agg(profit=("profit_tk_ha", "mean"),
                                     bcr=("benefit_cost_ratio", "mean"))
    counts = counts.merge(means, left_on="crop", right_index=True, how="left")
    print("\n=== 2026 v2 TOP CROPS ===")
    print(counts.round(2).to_string(index=False))

    rob_summary = rob.groupby("season").agg(
        mean_win=("recommended_win_rate", "mean"),
        agree=("same_as_robust", "mean")).reset_index()
    print("\n=== ROBUSTNESS ===")
    print(rob_summary.round(3).to_string(index=False))
    print(f"overall agreement: {rob.same_as_robust.mean():.3f}")

    # agreement with the existing 2026 ranking
    old = pd.read_csv("outputs/best_crop_by_season.csv")
    agree = best.merge(old, on=["district", "season"], suffixes=("_v2", "_old"))
    same = (agree["crop"] == agree["best_tier1_crop"]).mean()
    print(f"\nagreement with current 2026 pick: {same:.3f} over {len(agree)} district-seasons")

    key = {
        "eval_rows": int(len(eval_data)), "test_rows": int(len(all_test)),
        "overall": overall.round(6).to_dict(orient="records"),
        "by_year": by_year.round(6).to_dict(orient="records"),
        "groups": summary.round(6).to_dict(orient="records"),
        "bootstrap_regret": boot, "bootstrap_deploy": boot_deploy,
        "chosen_v2": v2_best, "blend_w": BLEND_W,
        "blend": blend.round(6).to_dict(orient="records"),
        "blend_overall": blend_overall.round(6).to_dict(orient="records"),
        "season": season.round(6).to_dict(orient="records"),
        "by_crop": by_crop.round(6).to_dict(orient="records"),
        "by_season_yield": by_season_yield.round(6).to_dict(orient="records"),
        "by_year_deploy": by_year_deploy.round(6).to_dict(orient="records"),
        "coverage": coverage,
        "weather_gain": float(importance[importance.feature.isin(WEATHER)].gain.sum()),
        "importance": importance.round(4).to_dict(orient="records"),
        "robustness": rob_summary.round(6).to_dict(orient="records"),
        "robust_overall": float(rob["same_as_robust"].mean()),
        "top_counts": counts.round(6).to_dict(orient="records"),
        "recommended": best[["district", "season", "crop", "profit_tk_ha",
                             "benefit_cost_ratio", "recommended_win_rate",
                             "robust_crop", "robust_win_rate"]].round(6).to_dict(orient="records"),
        "agreement_with_2026": float(same),
        "mean_regret_groups": {m: float(summary.set_index("model").loc[m, "regret"])
                               for m in models},
    }
    with open(HERE / "v2_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(key, fh, indent=2)

    fig_compare(by_year, groups, blend)
    fig_model(pd.concat([overall, blend_overall]), by_crop, importance, coverage)
    fig_diagnostics(all_test, by_year_deploy)
    fig_map(best, COORDS)
    fig_robust(rob)
    print("\nwrote outputs_v2/, v2_metrics.json and figures")


if __name__ == "__main__":
    main()
