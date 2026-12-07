#!/usr/bin/env python3
"""Figures of the Data Descriptor. Usage: python make_figures.py <package_root> <downloads_dir> <rebuild_dir>"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon as MPoly
import numpy as np
import pandas as pd
from shapely.geometry import shape, MultiPolygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
from bbs_rows import REGIONS

PKG, DL, R = (Path(a).resolve() for a in sys.argv[1:4])
FIG = PKG / "validation/figures"; FIG.mkdir(parents=True, exist_ok=True)
T = PKG / "validation/tables"
COL = dict(zip(["Aus", "Aman", "Boro", "Jute", "Potato"], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
INK, INK2, MUTED, GRID, BLUE, ORANGE, AQUA = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.edgecolor": MUTED,
                     "axes.linewidth": 0.6, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
cd = pd.read_csv(PKG / "data/crops_district.csv"); cr = pd.read_csv(PKG / "data/crops_former_district.csv")
facts = json.loads((PKG / "validation/facts.json").read_text())


def save(fig, name):
    fig.savefig(FIG / f"{name}.png"); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)


# 1 workflow (schematic; numbers read from the package)
import fig_workflow
fig_workflow.draw(PKG, FIG)
plt.rcParams.update({"font.family": "DejaVu Sans"})

# 2 map
gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
dp = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): shape(f["geometry"]) for f in gj["features"]}
rp = {r: unary_union([dp[d] for d in ds]) for r, ds in REGIONS.items()}
pal = ["#dce9f8", "#fde2d3", "#d6f1e6", "#fbecc4", "#f6dbe7", "#e4e3f6"]
fig, ax = plt.subplots(figsize=(4.6, 5.6))
def draw(g, fc, ec, lw):
    for p in (g.geoms if isinstance(g, MultiPolygon) else [g]):
        ax.add_patch(MPoly(np.array(p.exterior.coords), closed=True, fc=fc, ec=ec, lw=lw))
for k, (r, g) in enumerate(sorted(rp.items())):
    for d in REGIONS[r]:
        draw(dp[d], pal[k % len(pal)], "#ffffff", 0.5)
for r, g in rp.items():
    draw(g, "none", INK2, 0.9)
    c = g.representative_point(); ax.text(c.x, c.y, r, fontsize=5.2, ha="center", va="center", color=INK)
ax.set_xlim(88, 92.75); ax.set_ylim(20.6, 26.7); ax.set_aspect(1.07); ax.grid(False)
ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
save(fig, "fig2_map")

# 3 national trends (former-district panel)
nat = pd.read_csv(T / "national_totals.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
for crop in COL:
    n = nat[nat.crop == crop].set_index("year").sort_index()
    sc = 1e6
    axes[0].plot(n.index, n.area_acres / sc, color=COL[crop], lw=1.2, marker="o", ms=1.6, label=crop)
    axes[1].plot(n.index, n.production / sc, color=COL[crop], lw=1.2, marker="o", ms=1.6)
    axes[2].plot(n.index, n.production / n.area_acres, color=COL[crop], lw=1.2, marker="o", ms=1.6)
axes[0].set_title("a  Area (million acres)", loc="left"); axes[1].set_title("b  Production (million t or bales)", loc="left")
axes[2].set_title("c  Yield (per acre)", loc="left"); axes[0].legend(fontsize=6, ncol=1)
fig.tight_layout(); save(fig, "fig3_national")

# 4 district yields by period (district panel)
fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.3), sharey=False)
for ax, crop in zip(axes, COL):
    g = cd[(cd.crop == crop) & (cd.area_acres >= 1000)].copy()
    g["period"] = (g.year - g.year.min()) // 4
    labs, data = [], []
    for p, gg in g.groupby("period"):
        data.append(gg["yield"].dropna().values); labs.append(f"{gg.year.min()}-{str(gg.year.max())[2:]}")
    b = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=0.9))
    for bb in b["boxes"]:
        bb.set(facecolor=COL[crop], alpha=0.75, edgecolor=INK2, lw=0.5)
    ax.set_xticks(range(1, len(labs) + 1), labs, rotation=60, fontsize=5.5); ax.set_title(crop, loc="left")
axes[0].set_ylabel("t per acre (jute: bales per acre)")
fig.tight_layout(); save(fig, "fig4_district_yields")

# 5 source checks
ryb = pd.read_csv(R / "raw_yb.csv"); ryb = ryb[ryb.fy.notna() & ryb.level.isin(["district", "region_mym"]) & (ryb.area > 0)]
pr = ryb.groupby("edition").status.apply(lambda s: (s == "ok").mean() * 100)
ea = pd.read_csv(T / "edition_agreement.csv"); ea["pct"] = ea.identical / ea.n * 100
ns = pd.read_csv(T / "yearbook_district_sums_vs_national.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
axes[0].bar(pr.index.astype(str), pr.values, color=BLUE); axes[0].set_ylim(80, 100.5)
axes[0].set_title("a  Yearbook rows passing all checks (%)", loc="left"); axes[0].tick_params(axis="x", rotation=70, labelsize=5.6)
axes[1].bar([f"{a % 100:02d}/{b % 100:02d}" for a, b in zip(ea.ed1, ea.ed2)], ea.pct, color=AQUA); axes[1].set_ylim(80, 100.5)
axes[1].set_title("b  Same value in consecutive editions (%)", loc="left"); axes[1].tick_params(axis="x", rotation=70, labelsize=5.6)
dev = (ns[["ratio_area", "ratio_production"]] - 1).abs().max(axis=1) * 100
axes[2].hist(dev.clip(upper=2.5), bins=np.arange(0, 2.6, 0.1), color=ORANGE)
axes[2].set_title("c  District sum vs national total", loc="left"); axes[2].set_xlabel("Largest difference, area or production (%)")
axes[2].set_ylabel("Crop-years")
fig.tight_layout(); save(fig, "fig5_source_checks")

# 6 FAOSTAT
cmp_ = pd.read_csv(T / "faostat_comparison_by_year.csv"); val = pd.read_csv(T / "validation_faostat.csv")
fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.9))
ccol = {"Rice": COL["Aman"], "Potato": COL["Potato"], "Jute": COL["Jute"]}
spec = [("Area", "Area harvested", "area_ha", 1e6, "million ha"), ("Production", "Production", "prod_t", 1e6, "million t"), ("Yield", "fao_yield", "bbs_yield", 1, "t per ha")]
for i, crop in enumerate(["Rice", "Potato", "Jute"]):
    c = cmp_[cmp_.crop == crop]
    for j, (meas, fx, bx, sc, unit) in enumerate(spec):
        ax = axes[i, j]; x, y = c[fx] / sc, c[bx] / sc; lim = [0, max(x.max(), y.max()) * 1.06]
        ax.plot(lim, lim, ls="--", lw=0.8, color=MUTED); ax.scatter(x, y, s=14, color=ccol[crop], ec="white", lw=0.4, zorder=3)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        rr = val[(val.crop == crop) & (val.measure == meas)].iloc[0]
        ax.text(0.04, 0.95, f"r = {rr.r:.3f}\nr of changes = {rr.r_changes:.2f}", transform=ax.transAxes, va="top", fontsize=6.3)
        ax.set_xlabel(f"FAOSTAT ({unit})", fontsize=6.5); ax.set_ylabel(f"This dataset ({unit})", fontsize=6.5)
        ax.set_title(f"{crop}: {meas.lower()}", loc="left", weight="bold")
fig.tight_layout(); save(fig, "fig6_faostat")

# 7 independent and gridded products
ev = pd.read_csv(T / "validation_events.csv")
sat = pd.read_csv(T / "validation_satellite_rice.csv")
ary = pd.read_csv(T / "validation_asiariceyield.csv"); spm = pd.read_csv(T / "validation_spam2010.csv")
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax, bx, cx, dx = axs.ravel()
yv = np.arange(len(ev))
ax.barh(yv + 0.18, ev.change_affected_pct, height=0.34, color=ORANGE, label="Affected units (or national)")
ax.barh(yv - 0.18, ev.change_other_pct.fillna(0), height=0.34, color=MUTED, label="Other units")
ax.axvline(0, color=INK2, lw=0.6)
ax.set_yticks(yv, [f"{e.event}\n({e.crop}, {'former districts' if e.level == 'former' else 'districts'})" for e in ev.itertuples()], fontsize=5.8)
ax.invert_yaxis(); ax.set_xlabel("Production change vs preceding years (%)"); ax.legend(fontsize=5.8, loc="upper left")
ax.set_title("a  Documented disasters", loc="left")
for crop in ["Aman", "Boro", "Aus"]:
    g = sat[(sat.crop == crop) & (sat.bbs_ha > 0) & (sat.satellite_ha > 0)]
    bx.scatter(g.bbs_ha / 1e3, g.satellite_ha / 1e3, s=9, color=COL[crop], ec="white", lw=0.3, label=crop, zorder=3)
lim = [0.05, 400]
bx.plot(lim, lim, ls="--", lw=0.8, color=MUTED); bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(lim); bx.set_ylim(lim)
bx.set_xlabel("BBS district area, 2017 (thousand ha)"); bx.set_ylabel("Sentinel-1 rice map (thousand ha)")
bx.set_title("b  Rice area vs Sentinel-1 map, 2017", loc="left"); bx.legend(fontsize=5.8, loc="upper left")
fa = facts["asiariceyield4km"]["district"]
g = ary[(ary.panel == "district") & (ary.area_acres >= 1000) & (ary.n_pixels >= 3)].dropna(subset=["ary_kg_ha", "yield_per_ha"])
for k, crop in enumerate(["Aus", "Aman", "Boro"]):
    h = g[g.crop == crop]
    cx.scatter(h.yield_per_ha, h.ary_kg_ha / 1e3, s=5, color=COL[crop], ec="none", alpha=0.6, zorder=3,
               label=f"{crop} ({fa[crop]['season']}): r = {fa[crop]['r']:.2f}")
cx.set_xlabel("BBS district yield (t clean rice per ha)"); cx.set_ylabel("AsiaRiceYield4km (t per ha)")
cx.set_title("c  Seasonal rice yield vs AsiaRiceYield4km", loc="left"); cx.legend(fontsize=5.6, loc="upper left", markerscale=1.8)
fs = facts["spam2010"]
scol = {"Rice": COL["Aman"], "Potato": COL["Potato"], "Jute": COL["Jute"]}
for crop in ["Rice", "Jute", "Potato"]:
    h = spm[(spm.crop == crop) & (spm.bbs_ha > 0) & (spm.spam_ha > 0)]
    lab = f"{crop}{' (other fibres)' if crop == 'Jute' else ''}: r = {fs[crop]['r']:.2f}"
    dx.scatter(h.bbs_ha / 1e3, h.spam_ha / 1e3, s=9, color=scol[crop], ec="white", lw=0.3, label=lab, zorder=3)
lim = [0.01, 800]
dx.plot(lim, lim, ls="--", lw=0.8, color=MUTED); dx.set_xscale("log"); dx.set_yscale("log"); dx.set_xlim(lim); dx.set_ylim(lim)
dx.set_xlabel("BBS district area, 2009-2011 (thousand ha)"); dx.set_ylabel("SPAM 2010 harvested area (thousand ha)")
dx.set_title("d  Crop area vs SPAM 2010", loc="left"); dx.legend(fontsize=5.6, loc="upper left")
fig.tight_layout(); save(fig, "fig7_events")

# 8 climate and vegetation layers
e = pd.read_csv(T / "validation_climate_vs_gsod.csv"); sup = pd.read_csv(T / "cru_station_support_by_year.csv")
vi = PKG / "data/modis_vi_district.csv"
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.25, 1, 1]})
PCOL = {"CRU TS": BLUE, "CHIRPS": AQUA, "ERA5-Land": ORANGE}
prods = [p for p in PCOL if p in set(e["product"])]
for k, v in enumerate(["tmax", "tmin", "rain"]):
    for i, p in enumerate(prods):
        vals = e[(e.variable == v) & (e["product"] == p)].r_anomaly
        if not len(vals):
            continue
        x0 = k + (i - (len(prods) - 1) / 2) * 0.26
        a1.scatter(np.full(len(vals), x0) + np.random.default_rng(10 * k + i).uniform(-0.07, 0.07, len(vals)), vals, s=6,
                   color=PCOL[p], label=p if k == 2 or (k == 0 and p != "CHIRPS") else None)
        a1.hlines(vals.median(), x0 - 0.11, x0 + 0.11, color=INK, lw=1)
h, l = a1.get_legend_handles_labels(); seen = {}
for hh, ll in zip(h, l):
    seen.setdefault(ll, hh)
a1.legend(seen.values(), seen.keys(), fontsize=5.6, loc="lower left")
a1.set_xticks([0, 1, 2], ["Max. temp.", "Min. temp.", "Precipitation"]); a1.set_ylim(0, 1)
a1.set_ylabel("Correlation of monthly anomalies"); a1.set_title("a  District layers vs GSOD stations", loc="left")
a2.plot(sup.year, sup.tmx, color=ORANGE, label="Temperature"); a2.plot(sup.year, sup.pre, color=AQUA, label="Precipitation")
a2.set_ylabel("Stations informing a district-month"); a2.set_title("b  CRU TS station support", loc="left"); a2.legend(fontsize=6)
if vi.exists():
    v = pd.read_csv(vi); v = v[v.valid_share >= 0.1]
    v["doy"] = pd.to_datetime(v.start).dt.dayofyear
    for m, c, lab in [("boro", COL["Boro"], "Boro rice land"), ("aman", COL["Aman"], "Aman rice land")]:
        q = v[v["mask"] == m].groupby("doy").ndvi_mean.quantile([0.25, 0.5, 0.75]).unstack()
        a3.fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.25, lw=0); a3.plot(q.index, q[0.5], color=c, label=lab)
    a3.set_xticks([1, 91, 182, 274], ["Jan", "Apr", "Jul", "Oct"]); a3.set_ylabel("MODIS NDVI (district mean)")
    a3.set_title("c  Seasonal cycle of NDVI", loc="left"); a3.legend(fontsize=5.8, loc="lower right")
fig.tight_layout(); save(fig, "fig8_cru")
print("figures written to", FIG)
