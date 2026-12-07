#!/usr/bin/env python3
"""Technical validation of the rebuilt crop panels (public data only).

Usage: python validate_new.py <rebuild_dir> <downloads_dir>
  <rebuild_dir>/out/crops_district.csv, crops_former_district.csv, cru_season_*.csv
  <rebuild_dir>/raw_yb.csv, yb_best.csv, yb_best_candidates.csv, raw45.csv, clean45.csv, corrections45.csv
Writes <rebuild_dir>/validation/{tables,figures}/ and facts.json.

  S. Source checks: Yearbook row checks, agreement between editions, district sums vs printed national totals,
     45 Years book: unit sums vs its national rows and national series, book vs Yearbooks (2010-11 to 2014-15).
  A. National totals vs FAOSTAT (levels, year-to-year changes, yearly ratios).
  B. Year label: first differences vs FAOSTAT at offsets -1, 0, +1.
  C. USDA PSD milled rice.
  D. Documented disasters.
  E. Former-district rice yields vs GDHY (1984-2016).
  Q. Trend-based outlier screen on both panels (values kept, flagged).
"""
import json, sys
from pathlib import Path
import netCDF4
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import box, shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
from bbs_rows import DISTRICTS, REGIONS

R, DL = (Path(a).resolve() for a in sys.argv[1:3])
OUT = R / "validation"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
ACRE_HA, BALE_T = 0.40468564224, 0.18
facts = {}
cd = pd.read_csv(R / "out/crops_district.csv")
cr = pd.read_csv(R / "out/crops_former_district.csv")


def corr(x, y):
    r, p = stats.pearsonr(x, y)
    z, se = np.arctanh(r), 1 / np.sqrt(len(x) - 3)
    return r, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


# ------------------------------------------------------------------ S. source checks
ryb = pd.read_csv(R / "raw_yb.csv")
ryb = ryb[ryb.fy.notna()]
rows = ryb[ryb.level.isin(["district", "region_mym"]) & ryb.area.notna() & (ryb.area > 0)]
st = rows.status.fillna("")
facts["yb_rows_checked"] = int(len(rows))
facts["yb_rows_all_checks_ok"] = int((st == "ok").sum())
facts["yb_rows_valid"] = int((~(st.str.contains("yield_acre") & st.str.contains("yield_ha"))).sum())
facts["yb_editions"] = int(ryb.edition.nunique())
cand = pd.read_csv(R / "yb_best_candidates.csv")
cand = cand[cand.unit.isin(DISTRICTS)]
p = cand.pivot_table(index=["crop", "fy", "unit"], columns="edition", values=["area", "production"])
pairs = []
eds = sorted(cand.edition.unique())
for a, b in zip(eds[:-1], eds[1:]):
    m = p[[("area", a), ("area", b), ("production", a), ("production", b)]].dropna()
    if len(m):
        same = ((m[("area", a)] - m[("area", b)]).abs() < 1) & ((m[("production", a)] - m[("production", b)]).abs() < 1)
        pairs.append(dict(ed1=a, ed2=b, n=len(m), identical=int(same.sum())))
pairs = pd.DataFrame(pairs)
pairs.to_csv(OUT / "tables/edition_agreement.csv", index=False)
facts["edition_pairs_n"] = int(pairs.n.sum()); facts["edition_pairs_identical"] = int(pairs.identical.sum())
best = pd.read_csv(R / "yb_best.csv")
best = best[(best.fy >= "2010-11") & best.unit.isin(DISTRICTS)]
nat = ryb[(ryb.level == "national") & (ryb.component == "Total")]
chk = []
for (crop, fy), g in best.groupby(["crop", "fy"]):
    ed = g.edition.mode().iloc[0]
    n = nat[(nat.crop == crop) & (nat.fy == fy) & (nat.edition == ed)]
    if len(n) and len(g) == 64:
        ra, rp = g.area.sum() / n.area.iloc[0], g.production.sum() / n.production.iloc[0]
        if 0.5 < ra < 2 and 0.5 < rp < 2:      # national rows cut by the text layer are skipped
            chk.append(dict(crop=crop, fy=fy, edition=ed, ratio_area=ra, ratio_production=rp))
chk = pd.DataFrame(chk)
chk.to_csv(OUT / "tables/yearbook_district_sums_vs_national.csv", index=False)
dev = chk[["ratio_area", "ratio_production"]].sub(1).abs().max(axis=1)
facts["yb_national_n"] = int(len(chk)); facts["yb_national_within_01pct"] = int((dev <= 0.001).sum())
facts["yb_national_max_dev_pct"] = float(dev.max() * 100)
nc = pd.read_csv(R / "raw45_national_checks.csv")
c45 = pd.read_csv(R / "clean45.csv")
s45 = c45.groupby(["crop", "fy"])[["area_acres", "production"]].sum(min_count=1).reset_index()
s45 = s45.merge(nc[["crop", "fy", "s_area", "s_prod"]], on=["crop", "fy"])
s45["ra"], s45["rp"] = s45.area_acres / s45.s_area, s45.production / s45.s_prod
d45 = s45[["ra", "rp"]].sub(1).abs().max(axis=1)
facts["book_years_n"] = int(len(s45)); facts["book_within_02pct_of_series"] = int((d45 <= 0.002).sum())
s45.to_csv(OUT / "tables/book_unit_sums_vs_national_series.csv", index=False)
corr45 = pd.read_csv(R / "corrections45.csv")
facts["book_corrections"] = corr45.action.value_counts().to_dict()
facts["book_corrected_values"] = int((corr45.action != "drop").sum())
facts["book_dropped_crop_years"] = sorted({f"{r.crop} {r.fy}" for r in corr45[corr45.action == "drop"].itertuples()})
raw45 = pd.read_csv(R / "raw45.csv")
bk = raw45[(raw45.fy >= "2010-11") & (raw45.level == "district")].drop_duplicates(["crop", "fy", "unit"])
x = bk.merge(best, on=["crop", "fy", "unit"], suffixes=("_b", "_y"))
same = ((x.area_b - x.area_y).abs() < 1) & ((x.production_b - x.production_y).abs() < 1)
facts["book_vs_yb_n"] = int(len(x)); facts["book_vs_yb_identical"] = int(same.sum())
bn = raw45[(raw45.fy >= "2010-11") & (raw45.level == "national")].drop_duplicates(["crop", "fy"])
ys = best.groupby(["crop", "fy"])[["area", "production"]].sum().reset_index()
nn = bn.merge(ys, on=["crop", "fy"], suffixes=("_b", "_y"))
facts["book_vs_yb_national_identical"] = int((((nn.area_b - nn.area_y).abs() / nn.area_y) < 0.001).sum())
facts["book_vs_yb_national_n"] = int(len(nn))

# ------------------------------------------------------------------ national totals from the former-district panel
natl = cr.groupby(["crop", "year"]).agg(area_acres=("area_acres", lambda s: s.sum() if s.notna().all() and len(s) == 23 else np.nan),
                                       production=("production", lambda s: s.sum() if s.notna().all() and len(s) == 23 else np.nan)).reset_index()
natl.to_csv(OUT / "tables/national_totals.csv", index=False)

# ------------------------------------------------------------------ A. FAOSTAT
fao_raw = pd.read_csv(DL / "faostat/Production_Crops_Livestock_E_Asia_NOFLAG.csv", encoding="latin-1")
ITEMS = {"Rice": "Rice", "Potato": "Potatoes", "Jute": "Jute, raw or retted"}
fb = fao_raw[(fao_raw.Area == "Bangladesh") & fao_raw.Item.isin(ITEMS.values()) & fao_raw.Element.isin(["Production", "Area harvested"])]
ycols = [c for c in fb.columns if c[0] == "Y" and c[1:].isdigit() and 1983 <= int(c[1:]) <= 2025]
fao = fb.melt(id_vars=["Item", "Element"], value_vars=ycols, var_name="year", value_name="v")
fao["year"] = fao.year.str[1:].astype(int)
fao = fao.pivot_table(index=["Item", "year"], columns="Element", values="v").reset_index()
facts["faostat_last_year"] = int(fao.year.max())
bbs = []
for crop, item in ITEMS.items():
    sub = natl[natl.crop.isin(["Aus", "Aman", "Boro"])] if crop == "Rice" else natl[natl.crop == crop]
    g = sub.groupby("year").agg(area_acres=("area_acres", lambda s: s.sum(min_count=len(s)) if len(s) == (3 if crop == "Rice" else 1) else np.nan),
                                production=("production", lambda s: s.sum(min_count=len(s)) if len(s) == (3 if crop == "Rice" else 1) else np.nan)).reset_index()
    g = g.dropna()
    g["area_ha"] = g.area_acres * ACRE_HA
    g["prod_t"] = g.production * (BALE_T if crop == "Jute" else 1.0)
    g["Item"], g["crop"] = item, crop
    bbs.append(g)
bbs = pd.concat(bbs)
cmp_ = bbs.merge(fao, on=["Item", "year"])
cmp_["fao_yield"] = cmp_["Production"] / cmp_["Area harvested"]; cmp_["bbs_yield"] = cmp_.prod_t / cmp_.area_ha
cmp_.to_csv(OUT / "tables/faostat_comparison_by_year.csv", index=False)
val = []
for crop in ITEMS:
    c = cmp_[cmp_.crop == crop].sort_values("year")
    c = c[c.year.diff().fillna(1) == 1] if False else c
    for meas, bx, fx in [("Area", "area_ha", "Area harvested"), ("Production", "prod_t", "Production"), ("Yield", "bbs_yield", "fao_yield")]:
        r, lo, hi = corr(c[bx], c[fx])
        cc = c.set_index("year")
        dd = pd.concat([np.log(cc[bx]).diff(), np.log(cc[fx]).diff()], axis=1).dropna()
        dd = dd[dd.index.isin(cc.index + 1)]
        rd = stats.pearsonr(dd.iloc[:, 0], dd.iloc[:, 1])[0]
        val.append(dict(crop=crop, measure=meas, n=len(c), first=int(c.year.min()), last=int(c.year.max()), r=r, ci_low=lo,
                        ci_high=hi, r_changes=rd, median_ratio=float(np.median(c[bx] / c[fx])),
                        ratio_min=float((c[bx] / c[fx]).min()), ratio_max=float((c[bx] / c[fx]).max())))
val = pd.DataFrame(val)
val.round(4).to_csv(OUT / "tables/validation_faostat.csv", index=False)
facts["faostat"] = val.round(4).to_dict(orient="records")

# ------------------------------------------------------------------ B. year label
lag = []
for crop in ITEMS:
    b = bbs[bbs.crop == crop].set_index("year").prod_t
    f = fao[fao.Item == ITEMS[crop]].set_index("year")["Production"]
    for L in (-1, 0, 1):
        f2 = f.copy(); f2.index = f2.index - L
        j = pd.concat([b, f2], axis=1, keys=["b", "f"]).dropna().sort_index()
        j = j[j.index.to_series().diff() == 1].index
        jj = pd.concat([np.log(b).diff(), np.log(f2).diff()], axis=1, keys=["b", "f"]).loc[j].dropna()
        lag.append(dict(crop=crop, offset_years=L, n=len(jj), r_changes=float(stats.pearsonr(jj.b, jj.f)[0])))
lag = pd.DataFrame(lag)
lag.round(4).to_csv(OUT / "tables/year_label_lag_test.csv", index=False)
facts["lag_test"] = lag.round(3).to_dict(orient="records")

# ------------------------------------------------------------------ C. USDA
natp = natl.pivot(index="year", columns="crop", values=["area_acres", "production"])
psd = pd.read_csv(DL / "usda_psd/psd_grains_pulses.csv")
psd = psd[(psd.Country_Name == "Bangladesh") & psd.Commodity_Description.str.contains("Rice") & psd.Attribute_Description.isin(["Production", "Area Harvested"])]
psd = psd.pivot_table(index="Market_Year", columns="Attribute_Description", values="Value") * 1000
us = []
for t in psd.index:
    if t in natp.index:
        pr = sum(natp.loc[t, ("production", c)] for c in ["Aus", "Aman", "Boro"])
        ar = sum(natp.loc[t, ("area_acres", c)] for c in ["Aus", "Aman", "Boro"]) * ACRE_HA
        if np.isfinite(pr):
            us.append((t, pr, ar, psd.loc[t, "Production"], psd.loc[t, "Area Harvested"]))
us = pd.DataFrame(us, columns=["year", "prod", "area", "u_prod", "u_area"]).set_index("year")
usda = []
for meas, a, b in [("Production", "prod", "u_prod"), ("Area", "area", "u_area")]:
    dd = pd.concat([np.log(us[a]).diff(), np.log(us[b]).diff()], axis=1).dropna()
    dd = dd[us.index.to_series().diff().reindex(dd.index) == 1]
    usda.append(dict(measure=meas, n=len(us), r=stats.pearsonr(us[a], us[b])[0], r_changes=stats.pearsonr(dd.iloc[:, 0], dd.iloc[:, 1])[0],
                     median_ratio=float(np.median(us[a] / us[b]))))
usda = pd.DataFrame(usda)
usda.round(4).to_csv(OUT / "tables/validation_usda.csv", index=False)
facts["usda"] = usda.round(4).to_dict(orient="records")

# ------------------------------------------------------------------ D. documented disasters
EVENTS = [("1988 monsoon flood", "Aman", 1988, None, "former"), ("1998 monsoon flood", "Aman", 1998, None, "former"),
          ("2007 Cyclone Sidr", "Aman", 2007, ["Bagerhat", "Barguna", "Patuakhali", "Pirojpur"], "district"),
          ("2017 haor flash flood", "Boro", 2017, ["Sunamganj", "Sylhet", "Moulvibazar", "Habiganj", "Netrokona", "Kishoreganj", "Brahmanbaria"], "district")]
sea_d = pd.read_csv(R / "out/cru_season_district.csv"); sea_r = pd.read_csv(R / "out/cru_season_former_district.csv")
ev = []
for name, crop, y, aff, lev in EVENTS:
    df, key, sea = (cd, "district", sea_d) if lev == "district" else (cr, "former_district", sea_r)
    c = df[df.crop == crop].pivot(index="year", columns=key, values="production")
    prev = [t for t in (y - 3, y - 2, y - 1) if t in c.index]
    base = c.loc[prev].mean()
    chg = (c.loc[y] / base - 1) * 100
    units = aff or list(c.columns)
    oth = [u for u in c.columns if u not in units]
    s_ = sea[(sea.crop == crop) & sea[key].isin(units)].groupby("year").rain_total_mm.mean()
    ev.append(dict(event=name, crop=crop, year=y, level=lev, baseline_years=f"{prev[0]}-{prev[-1]}" if len(prev) > 1 else str(prev[0]),
                   affected=", ".join(aff) if aff else "national", change_affected_pct=(c.loc[y, units].sum() / base[units].sum() - 1) * 100,
                   change_other_pct=(c.loc[y, oth].sum() / base[oth].sum() - 1) * 100 if oth else np.nan,
                   n_units=c.shape[1], n_falling=int((chg < 0).sum()), worst=chg[units].idxmin(), worst_pct=chg[units].min(),
                   season_rain_vs_median=s_.loc[y] / s_.median()))
ev = pd.DataFrame(ev)
ev.round(3).to_csv(OUT / "tables/validation_events.csv", index=False)
facts["events"] = ev.round(3).to_dict(orient="records")

# ------------------------------------------------------------------ E. GDHY (former districts)
gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
dpoly = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): shape(f["geometry"]) for f in gj["features"]}
rpoly = {r: unary_union([dpoly[d] for d in ds]) for r, ds in REGIONS.items()}
ds0 = netCDF4.Dataset(DL / "gdhy/rice/yield_1984.nc4")
lat, lon = ds0["lat"][:], ds0["lon"][:]
ii, jj = np.where((lat > 20) & (lat < 27))[0], np.where((lon > 87.5) & (lon < 93))[0]
W = {u: [(i, k, pg.intersection(box(lon[k] - .25, lat[i] - .25, lon[k] + .25, lat[i] + .25)).area) for i in ii for k in jj] for u, pg in rpoly.items()}
W = {u: [w for w in ws if w[2] > 0] for u, ws in W.items()}
yrs = np.arange(1984, 2017)


def gdhy_series(sub):
    out = {}
    for y in yrs:
        v = np.ma.filled(netCDF4.Dataset(DL / f"gdhy/{sub}/yield_{y}.nc4")["var"][:], np.nan)
        out[y] = {u: (lambda vals, ws: np.sum(vals[np.isfinite(vals)] * ws[np.isfinite(vals)]) / ws[np.isfinite(vals)].sum()
                      if np.isfinite(vals).any() else np.nan)(np.array([v[i, k] for i, k, _ in w]), np.array([a for _, _, a in w]))
                  for u, w in W.items()}
    return pd.DataFrame(out).T


def detrend(s):
    return s - np.polyval(np.polyfit(s.index.values, s.values, 1), s.index.values)


ours = cr[(cr.year >= 1984) & (cr.year <= 2016)]
gd = []
for lab, sub, crop in [("Aman vs GDHY main season", "rice_major", "Aman"), ("Boro vs GDHY second season", "rice_second", "Boro")]:
    g = gdhy_series(sub)
    m = ours[ours.crop == crop].pivot(index="year", columns="former_district", values="yield")
    rs = []
    for u in m.columns:
        j = pd.concat([m[u], g[u]], axis=1, keys=["m", "g"]).dropna()
        if len(j) >= 25 and j.g.std() > 0:
            rs.append(stats.pearsonr(detrend(j.m), detrend(j.g))[0])
    gd.append(dict(comparison=lab, n_units=len(rs), median_r=float(np.median(rs)), share_positive=float(np.mean(np.array(rs) > 0))))
gd = pd.DataFrame(gd)
gd.round(4).to_csv(OUT / "tables/validation_gdhy.csv", index=False)
facts["gdhy"] = gd.round(3).to_dict(orient="records")

# ------------------------------------------------------------------ Q. outlier screen
def screen(df, key):
    out = []
    for (crop, u), g in df.groupby(["crop", key]):
        g = g.sort_values("year")
        for v in ["area_acres", "production"]:
            s = np.log(g[v].where(g[v] > 0)).values; yy = g.year.values; small = (g.area_acres < 1000).values
            for i, yv in enumerate(yy):
                if np.isnan(s[i]) or small[i]:
                    continue
                m = (np.abs(yy - yv) <= 3) & (yy != yv) & ~np.isnan(s)
                if m.sum() >= 3:
                    out.append((crop, u, yv, v, s[i] - np.polyval(np.polyfit(yy[m], s[m], 1), yv)))
    r = pd.DataFrame(out, columns=["crop", key, "year", "variable", "log_residual"])
    r["robust_z"] = r.groupby(["crop", "variable"]).log_residual.transform(lambda x: (x - x.median()) / (1.4826 * np.median(np.abs(x - x.median()))))
    return r[r.robust_z.abs() > 5]


qd, qr = screen(cd, "district"), screen(cr, "former_district")
qd.to_csv(OUT / "tables/qc_outliers_district.csv", index=False); qr.to_csv(OUT / "tables/qc_outliers_former_district.csv", index=False)
facts["outliers_district_records"] = int(qd[["crop", "district", "year"]].drop_duplicates().shape[0])
facts["outliers_former_records"] = int(qr[["crop", "former_district", "year"]].drop_duplicates().shape[0])
(OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=float))
print(json.dumps({k: v for k, v in facts.items() if k not in ("faostat", "lag_test", "usda", "events", "gdhy")}, indent=1, default=float))
print(val.round(3).to_string(index=False)); print(lag.pivot(index="crop", columns="offset_years", values="r_changes").round(3))
print(usda.round(3).to_string(index=False)); print(ev.round(2).to_string(index=False)); print(gd.round(3).to_string(index=False))
