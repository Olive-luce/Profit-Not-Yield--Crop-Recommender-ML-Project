#!/usr/bin/env python3
"""District records vs two gridded products built from subnational statistics: AsiaRiceYield4km and SPAM 2010.

Usage: python validate_gridded.py <rebuild_dir> <downloads_dir>

AsiaRiceYield4km (Wu et al. 2023; <downloads>/asiariceyield4km/.../Version1/Data/Triple_{Spring,Autumn,Winter}YYYY.tif,
4 km, kg/ha, 1995-2015): the product's three Bangladesh seasons are matched to Aus, Aman and Boro by the best
correlation with the district yields. Unit yield = mean of the rice pixels in the unit; compared with yield_per_ha
for units with at least 1,000 acres and 3 pixels: pooled r, r of deviations from each unit's mean (year-to-year),
median ratio. Districts 2006-2015 and former districts 1995-2015.
SPAM 2010 v2.0 (IFPRI 2019; <downloads>/mapspam/2010/spam2010V2r0_global_H_{RICE,POTA,OFIB}_A.tif, harvested area
in ha per 5 arc-minute cell, all technologies): unit area = sum of cell values weighted by the share of each cell
inside the unit; compared with the district area averaged over harvest years 2009-2011 (rice: Aus + Aman + Boro;
jute vs SPAM other fibres, which include jute, kenaf and mesta).
Both products were built with BBS statistics, so agreement checks consistency of extraction and district
allocation, not independent accuracy. Writes validation/tables/validation_asiariceyield.csv,
validation_spam2010.csv and adds the summaries to validation/facts.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).parent))
from bbs_rows import REGIONS, DISTRICTS

R, DL = (Path(a).resolve() for a in sys.argv[1:3])
OUT = R / "validation"
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
dist = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): shape(f["geometry"]) for f in gj["features"]}
former = {r: unary_union([dist[d] for d in ds]) for r, ds in REGIONS.items()}
cd = pd.read_csv(R / "out/crops_district.csv")
cr = pd.read_csv(R / "out/crops_former_district.csv")
facts = json.loads((OUT / "facts.json").read_text())
ACRE_HA = 0.40468564224

# ---------------------------------------------------------------------------------------------- AsiaRiceYield4km
ARY = next((DL / "asiariceyield4km").rglob("Version1/Data"))
SEASONS = ["Triple_Spring", "Triple_Autumn", "Triple_Winter"]


def unit_yields(polys, years):
    rows = []
    for season in SEASONS:
        for y in years:
            with rasterio.open(ARY / f"{season}{y}.tif") as s:
                a = s.read(1)
                ids = rasterize([(g, i + 1) for i, g in enumerate(polys.values())], out_shape=a.shape, transform=s.transform)
            for i, u in enumerate(polys):
                v = a[(ids == i + 1) & np.isfinite(a)]
                rows.append(dict(season=season, year=y, unit=u, ary_kg_ha=float(v.mean()) if len(v) else np.nan, n_pixels=int(len(v))))
    return pd.DataFrame(rows)


def compare(j):
    j = j.dropna(subset=["ary_kg_ha", "yield_per_ha"])
    j = j[(j.area_acres >= 1000) & (j.n_pixels >= 3)].copy()
    a = j.ary_kg_ha - j.groupby("unit").ary_kg_ha.transform("mean")
    b = j.yield_per_ha - j.groupby("unit").yield_per_ha.transform("mean")
    return dict(n=int(len(j)), units=int(j.unit.nunique()), r=float(j.ary_kg_ha.corr(j.yield_per_ha)),
                r_year_to_year=float(a.corr(b)), median_ratio=float((j.ary_kg_ha / 1000 / j.yield_per_ha).median()))


yd = unit_yields(dist, range(2006, 2016))
yf = unit_yields(former, range(1995, 2016))
pan_d = cd.rename(columns={"district": "unit"}); pan_f = cr.rename(columns={"former_district": "unit"})
# season matching on the district panel
match = {}
for crop in ["Aus", "Aman", "Boro"]:
    b = pan_d[pan_d.crop == crop]
    rs = {s: compare(yd[yd.season == s].merge(b, on=["unit", "year"]))["r"] for s in SEASONS}
    match[crop] = max(rs, key=rs.get)
assert len(set(match.values())) == 3, match
res, rows = {}, []
for panel, y, pan in [("district", yd, pan_d), ("former_district", yf, pan_f)]:
    res[panel] = {}
    for crop, season in match.items():
        j = y[y.season == season].merge(pan[pan.crop == crop], on=["unit", "year"])
        res[panel][crop] = dict(season=season.replace("Triple_", "").lower(), **compare(j))
        rows.append(j.assign(panel=panel, crop=crop)[["panel", "crop", "season", "unit", "year", "ary_kg_ha", "n_pixels", "yield_per_ha", "area_acres"]])
pd.concat(rows).round(4).to_csv(OUT / "tables/validation_asiariceyield.csv", index=False)
facts["asiariceyield4km"] = res

# ---------------------------------------------------------------------------------------------- SPAM 2010
SP = DL / "mapspam/2010"


def spam_sum(fn, polys):
    with rasterio.open(SP / fn) as s:
        b = unary_union(list(polys.values())).bounds
        win = rasterio.windows.from_bounds(b[0] - 0.1, b[1] - 0.1, b[2] + 0.1, b[3] + 0.1, s.transform).round_offsets().round_lengths()
        a = s.read(1, window=win).astype("float64"); t = s.window_transform(win)
        a[(a < 0) | ~np.isfinite(a)] = 0.0
    h = abs(t.e); lon = t.c + (np.arange(a.shape[1]) + 0.5) * t.a; lat = t.f + (np.arange(a.shape[0]) + 0.5) * t.e
    cells = [box(lo - h / 2, la - h / 2, lo + h / 2, la + h / 2) for la in lat for lo in lon]
    tree = STRtree(cells); out = {}
    for u, pg in polys.items():
        idx = tree.query(pg, predicate="intersects")
        frac = np.array([pg.intersection(cells[k]).area / cells[k].area for k in idx])
        out[u] = float((a.ravel()[idx] * frac).sum())
    return out


our = cd[cd.year.between(2009, 2011)].assign(area_ha=lambda d: d.area_acres * ACRE_HA)
our = our.groupby(["district", "crop", "year"]).area_ha.sum().groupby(["district", "crop"]).mean().unstack()
our["Rice"] = our[["Aus", "Aman", "Boro"]].sum(axis=1, min_count=3)
sp_rows, sp_res = [], {}
for crop, code in [("Rice", "RICE"), ("Potato", "POTA"), ("Jute", "OFIB")]:
    s = spam_sum(f"spam2010V2r0_global_H_{code}_A.tif", dist)
    j = pd.DataFrame({"district": list(s), "spam_ha": list(s.values())}).merge(our[crop].rename("bbs_ha"), left_on="district", right_index=True)
    j = j.dropna(); j.insert(1, "crop", crop); sp_rows.append(j)
    k = j[(j.bbs_ha > 0) & (j.spam_ha > 0)]
    sp_res[crop] = dict(n=int(len(k)), r=float(k.bbs_ha.corr(k.spam_ha)), r_log=float(np.log(k.bbs_ha).corr(np.log(k.spam_ha))),
                        total_ratio=float(k.spam_ha.sum() / k.bbs_ha.sum()), spam_crop="other fibres" if code == "OFIB" else crop.lower())
pd.concat(sp_rows).round(1).to_csv(OUT / "tables/validation_spam2010.csv", index=False)
facts["spam2010"] = sp_res
(OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=float))
print(json.dumps({"asiariceyield4km": res, "spam2010": sp_res}, indent=1))
