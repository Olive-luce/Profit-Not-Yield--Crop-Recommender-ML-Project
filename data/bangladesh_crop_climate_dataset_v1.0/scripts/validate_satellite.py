#!/usr/bin/env python3
"""District rice area from the BBS records vs Sentinel-1 rice maps of 2017 (Singha et al. 2019).

Usage: python validate_satellite.py <rebuild_dir> <downloads_dir>
Input: <downloads>/singha2019/{Boro,Aus,Aman}_BGD_2017_V1.tif (10 m, value 100 = paddy rice, 0 = other), the
district panel and geoBoundaries district polygons. The maps are read averaged to 100 m (share of rice per cell) and
summed over each district with the true area of each cell. Seasons: Boro harvested in 2017 (agricultural year
2016-17), Aus and Aman harvested in 2017 (2017-18). Writes validation/tables/validation_satellite_rice.csv and adds
the summary to validation/facts.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from scipy import stats
from shapely.geometry import shape

R, DL = (Path(a).resolve() for a in sys.argv[1:3])
OUT = R / "validation"
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
polys = [(XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]), shape(f["geometry"])) for f in gj["features"]]
names = [n for n, _ in polys]
ACRE_HA, FACTOR = 0.40468564224, 10

cd = pd.read_csv(R / "out/crops_district.csv")
rows = []
for crop in ["Boro", "Aus", "Aman"]:
    with rasterio.open(DL / "singha2019" / f"{crop}_BGD_2017_V1.tif") as src:
        h, w = src.height // FACTOR, src.width // FACTOR
        a = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).astype("float64")
        tr = src.transform * src.transform.scale(src.width / w, src.height / h)
    share = np.clip(np.ma.filled(a, 0.0) / 100.0, 0, 1)          # share of rice pixels in each 100 m cell
    lat = tr.f + (np.arange(h) + 0.5) * tr.e
    cell_ha = (abs(tr.a) * 111.32 * np.cos(np.radians(lat))) * (abs(tr.e) * 110.57) * 100.0   # km2 -> ha
    ids = rasterize([(g, i + 1) for i, (_, g) in enumerate(polys)], out_shape=(h, w), transform=tr, fill=0, dtype="int32")
    area = np.bincount(ids.ravel(), weights=(share * cell_ha[:, None]).ravel(), minlength=len(polys) + 1)
    b = cd[(cd.crop == crop) & (cd.year == 2017)].set_index("district")
    for i, n in enumerate(names):
        rows.append(dict(crop=crop, district=n, satellite_ha=area[i + 1], bbs_ha=b.loc[n, "area_acres"] * ACRE_HA))
df = pd.DataFrame(rows)
df.round(1).to_csv(OUT / "tables/validation_satellite_rice.csv", index=False)
summ = {}
for crop, g in df.groupby("crop"):
    g = g[(g.bbs_ha > 0) & (g.satellite_ha > 0)]
    big = g[g.bbs_ha >= 1000 * ACRE_HA]
    summ[crop] = dict(n=int(len(g)), r=float(stats.pearsonr(g.bbs_ha, g.satellite_ha)[0]),
                      r_log=float(stats.pearsonr(np.log(big.bbs_ha), np.log(big.satellite_ha))[0]),
                      rho=float(stats.spearmanr(g.bbs_ha, g.satellite_ha)[0]),
                      national_ratio=float(g.satellite_ha.sum() / g.bbs_ha.sum()),
                      median_ratio=float((big.satellite_ha / big.bbs_ha).median()), n_big=int(len(big)))
facts = json.loads((OUT / "facts.json").read_text())
facts["satellite_rice_2017"] = summ
(OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=float))
print(json.dumps(summ, indent=1))
