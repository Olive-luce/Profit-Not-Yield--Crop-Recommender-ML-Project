#!/usr/bin/env python3
"""District climate layers (CRU TS, and CHIRPS v3.0 and ERA5-Land where built) vs NOAA GSOD: monthly anomalies at
the GSOD stations inside each district, and the number of stations informing the CRU values by year. Every product
is compared over the same station-months (months present in all products), so the correlations are comparable.

Usage: python validate_climate_new.py <rebuild_dir> <downloads_dir>
Station coordinates are read from the GSOD files themselves.
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import Point, shape

R, DL = (Path(a).resolve() for a in sys.argv[1:3])
OUT = R / "validation"
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
poly = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): shape(f["geometry"]) for f in gj["features"]}
mon = pd.read_csv(R / "out/cru_monthly_district.csv")
PRODUCTS = {"CRU TS": mon}
for name, f in [("CHIRPS", "chirps_monthly_district.csv"), ("ERA5-Land", "era5land_monthly_district.csv")]:
    if (R / "out" / f).exists():
        PRODUCTS[name] = pd.read_csv(R / "out" / f)
facts = json.loads((OUT / "facts.json").read_text())

files = {}
for f in glob.glob(str(DL / "gsod" / "*" / "41*.csv")):
    files.setdefault(Path(f).stem, []).append(f)
rows = []
for sid, fs in sorted(files.items()):
    d = pd.concat([pd.read_csv(f, usecols=["DATE", "LATITUDE", "LONGITUDE", "NAME", "MAX", "MIN", "PRCP", "PRCP_ATTRIBUTES", "MAX_ATTRIBUTES"]) for f in fs])
    lat, lon = d.LATITUDE.median(), d.LONGITUDE.median()
    pt = Point(lon, lat)
    host = next((k for k, pg in poly.items() if pg.contains(pt)), None)
    if host is None:
        k, pg = min(poly.items(), key=lambda kv: kv[1].distance(pt))
        host = k if pg.distance(pt) < 0.05 else None
    if host is None:
        continue
    d["date"] = pd.to_datetime(d.DATE); d["year"], d["month"] = d.date.dt.year, d.date.dt.month
    for c, miss in [("MAX", 9999.9), ("MIN", 9999.9), ("PRCP", 99.99)]:
        d.loc[d[c] >= miss, c] = np.nan
    d["tmax"] = (d.MAX - 32) * 5 / 9; d["tmin"] = (d.MIN - 32) * 5 / 9
    d.loc[d.MAX_ATTRIBUTES.astype(str).str.strip() == "*", "tmax"] = np.nan        # synoptic-derived maxima
    d["rain"] = np.where(d.PRCP_ATTRIBUTES.astype(str).str.strip() == "I", np.nan, d.PRCP * 25.4)
    g = d.groupby(["year", "month"])
    m = pd.DataFrame({k: g[k].mean().where(g[k].count() >= 20) for k in ["tmax", "tmin", "rain"]})
    dim = pd.Series([pd.Period(f"{y}-{mo:02d}").days_in_month for y, mo in m.index], index=m.index)
    m["rain"] = m.rain * dim
    for gk, ck in [("tmax", "tmax_mean_c"), ("tmin", "tmin_mean_c"), ("rain", "rain_total_mm")]:
        ALT = {"tmax_mean_c": "tmax_diurnal_c", "tmin_mean_c": "tmin_diurnal_c"}     # ERA5-Land diurnal-cycle extremes
        prods = {}
        for p, df in PRODUCTS.items():
            col = ck if ck in df.columns else ALT.get(ck) if ALT.get(ck) in df.columns else None
            if col:
                prods[p] = df[df.district == host][["year", "month", col]].rename(columns={col: p})
        j = m[[gk]].reset_index()
        for p, df in prods.items():
            j = j.merge(df, on=["year", "month"])
        j = j.dropna()
        if len(j) < 60:
            continue
        j[gk + "_a"] = j[gk] - j.groupby("month")[gk].transform("mean")
        for p in prods:
            a = j[p] - j.groupby("month")[p].transform("mean")
            rows.append(dict(product=p, station=sid, name=d.NAME.iloc[0], district=host, variable=gk, n_months=len(j),
                             first=int(j.year.min()), last=int(j.year.max()), r_anomaly=stats.pearsonr(j[gk + "_a"], a)[0],
                             bias=float((j[p] - j[gk]).mean()) if gk != "rain" else float((j[p] / j[gk].replace(0, np.nan)).median())))
allr = pd.DataFrame(rows)
allr.round(4).to_csv(OUT / "tables/validation_climate_vs_gsod.csv", index=False)


def summ(e):
    return {v: dict(stations=int(len(g)), districts=int(g.district.nunique()), months=int(g.n_months.sum()),
                    r_median=float(g.r_anomaly.median()), r_min=float(g.r_anomaly.min()), r_max=float(g.r_anomaly.max()),
                    bias_median=float(g.bias.median())) for v, g in e.groupby("variable")}


facts["climate_vs_gsod"] = {p: summ(g) for p, g in allr.groupby("product")}
facts["cru_vs_gsod"] = facts["climate_vs_gsod"]["CRU TS"]
sup = mon.groupby("year").agg(tmx=("cru_stations_tmx", "mean"), pre=("cru_stations_pre", "mean"))
sup.round(3).to_csv(OUT / "tables/cru_station_support_by_year.csv")
facts["cru_support"] = dict(zero_tmx_share=float((mon.cru_stations_tmx == 0).mean()), zero_pre_share=float((mon.cru_stations_pre == 0).mean()),
                            tmx_min_year=int(sup.tmx.idxmin()), pre_min_year=int(sup.pre.idxmin()),
                            pre_low_years=[int(y) for y in sup.index[sup.pre < 0.5 * sup.pre.median()]])
(OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=float))
print(json.dumps(facts["climate_vs_gsod"], indent=1)); print(json.dumps(facts["cru_support"]))
