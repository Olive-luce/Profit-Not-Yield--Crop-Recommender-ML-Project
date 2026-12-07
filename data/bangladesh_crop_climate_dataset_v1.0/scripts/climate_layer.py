#!/usr/bin/env python3
"""CRU TS 4.10 climate for the 64 districts and the 23 former districts: monthly values and crop-season values.

Usage: python climate_layer.py <out_dir> <downloads_dir> <crops_district.csv> <crops_former_district.csv>

Unit values are means of the 0.5 degree cells overlapping the unit, weighted by overlap area. Former districts are
the union of their present districts (geoBoundaries ADM2). The crop-season windows are those of the crop calendar
(Table of season windows); cru_zero_station_months counts season months in which no station informed the unit's cells
for temperature or precipitation (CRU TS then uses its 1961-1990 climatology).
"""
import gzip, json, sys
from pathlib import Path
import netCDF4
import numpy as np
import pandas as pd
from shapely.geometry import box, shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
from bbs_rows import REGIONS, DISTRICTS

OUT, DL, CD, CR = (Path(a).resolve() for a in sys.argv[1:5])
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar",
      "Netrakona": "Netrokona"}
VARS = ["tmx", "tmn", "pre", "vap", "cld", "wet"]
DECADES = ["1981.1990", "1991.2000", "2001.2010", "2011.2020", "2021.2025"]
SEASONS = {"Aus": (4, 0, 8), "Aman": (7, 0, 11), "Boro": (12, -1, 5), "Jute": (3, 0, 9), "Potato": (11, -1, 3)}
FIRST, LAST = 1982, 2025


def load_var(var):
    data, stn, dates = [], [], []
    for dec in DECADES:
        with gzip.open(DL / "cru" / var / f"cru_ts4.10.{dec}.{var}.dat.nc.gz", "rb") as fi:
            ds = netCDF4.Dataset("cru", memory=fi.read())
        la, lo = ds["lat"][:], ds["lon"][:]
        ii = np.where((la > 20) & (la < 27))[0]; jj = np.where((lo > 87.5) & (lo < 93))[0]
        lat, lon = la[ii], lo[jj]
        t = netCDF4.num2date(ds["time"][:], ds["time"].units, only_use_cftime_datetimes=False)
        dates += [(d.year, d.month) for d in t]
        data.append(np.ma.filled(ds[var][:, ii[0]:ii[-1] + 1, jj[0]:jj[-1] + 1].astype(float), np.nan))
        stn.append(np.ma.filled(ds["stn"][:, ii[0]:ii[-1] + 1, jj[0]:jj[-1] + 1].astype(float), np.nan))
        ds.close()
    return lat, lon, dates, np.concatenate(data), np.concatenate(stn)


def polygons():
    gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
    dist = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): shape(f["geometry"]) for f in gj["features"]}
    assert set(dist) == set(DISTRICTS), set(dist) ^ set(DISTRICTS)
    former = {r: unary_union([dist[d] for d in ds]) for r, ds in REGIONS.items()}
    return dist, former


def weights(polys, lat, lon):
    w = {}
    for u, pg in polys.items():
        cells = []
        for i, la in enumerate(lat):
            for j, lo in enumerate(lon):
                a = pg.intersection(box(lo - 0.25, la - 0.25, lo + 0.25, la + 0.25)).area
                if a > 0:
                    cells.append((i, j, a))
        w[u] = cells
    return w


def monthly(units, loaded):
    frames = {}
    for v, (lat, lon, dates, arr, stn) in loaded.items():
        W = weights(units, lat, lon)
        rows = []
        for u, cells in W.items():
            ii = np.array([c[0] for c in cells]); jj = np.array([c[1] for c in cells]); aw = np.array([c[2] for c in cells])
            vals = arr[:, ii, jj]; ok = np.isfinite(vals)
            val = np.where(ok, vals, 0).dot(aw) / np.where(ok, 1, 0).dot(aw)
            sv = np.nan_to_num(stn[:, ii, jj]).dot(aw) / aw.sum()
            rows += [(u, y, m, val[k], sv[k]) for k, (y, m) in enumerate(dates)]
        frames[v] = pd.DataFrame(rows, columns=["unit", "year", "month", v, f"stn_{v}"])
    mon = frames[VARS[0]]
    for v in VARS[1:]:
        mon = mon.merge(frames[v], on=["unit", "year", "month"])
    mon = mon[(mon.year >= FIRST) & (mon.year <= LAST)].copy()
    mon["cld"] = mon["cld"] * 8 / 100
    mon = mon.rename(columns={"tmx": "tmax_mean_c", "tmn": "tmin_mean_c", "pre": "rain_total_mm",
                              "vap": "vapour_pressure_hpa", "cld": "cloud_mean_okta", "wet": "wet_days"})
    return mon.sort_values(["unit", "year", "month"]).reset_index(drop=True)


def seasons(mon, years_by_crop):
    mon = mon.copy(); mon["ym"] = mon.year * 12 + mon.month - 1
    out = []
    for crop, (sm, off, em) in SEASONS.items():
        for y in years_by_crop[crop]:
            a, b = (y + off) * 12 + sm - 1, y * 12 + em - 1
            g = mon[(mon.ym >= a) & (mon.ym <= b)].groupby("unit")
            assert g.size().eq(b - a + 1).all(), (crop, y)
            agg = pd.DataFrame({
                "tmax_mean_c": g.tmax_mean_c.mean(), "tmin_mean_c": g.tmin_mean_c.mean(),
                "rain_total_mm": g.rain_total_mm.sum(), "vapour_pressure_hpa": g.vapour_pressure_hpa.mean(),
                "cloud_mean_okta": g.cloud_mean_okta.mean(), "wet_days": g.wet_days.sum(),
                "cru_stations_tmx": g.stn_tmx.mean(), "cru_stations_pre": g.stn_pre.mean(),
                "cru_zero_station_months": g.apply(lambda x: int(((x.stn_tmx == 0) | (x.stn_pre == 0)).sum()),
                                                   include_groups=False)}).reset_index()
            agg.insert(1, "year", y); agg.insert(2, "crop", crop)
            agg.insert(3, "season_start", f"{y + off}-{sm:02d}"); agg.insert(4, "season_end", f"{y}-{em:02d}")
            out.append(agg)
    s = pd.concat(out).sort_values(["crop", "unit", "year"]).reset_index(drop=True)
    num = [c for c in s.columns if s[c].dtype.kind == "f"]
    s[num] = s[num].round(3)
    return s


def tidy_monthly(mon):
    mon = mon.rename(columns={c: c.replace("stn_", "cru_stations_") for c in mon.columns if c.startswith("stn_")})
    num = [c for c in mon.columns if mon[c].dtype.kind == "f"]
    mon[num] = mon[num].round(3)
    return mon


def main():
    loaded = {v: load_var(v) for v in VARS}
    dist, former = polygons()
    cd, cr = pd.read_csv(CD), pd.read_csv(CR)
    for name, polys, crops, key in [("district", dist, cd, "district"), ("former_district", former, cr, "former_district")]:
        mon = monthly(polys, loaded)
        vals = ["tmax_mean_c", "tmin_mean_c", "rain_total_mm", "vapour_pressure_hpa", "cloud_mean_okta", "wet_days"]
        assert mon[vals].isna().sum().sum() == 0
        yrs = {c: sorted(g.year.unique()) for c, g in crops.groupby("crop")}
        sea = seasons(mon, yrs).rename(columns={"unit": key})
        mon = tidy_monthly(mon).rename(columns={"unit": key})
        mon.to_csv(OUT / f"cru_monthly_{name}.csv", index=False)
        sea.to_csv(OUT / f"cru_season_{name}.csv", index=False)
        print(name, "monthly", len(mon), "season", len(sea), "units", sea[key].nunique(),
              "years", {c: (min(v), max(v)) for c, v in yrs.items()})
    pd.DataFrame([{"crop": c, "start_month": sm, "start_year": "Y-1" if off else "Y", "end_month": em, "end_year": "Y"}
                  for c, (sm, off, em) in SEASONS.items()]).to_csv(OUT / "crop_seasons.csv", index=False)


if __name__ == "__main__":
    main()
