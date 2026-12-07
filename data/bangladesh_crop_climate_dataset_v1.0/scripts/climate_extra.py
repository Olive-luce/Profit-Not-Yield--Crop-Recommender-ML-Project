#!/usr/bin/env python3
"""Finer climate layers for the 64 districts and the 23 former districts: CHIRPS v3.0 precipitation and ERA5-Land.

Usage: python climate_extra.py <out_dir> <downloads_dir> <crops_district.csv> <crops_former_district.csv>

CHIRPS v3.0 (0.05 degree; <downloads>/chirps3/chirps3_{monthly,pentad}_bgd.npz from fetch_chirps.py):
  monthly  rain_total_mm
  season   rain_total_mm, rain_max_pentad_mm (wettest pentad), dry_pentads (pentads below 5 mm)
ERA5-Land (0.1 degree; <downloads>/era5land/era5land_{monthly,diurnal}_bgd.npz from fetch_era5land.py), when present:
  monthly  t2m_mean_c; tmax_diurnal_c and tmin_diurnal_c (highest and lowest hour of the month's mean diurnal cycle
           of 2 m temperature); rh_mean_pct and vpd_mean_hpa (from monthly mean 2 m temperature and dew point);
           rain_total_mm, solar_mj_m2_day, soil_moisture_m3m3 (volumetric water, 0-7 cm)
  season   means over the season window; rain summed
Unit values are means of the grid cells overlapping the unit, weighted by overlap area (sea cells excluded), as for
the CRU TS layer; former districts are the union of their present districts. Season windows: metadata/crop_seasons.csv.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).parent))
from bbs_rows import REGIONS, DISTRICTS

OUT, DL, CD, CR = (Path(a).resolve() for a in sys.argv[1:5])
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar",
      "Netrakona": "Netrokona"}
SEASONS = {"Aus": (4, 0, 8), "Aman": (7, 0, 11), "Boro": (12, -1, 5), "Jute": (3, 0, 9), "Potato": (11, -1, 3)}
FIRST, LAST = 1982, 2025


def polygons():
    gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
    dist = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): shape(f["geometry"]) for f in gj["features"]}
    assert set(dist) == set(DISTRICTS), set(dist) ^ set(DISTRICTS)
    return dist, {r: unary_union([dist[d] for d in ds]) for r, ds in REGIONS.items()}


def weights(polys, lat, lon, half):
    """{unit: (row index, column index, overlap area)} for a regular grid with cell centres lat x lon."""
    cells = [box(lo - half, la - half, lo + half, la + half) for la in lat for lo in lon]
    tree = STRtree(cells)
    w = {}
    for u, pg in polys.items():
        idx = tree.query(pg, predicate="intersects")
        a = np.array([pg.intersection(cells[k]).area for k in idx])
        keep = a > 0
        idx, a = idx[keep], a[keep]
        w[u] = (idx // len(lon), idx % len(lon), a)
    return w


def unit_series(arr, W):
    """arr (time, lat, lon) with NaN at sea -> {unit: area-weighted mean series}"""
    out = {}
    for u, (ii, jj, aw) in W.items():
        v = arr[:, ii, jj]; ok = np.isfinite(v)
        out[u] = np.where(ok, v, 0).dot(aw) / np.where(ok, 1, 0).dot(aw)
    return out


def season_windows(years_by_crop):
    for crop, (sm, off, em) in SEASONS.items():
        for y in years_by_crop.get(crop, []):
            yield crop, y, (y + off) * 12 + sm - 1, y * 12 + em - 1, f"{y + off}-{sm:02d}", f"{y}-{em:02d}"


# ------------------------------------------------------------------------------------------------- CHIRPS v3.0
def chirps(polys, key, years_by_crop):
    z = np.load(DL / "chirps3/chirps3_monthly_bgd.npz")
    m = np.where(z["data"] < -9000, np.nan, z["data"]).astype("float64")
    per = [tuple(map(int, p.split("-"))) for p in z["period"]]
    W = weights(polys, z["lat"], z["lon"], 0.025)
    ser = unit_series(m, W)
    mon = pd.DataFrame([(u, y, mo, ser[u][k]) for u in polys for k, (y, mo) in enumerate(per)],
                       columns=[key, "year", "month", "rain_total_mm"])
    mon = mon[(mon.year >= FIRST) & (mon.year <= LAST)].reset_index(drop=True)
    pent = None
    pf = DL / "chirps3/chirps3_pentad_bgd.npz"
    if pf.exists():
        zp = np.load(pf)
        p = np.where(zp["data"] < -9000, np.nan, zp["data"]).astype("float64")
        sp = unit_series(p, W)
        pper = [tuple(map(int, s.split("-"))) for s in zp["period"]]
        pent = pd.DataFrame([(u, y, mo, k, sp[u][i]) for u in polys for i, (y, mo, k) in enumerate(pper)],
                            columns=[key, "year", "month", "pentad", "rain_mm"])
        pent["ym"] = pent.year * 12 + pent.month - 1
    mon["ym"] = mon.year * 12 + mon.month - 1
    rows = []
    for crop, y, a, b, s0, s1 in season_windows(years_by_crop):
        g = mon[(mon.ym >= a) & (mon.ym <= b)].groupby(key)
        assert g.size().eq(b - a + 1).all(), (crop, y)
        agg = pd.DataFrame({"rain_total_mm": g.rain_total_mm.sum()})
        if pent is not None:
            gp = pent[(pent.ym >= a) & (pent.ym <= b)].groupby(key)
            agg["rain_max_pentad_mm"] = gp.rain_mm.max()
            agg["dry_pentads"] = gp.rain_mm.apply(lambda s: int((s < 5).sum()))
        agg = agg.reset_index()
        agg.insert(1, "year", y); agg.insert(2, "crop", crop); agg.insert(3, "season_start", s0); agg.insert(4, "season_end", s1)
        rows.append(agg)
    sea = pd.concat(rows).sort_values(["crop", key, "year"]).reset_index(drop=True)
    return mon.drop(columns="ym"), sea


# ------------------------------------------------------------------------------------------------- ERA5-Land
def era5land(polys, key, years_by_crop):
    E = DL / "era5land"
    zm = np.load(E / "era5land_monthly_bgd.npz"); zd = np.load(E / "era5land_diurnal_bgd.npz")
    W = weights(polys, zm["lat"], zm["lon"], 0.05)
    per = [tuple(map(int, p.split("-"))) for p in zm["period"]]
    assert list(zd["period"]) == list(zm["period"])
    mon = pd.DataFrame([(u, y, mo) for u in polys for (y, mo) in per], columns=[key, "year", "month"])
    for v, src in [("t2m", zm), ("d2m", zm), ("tp", zm), ("ssrd", zm), ("swvl1", zm), ("tmax", zd), ("tmin", zd)]:
        sv = unit_series(src[v].astype("float64"), W)
        mon[v] = np.concatenate([sv[u] for u in polys])
    mon["dim"] = [pd.Period(f"{y}-{m:02d}").days_in_month for y, m in zip(mon.year, mon.month)]
    t, td = mon.t2m - 273.15, mon.d2m - 273.15
    es = 6.1078 * np.exp(17.27 * t / (t + 237.3)); ea = 6.1078 * np.exp(17.27 * td / (td + 237.3))
    mon["t2m_mean_c"] = t; mon["tmax_diurnal_c"] = mon.tmax - 273.15; mon["tmin_diurnal_c"] = mon.tmin - 273.15
    mon["rh_mean_pct"] = 100 * ea / es; mon["vpd_mean_hpa"] = es - ea
    mon["rain_total_mm"] = mon.tp * 1000 * mon.dim                       # mean daily accumulation x days
    mon["solar_mj_m2_day"] = mon.ssrd / 1e6
    mon["soil_moisture_m3m3"] = mon.swvl1
    cols = ["t2m_mean_c", "tmax_diurnal_c", "tmin_diurnal_c", "rh_mean_pct", "vpd_mean_hpa", "rain_total_mm",
            "solar_mj_m2_day", "soil_moisture_m3m3"]
    mon = mon[[key, "year", "month"] + cols]
    mon = mon[(mon.year >= FIRST) & (mon.year <= LAST)].reset_index(drop=True)
    mon["ym"] = mon.year * 12 + mon.month - 1
    rows = []
    for crop, y, a, b, s0, s1 in season_windows(years_by_crop):
        gm = mon[(mon.ym >= a) & (mon.ym <= b)].groupby(key)
        assert gm.size().eq(b - a + 1).all(), (crop, y)
        agg = gm[[c for c in cols if c != "rain_total_mm"]].mean()
        agg["rain_total_mm"] = gm.rain_total_mm.sum()
        agg = agg[cols].reset_index()
        agg.insert(1, "year", y); agg.insert(2, "crop", crop); agg.insert(3, "season_start", s0); agg.insert(4, "season_end", s1)
        rows.append(agg)
    sea = pd.concat(rows).sort_values(["crop", key, "year"]).reset_index(drop=True)
    return mon.drop(columns="ym"), sea


def tidy(df):
    num = [c for c in df.columns if df[c].dtype.kind == "f"]
    df[num] = df[num].round(3)
    return df


def main():
    dist, former = polygons()
    cd, cr = pd.read_csv(CD), pd.read_csv(CR)
    have_era = (DL / "era5land/era5land_diurnal_bgd.npz").exists() and (DL / "era5land/era5land_monthly_bgd.npz").exists()
    for name, polys, crops, key in [("district", dist, cd, "district"), ("former_district", former, cr, "former_district")]:
        yrs = {c: sorted(g.year.unique()) for c, g in crops.groupby("crop")}
        mon, sea = chirps(polys, key, yrs)
        assert mon.rain_total_mm.notna().all()
        tidy(mon).to_csv(OUT / f"chirps_monthly_{name}.csv", index=False)
        tidy(sea).to_csv(OUT / f"chirps_season_{name}.csv", index=False)
        print(name, "CHIRPS monthly", len(mon), "season", len(sea), "pentad metrics", "rain_max_pentad_mm" in sea)
        if have_era:
            mon, sea = era5land(polys, key, yrs)
            tidy(mon).to_csv(OUT / f"era5land_monthly_{name}.csv", index=False)
            tidy(sea).to_csv(OUT / f"era5land_season_{name}.csv", index=False)
            print(name, "ERA5-Land monthly", len(mon), "season", len(sea))
        else:
            print("ERA5-Land files not found; skipped")


if __name__ == "__main__":
    main()
