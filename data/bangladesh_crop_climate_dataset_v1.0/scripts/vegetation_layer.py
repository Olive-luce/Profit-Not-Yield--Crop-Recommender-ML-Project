#!/usr/bin/env python3
"""MODIS vegetation indices for the 64 districts and the 23 former districts: 16-day values and crop-season values.

Usage: python vegetation_layer.py <out_dir> <downloads_dir> <crops_district.csv> <crops_former_district.csv>
Input: <downloads>/modis/mod13a1_district_sums.csv from fetch_modis.py (MOD13A1 v061, 500 m, sums of NDVI and EVI
over the valid cells of three rice masks in each district). Former-district values pool the cells of their
districts.
16-day file: composite start date, unit, mask, ndvi_mean, evi_mean, valid_share (valid cells / mask cells; clouds
lower it), mask_cells.
Season file, one row per crop record: the mask of the crop (aman for Aman, boro for Boro, rice_any for Aus, jute and
potato), and over the composites starting within the season window with valid_share >= 0.1: ndvi_max, ndvi_mean,
evi_max, evi_mean, n_composites (used) and n_composites_window. Seasons starting before March 2000 are empty.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bbs_rows import REGIONS

OUT, DL, CD, CR = (Path(a).resolve() for a in sys.argv[1:5])
SEASONS = {"Aus": (4, 0, 8), "Aman": (7, 0, 11), "Boro": (12, -1, 5), "Jute": (3, 0, 9), "Potato": (11, -1, 3)}
MASK = {"Aman": "aman", "Boro": "boro", "Aus": "rice_any", "Jute": "rice_any", "Potato": "rice_any"}
MIN_VALID = 0.1
d2r = {d: r for r, ds in REGIONS.items() for d in ds}

s = pd.read_csv(DL / "modis/mod13a1_district_sums.csv")
s_former = s.assign(former_district=s.district.map(d2r)).groupby(["start", "former_district", "mask"])[
    ["ndvi_sum", "evi_sum", "n_valid", "n_mask"]].sum().reset_index()


def means(df, key):
    df = df.copy()
    df["ndvi_mean"] = (df.ndvi_sum / df.n_valid.where(df.n_valid > 0)).round(4)
    df["evi_mean"] = (df.evi_sum / df.n_valid.where(df.n_valid > 0)).round(4)
    df["valid_share"] = (df.n_valid / df.n_mask.where(df.n_mask > 0)).round(4)
    return df.rename(columns={"n_mask": "mask_cells"})[["start", key, "mask", "ndvi_mean", "evi_mean", "valid_share", "mask_cells"]]


def seasons(v, key, crops):
    v = v.copy(); d = pd.to_datetime(v.start); v["ym"] = d.dt.year * 12 + d.dt.month - 1
    first = pd.Timestamp(v.start.min()); first_ok = first.year * 12 + first.month      # first full month
    rows = []
    for crop, g in crops.groupby("crop"):
        sm, off, em = SEASONS[crop]
        vm = v[v["mask"] == MASK[crop]]
        for y in sorted(g.year.unique()):
            a, b = (y + off) * 12 + sm - 1, y * 12 + em - 1
            w = vm[(vm.ym >= a) & (vm.ym <= b)]
            nwin = w.groupby(key).size()
            ok = w[w.valid_share >= MIN_VALID].groupby(key)
            agg = pd.DataFrame({"ndvi_max": ok.ndvi_mean.max(), "ndvi_mean": ok.ndvi_mean.mean(),
                                "evi_max": ok.evi_mean.max(), "evi_mean": ok.evi_mean.mean(),
                                "n_composites": ok.size()}).reindex(sorted(v[key].unique()))
            agg["n_composites_window"] = nwin.reindex(agg.index).fillna(0).astype(int)
            agg["n_composites"] = agg.n_composites.fillna(0).astype(int)
            if a < first_ok:
                agg[["ndvi_max", "ndvi_mean", "evi_max", "evi_mean"]] = np.nan
                agg[["n_composites", "n_composites_window"]] = 0
            agg = agg.rename_axis(key).reset_index()
            agg.insert(1, "year", y); agg.insert(2, "crop", crop); agg.insert(3, "mask", MASK[crop])
            agg.insert(4, "season_start", f"{y + off}-{sm:02d}"); agg.insert(5, "season_end", f"{y}-{em:02d}")
            rows.append(agg)
    out = pd.concat(rows)
    out = out.merge(crops[[key, "crop", "year"]], on=[key, "crop", "year"])          # one row per crop record
    num = ["ndvi_max", "ndvi_mean", "evi_max", "evi_mean"]
    out[num] = out[num].round(4)
    return out.sort_values(["crop", key, "year"]).reset_index(drop=True)


for name, df, key, crops in [("district", s, "district", pd.read_csv(CD)), ("former_district", s_former, "former_district", pd.read_csv(CR))]:
    v = means(df, key).sort_values([key, "mask", "start"]).reset_index(drop=True)
    v.to_csv(OUT / f"modis_vi_{name}.csv", index=False)
    sea = seasons(v, key, crops)
    sea.to_csv(OUT / f"modis_season_{name}.csv", index=False)
    print(name, "16-day rows", len(v), "composites", v.start.nunique(), "season rows", len(sea),
          "with values", int(sea.ndvi_max.notna().sum()))
