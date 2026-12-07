#!/usr/bin/env python3
"""MODIS Terra 16-day vegetation indices (MOD13A1 v061, 500 m) summed over the rice land of each district.

Usage: python fetch_modis.py <downloads_dir> [first_date last_date]
Source: NASA LP DAAC MOD13A1 v061 cloud-optimised GeoTIFFs on Microsoft Planetary Computer (tiles h25v06 and
h26v06, which cover Bangladesh); NASA data are free of restrictions on reuse. Needs in <downloads>:
geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson and singha2019/{Boro,Aus,Aman}_BGD_2017_V1.tif.
Masks (500 m cells of the MODIS grid): rice_any = at least half of the cell is rice in one of the three 2017
seasons of Singha et al. (2019); aman and boro = at least half of the cell is rice in that season.
Valid pixel: pixel reliability 0 (good) or 1 (marginal) and NDVI not fill.
For every composite, district and mask it stores the sum of NDVI, the sum of EVI, the number of valid cells and the
number of mask cells. Writes <downloads>/modis/mod13a1_district_sums.csv and mod13a1_items.csv; each composite is
cached in <downloads>/modis/cache/ so that an interrupted run resumes.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject, transform_bounds, transform_geom
from rasterio.windows import Window, from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bbs_rows import DISTRICTS

DL = Path(sys.argv[1]).resolve()
D0, D1 = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("2000-02-01", "2025-12-31")
OUT = DL / "modis"; CACHE = OUT / "cache"; CACHE.mkdir(parents=True, exist_ok=True)
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"
TILES = ("h25v06", "h26v06")
MASKS = ("rice_any", "aman", "boro")
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
BOUNDS = (88.0, 20.5, 92.75, 26.75)


def curl_json(url, data=None):
    cmd = ["curl", "-s", "-m", "120", "--retry", "5", url]
    if data is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(data)]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


_tok = {"t": None, "at": 0}


def token():
    if _tok["t"] is None or time.time() - _tok["at"] > 1200:
        _tok["t"], _tok["at"] = curl_json(TOKEN_URL)["token"], time.time()
    return _tok["t"]


# ---- 1. list the composites
items_csv = OUT / "mod13a1_items.csv"
if not items_csv.exists():
    rows, body = [], {"collections": ["modis-13A1-061"], "bbox": list(BOUNDS), "datetime": f"{D0}T00:00:00Z/{D1}T23:59:59Z",
                      "limit": 500}
    url = STAC + "/search"
    while True:
        r = curl_json(url, body)
        for f in r["features"]:
            tile = f["id"].split(".")[2]
            if f["id"].startswith("MOD13A1") and tile in TILES:
                rows.append(dict(item=f["id"], tile=tile, start=f["properties"]["start_datetime"][:10],
                                 end=f["properties"]["end_datetime"][:10],
                                 ndvi=f["assets"]["500m_16_days_NDVI"]["href"], evi=f["assets"]["500m_16_days_EVI"]["href"],
                                 rel=f["assets"]["500m_16_days_pixel_reliability"]["href"]))
        nxt = [l for l in r.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            break
        body = nxt[0].get("body", body); url = nxt[0]["href"]
    items = pd.DataFrame(rows).drop_duplicates(["start", "tile"], keep="last").sort_values(["start", "tile"])
    items.to_csv(items_csv, index=False)
items = pd.read_csv(items_csv)
items = items[(items.start >= D0) & (items.start <= D1)]
print("composites:", items.start.nunique(), "items:", len(items), flush=True)

# ---- 2. district and mask grids for each tile window
gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
geoms = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): f["geometry"] for f in gj["features"]}
assert set(geoms) == set(DISTRICTS), set(geoms) ^ set(DISTRICTS)
share100 = {}
for crop in ("Boro", "Aus", "Aman"):
    with rasterio.open(DL / "singha2019" / f"{crop}_BGD_2017_V1.tif") as src:
        h, w = src.height // 10, src.width // 10
        a = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).astype("float32")
        share100[crop] = (np.clip(np.ma.filled(a, 0.0) / 100.0, 0, 1), src.transform * src.transform.scale(src.width / w, src.height / h), src.crs)
grids = {}
for tile in TILES:
    href = items[items.tile == tile].iloc[0].ndvi
    with rasterio.open("/vsicurl/" + href + "?" + token()) as s:
        b = transform_bounds("EPSG:4326", s.crs, *BOUNDS, densify_pts=50)
        win = from_bounds(*b, s.transform).intersection(Window(0, 0, s.width, s.height)).round_offsets().round_lengths()
        tr, crs = s.window_transform(win), s.crs
    shape = (int(win.height), int(win.width))
    dist = rasterize([(transform_geom("EPSG:4326", crs, geoms[d]), i + 1) for i, d in enumerate(DISTRICTS)],
                     out_shape=shape, transform=tr, fill=0, dtype="int16")
    sh = {}
    for crop, (arr, t100, c100) in share100.items():
        dst = np.zeros(shape, "float32")
        reproject(arr, dst, src_transform=t100, src_crs=c100, dst_transform=tr, dst_crs=crs, resampling=Resampling.average)
        sh[crop] = dst
    masks = {"rice_any": np.maximum.reduce([sh["Boro"], sh["Aus"], sh["Aman"]]) >= 0.5,
             "aman": sh["Aman"] >= 0.5, "boro": sh["Boro"] >= 0.5}
    grids[tile] = dict(win=win, dist=dist, masks=masks)
    print(tile, "window", win, "district cells", int((dist > 0).sum()),
          {m: int((v & (dist > 0)).sum()) for m, v in masks.items()}, flush=True)
np.savez_compressed(OUT / "mask_cells.npz", **{f"{t}_{m}": (grids[t]["masks"][m] & (grids[t]["dist"] > 0)) for t in TILES for m in MASKS},
                    **{f"{t}_dist": grids[t]["dist"] for t in TILES})


# ---- 3. sums per composite
def read(href, win):
    for attempt in range(8):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"):
                with rasterio.open("/vsicurl/" + href + "?" + token()) as s:
                    return s.read(1, window=win)
        except Exception as e:
            err = e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{href}: {err}")


def composite(start):
    c = CACHE / f"{start}.npy"
    if c.exists():
        return start, np.load(c)
    acc = np.zeros((len(MASKS), len(DISTRICTS) + 1, 4))          # sum ndvi, sum evi, n valid, n mask
    for r in items[items.start == start].itertuples():
        g = grids[r.tile]
        ndvi = read(r.ndvi, g["win"]); evi = read(r.evi, g["win"]); rel = read(r.rel, g["win"])
        ok = ((rel == 0) | (rel == 1)) & (ndvi > -3000)
        for k, m in enumerate(MASKS):
            sel = g["masks"][m] & (g["dist"] > 0)
            d = g["dist"][sel]; v = ok[sel]
            acc[k, :, 3] += np.bincount(d, minlength=len(DISTRICTS) + 1)
            acc[k, :, 2] += np.bincount(d[v], minlength=len(DISTRICTS) + 1)
            acc[k, :, 0] += np.bincount(d[v], weights=ndvi[sel][v] / 1e4, minlength=len(DISTRICTS) + 1)
            acc[k, :, 1] += np.bincount(d[v], weights=evi[sel][v] / 1e4, minlength=len(DISTRICTS) + 1)
    np.save(c, acc)
    return start, acc


starts = sorted(items.start.unique())
t0 = time.time()
res = []
with ThreadPoolExecutor(6) as ex:
    for i, out in enumerate(ex.map(composite, starts)):
        res.append(out)
        if i % 25 == 0:
            print(f"{i + 1}/{len(starts)} composites, {time.time() - t0:.0f} s", flush=True)
rows = []
for start, acc in res:
    for k, m in enumerate(MASKS):
        for i, d in enumerate(DISTRICTS):
            s = acc[k, i + 1]
            rows.append(dict(start=start, district=d, mask=m, ndvi_sum=round(s[0], 4), evi_sum=round(s[1], 4),
                             n_valid=int(s[2]), n_mask=int(s[3])))
pd.DataFrame(rows).to_csv(OUT / "mod13a1_district_sums.csv", index=False)
print("written", len(rows), "rows", flush=True)
