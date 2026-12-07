#!/usr/bin/env python3
"""Download the Bangladesh window of CHIRPS v3.0 monthly and pentadal precipitation (final), 1981-2025.

Usage: python fetch_chirps.py <downloads_dir> [first_year last_year]
Source: Climate Hazards Center, https://data.chc.ucsb.edu/products/CHIRPS/v3.0/{monthly,pentads}/global/cogs/
(public domain / CC BY 4.0). Each cloud-optimised GeoTIFF is read only over 88.0-92.75 E, 20.5-26.75 N
(95 x 125 cells of 0.05 degrees). Writes <downloads>/chirps3/chirps3_monthly_bgd.npz and chirps3_pentad_bgd.npz
(arrays mm, -9999 = sea; keys: data, period, lon, lat) and a log of the files read. Each window is cached in
<downloads>/chirps3/cache/ so that an interrupted run resumes; three requests at a time.
"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import from_bounds

DL = Path(sys.argv[1]).resolve()
Y0, Y1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1981, 2025)
OUT = DL / "chirps3"; OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0"
BOUNDS = (88.0, 20.5, 92.75, 26.75)


CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)


def read(url):
    c = CACHE / (url.rsplit("/", 1)[1] + ".npz")
    if c.exists():
        z = np.load(c)
        return z["a"], rasterio.Affine(*z["t"])
    for attempt in range(8):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"):
                with rasterio.open("/vsicurl/" + url) as s:
                    w = from_bounds(*BOUNDS, s.transform).round_offsets().round_lengths()
                    a = s.read(1, window=w).astype("float32")
                    t = s.window_transform(w)
            np.savez_compressed(c, a=a, t=np.array(t[:6]))
            return a, t
        except Exception as e:                                  # network hiccup: wait and retry
            err = e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{url}: {err}")


def fetch(kind, periods, urls):
    done = OUT / f"chirps3_{kind}_bgd.npz"
    if done.exists() and list(np.load(done)["period"]) == periods:
        print(kind, "already complete", flush=True)
        return
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(read, urls))
    data = np.stack([a for a, _ in res])
    t = res[0][1]
    lon = t.c + (np.arange(data.shape[2]) + 0.5) * t.a
    lat = t.f + (np.arange(data.shape[1]) + 0.5) * t.e
    np.savez_compressed(OUT / f"chirps3_{kind}_bgd.npz", data=data, period=np.array(periods), lon=lon, lat=lat)
    (OUT / f"chirps3_{kind}_files.txt").write_text("\n".join(urls) + "\n")
    print(kind, data.shape, "written", flush=True)


months = [(y, m) for y in range(Y0, Y1 + 1) for m in range(1, 13)]
fetch("monthly", [f"{y}-{m:02d}" for y, m in months],
      [f"{BASE}/monthly/global/cogs/chirps-v3.0.{y}.{m:02d}.cog" for y, m in months])
pents = [(y, m, p) for y, m in months for p in range(1, 7)]
fetch("pentad", [f"{y}-{m:02d}-{p}" for y, m, p in pents],
      [f"{BASE}/pentads/global/cogs/chirps-v3.0.{y}.{m:02d}.{p}.cog" for y, m, p in pents])
