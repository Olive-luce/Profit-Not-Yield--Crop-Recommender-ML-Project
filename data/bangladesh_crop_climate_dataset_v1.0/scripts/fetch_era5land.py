#!/usr/bin/env python3
"""Download ERA5-Land for Bangladesh (88.0-92.75 E, 20.5-26.75 N, 0.1 degree) from the Copernicus Climate Data Store.

Usage: python fetch_era5land.py <downloads_dir> [first_year last_year]
Needs a CDS account and ~/.cdsapirc (url and key), and the ERA5-Land licence accepted on the dataset pages.
Requests:
  reanalysis-era5-land-monthly-means (monthly_averaged_reanalysis): 2m_temperature, 2m_dewpoint_temperature,
      total_precipitation, surface_solar_radiation_downwards, volumetric_soil_water_layer_1; one request.
  reanalysis-era5-land-monthly-means (monthly_averaged_reanalysis_by_hour_of_day): 2m_temperature at each of the
      24 hours, in blocks of 11 years; the maximum and minimum of each month's mean diurnal cycle are taken here.
Writes <downloads>/era5land/raw/*.nc and the combined arrays era5land_monthly_bgd.npz (keys: t2m, d2m, tp, ssrd,
swvl1, period, lat, lon; ERA5-Land units: K, m per day, J m-2 per day, m3 m-3) and era5land_diurnal_bgd.npz (keys:
tmax, tmin in K, period, lat, lon). ERA5-Land: Munoz-Sabater et al. (2021), CC BY 4.0.

"""
import sys, time, zipfile, io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

DL = Path(sys.argv[1]).resolve()
Y0, Y1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1982, 2025)
E = DL / "era5land"; RAW = E / "raw"; RAW.mkdir(parents=True, exist_ok=True)
AREA = [26.75, 88.0, 20.5, 92.75]                      # N, W, S, E
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]


def client():
    import cdsapi
    return cdsapi.Client(quiet=True, progress=False)


def get(name, req, target):
    if target.exists() and target.stat().st_size > 0:
        return target
    tmp = target.with_suffix(".part")
    client().retrieve(name, req, str(tmp))
    b = tmp.read_bytes()
    if b[:2] == b"PK":                                  # zipped netCDF
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            nc = [n for n in z.namelist() if n.endswith(".nc")]
            assert len(nc) == 1, z.namelist()
            target.write_bytes(z.read(nc[0]))
        tmp.unlink()
    else:
        tmp.rename(target)
    print("got", target.name, flush=True)
    return target


def read_nc(path, var_names):
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        lat = ds["latitude"][:].astype(float); lon = ds["longitude"][:].astype(float)
        tname = next(t for t in ("valid_time", "time", "date") if t in ds.variables)
        tv = ds[tname]
        if tname == "date":                              # yyyymmdd integers
            dates = [f"{int(x) // 10000:04d}-{int(x) // 100 % 100:02d}-{int(x) % 100:02d}" for x in tv[:]]
        else:
            dts = netCDF4.num2date(tv[:], tv.units, only_use_cftime_datetimes=False)
            dates = [f"{d.year:04d}-{d.month:02d}-{d.day:02d}" for d in dts]
        out = {}
        for v in var_names:
            name = v if v in ds.variables else next(k for k in ds.variables if ds[k].ndim == 3)
            out[v] = np.ma.filled(ds[name][:].astype("float32"), np.nan)
    return lat, lon, dates, out


monthly = get("reanalysis-era5-land-monthly-means",
              {"product_type": ["monthly_averaged_reanalysis"],
               "variable": ["2m_temperature", "2m_dewpoint_temperature", "total_precipitation",
                            "surface_solar_radiation_downwards", "volumetric_soil_water_layer_1"],
               "year": [str(y) for y in range(Y0, Y1 + 1)], "month": MONTHS, "time": ["00:00"],
               "area": AREA, "data_format": "netcdf", "download_format": "unarchived"},
              RAW / f"era5land_monthly_{Y0}_{Y1}.nc")


def diurnal(job):
    """Monthly mean 2 m temperature at each hour of the day (UTC) for the years ys."""
    ys, tag = job
    req = {"product_type": ["monthly_averaged_reanalysis_by_hour_of_day"], "variable": ["2m_temperature"],
           "year": [str(y) for y in ys], "month": MONTHS, "time": [f"{k:02d}:00" for k in range(24)], "area": AREA,
           "data_format": "netcdf", "download_format": "unarchived"}
    for attempt in range(30):
        try:
            return get("reanalysis-era5-land-monthly-means", req, RAW / f"era5land_t2m_by_hour_{tag}.nc")
        except Exception as e:                       # the CDS limits queued requests per user and dataset
            if "queued requests" in str(e) or "rejected" in str(e):
                time.sleep(60)
                continue
            raise
    raise RuntimeError(f"ERA5-Land diurnal {tag}: still rejected")


blocks = [(range(y, min(y + 11, Y1 + 1)), f"{y}_{min(y + 10, Y1)}") for y in range(Y0, Y1 + 1, 11)]
with ThreadPoolExecutor(2) as ex:
    dfiles = list(ex.map(diurnal, blocks))

lat, lon, dates, m = read_nc(monthly, ["t2m", "d2m", "tp", "ssrd", "swvl1"])
np.savez_compressed(E / "era5land_monthly_bgd.npz", period=np.array([d[:7] for d in dates]), lat=lat, lon=lon, **m)
# maximum and minimum of the mean diurnal cycle of each month (hours in UTC; the cycle has no date boundary)
import netCDF4
tx, tn, per = [], [], []
for f in dfiles:
    with netCDF4.Dataset(f) as ds:
        tname = "valid_time" if "valid_time" in ds.variables else "time"
        t = netCDF4.num2date(ds[tname][:], ds[tname].units, only_use_cftime_datetimes=False)
        a = np.ma.filled(ds["t2m"][:].astype("float32"), np.nan)
        assert np.allclose(ds["latitude"][:], lat) and np.allclose(ds["longitude"][:], lon)
    keys = np.array([f"{d.year:04d}-{d.month:02d}" for d in t])
    for k in sorted(set(keys)):
        sel = keys == k
        assert sel.sum() == 24, (k, sel.sum())
        tx.append(np.nanmax(a[sel], axis=0)); tn.append(np.nanmin(a[sel], axis=0)); per.append(k)
np.savez_compressed(E / "era5land_diurnal_bgd.npz", tmax=np.stack(tx), tmin=np.stack(tn), period=np.array(per), lat=lat, lon=lon)
print("monthly", m["t2m"].shape, "diurnal", len(per), "months", flush=True)
