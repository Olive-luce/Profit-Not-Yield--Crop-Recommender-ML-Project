#!/usr/bin/env python3
"""
Download every external input used to build the crop-season climate layer and to validate the dataset.

Usage:
    python fetch_external.py <package_root> <downloads_dir>

Writes (resumable; files already present are skipped) and records each file in <downloads>/manifest.json with its
URL, size, SHA-256 and access date:
  <downloads>/geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson   district polygons (geoBoundaries gbOpen ADM2)
  <downloads>/district_centroids.csv                 64 district centres computed from the polygons
  <downloads>/gsod/<year>/<WMO>099999.csv            NOAA Global Summary of the Day, stations in metadata/gsod_stations.csv, 1984-2023
  <downloads>/cru/<var>/cru_ts4.10.<decade>.<var>.dat.nc.gz
                                                     CRU TS 4.10 monthly 0.5 degree grids, 1981-2025,
                                                     variables tmx tmn pre vap cld wet
  <downloads>/faostat/Production_Crops_Livestock_E_Asia*.csv   FAOSTAT QCL bulk download (Asia), unzipped
  <downloads>/usda_psd/psd_grains_pulses.csv         USDA FAS PSD bulk file, unzipped
  <downloads>/gdhy/...                               GDHY v1.2+v1.3 (PANGAEA 10.1594/PANGAEA.909132), unzipped
  <downloads>/singha2019/<season>_BGD_2017_V1.tif    Sentinel-1 rice maps of 2017 (figshare 10.6084/m9.figshare.7873157)
  <downloads>/ocha_cod/bgd_admin_boundaries.xlsx     OCHA COD-AB P-codes (HDX cod-ab-bgd)
  <downloads>/asiariceyield4km/zenodo_11443978_latest/Version1/Data/*.tif
                                                     AsiaRiceYield4km seasonal rice yield 1995-2015 (Zenodo 11443978;
                                                     the Bangladesh Triple_* files equal those of record 6901968)
  <downloads>/mapspam/2010/spam2010V2r0_global_H_{RICE,POTA,OFIB}_A.tif
                                                     SPAM 2010 v2.0 harvested area (Harvard Dataverse 10.7910/DVN/PRFF8V)
The gridded climate and vegetation inputs have their own scripts: fetch_chirps.py (CHIRPS v3.0), fetch_era5land.py
(ERA5-Land; needs a Copernicus CDS account) and fetch_modis.py (MOD13A1, Microsoft Planetary Computer).
Needs shapely, pandas and certifi.
"""
import datetime as dt
import hashlib
import json
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import certifi
import pandas as pd
from shapely.geometry import shape

PKG, DL = (Path(a).resolve() for a in sys.argv[1:3])
UA = {"User-Agent": "dataset-validation-script/1.1"}
CTX = ssl.create_default_context(cafile=certifi.where())
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj",
      "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
CRU = "https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10"
CRU_VARS = ["tmx", "tmn", "pre", "vap", "cld", "wet"]
DECADES = ["1981.1990", "1991.2000", "2001.2010", "2011.2020", "2021.2025"]
GB_API = "https://www.geoboundaries.org/api/current/gbOpen/BGD/ADM2/"
FAOSTAT = "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_Asia.zip"
USDA = "https://apps.fas.usda.gov/psdonline/downloads/psd_grains_pulses_csv.zip"
GDHY = "https://store.pangaea.de/Publications/IizumiT_2019/gdhy_v1.2_v1.3_20190128.zip"
MANIFEST = DL / "manifest.json"
manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def record(path, url, note=""):
    rel = str(path.relative_to(DL))
    if rel not in manifest:
        manifest[rel] = {"url": url, "bytes": path.stat().st_size, "sha256": sha256(path),
                         "accessed": dt.date.today().isoformat(), "note": note}


def get(url, path, timeout=300):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        data = r.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data)


def get_retry(url, path, tries=3, note="", keep=True):
    if path.exists() and path.stat().st_size > 0:
        if keep:
            record(path, url, note)
        return "skip"
    for k in range(tries):
        try:
            get(url, path)
            if keep:
                record(path, url, note)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "404"
            time.sleep(5 * (k + 1))
        except Exception:
            time.sleep(5 * (k + 1))
    return "fail"


def unzip(zp, dest):
    with zipfile.ZipFile(zp) as z:
        z.extractall(dest)
        return z.namelist()


def geoboundaries():
    out = DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"
    meta = DL / "geoboundaries/api.json"
    if not meta.exists():
        get(GB_API, meta)
    info = json.loads(meta.read_text())
    url = info.get("simplifiedGeometryGeoJSON")
    st = get_retry(url, out, note=f"geoBoundaries gbOpen BGD ADM2, boundaryID {info.get('boundaryID')}, "
                                  f"year {info.get('boundaryYearRepresented')}, build {info.get('buildDate')}")
    record(meta, GB_API, "geoBoundaries API record")
    return st


def centroids():
    gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
    rows = []
    for f in gj["features"]:
        g = shape(f["geometry"])
        c = g.centroid if g.centroid.within(g) else g.representative_point()
        rows.append({"district": XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]),
                     "latitude": round(c.y, 4), "longitude": round(c.x, 4),
                     "centroid_inside_polygon": bool(g.centroid.within(g))})
    pd.DataFrame(rows).sort_values("district").to_csv(DL / "district_centroids.csv", index=False)


def main():
    status = {"geoboundaries": geoboundaries()}
    centroids()
    for url, zp, sub in [(FAOSTAT, DL / "faostat/Production_Crops_Livestock_E_Asia.zip", "faostat"),
                         (USDA, DL / "usda_psd/psd_grains_pulses_csv.zip", "usda_psd"),
                         (GDHY, DL / "gdhy/gdhy_v1.2_v1.3_20190128.zip", "gdhy")]:
        status[sub] = get_retry(url, zp)
        if zp.exists():
            names = unzip(zp, zp.parent)
            print(sub, "unzipped", len(names), "files")
    for name, fid in [("Aman_BGD_2017_V1.tif", 14658812), ("Aus_BGD_2017_V1.tif", 14658821), ("Boro_BGD_2017_V1.tif", 14658833)]:
        status[f"singha2019/{name}"] = get_retry(f"https://ndownloader.figshare.com/files/{fid}", DL / "singha2019" / name)
    status["ocha_cod"] = get_retry("https://data.humdata.org/dataset/401d3fae-4262-48c9-891f-461fd776d49b/resource/"
                                   "5f7e534d-9b06-442e-a706-083789bff2c9/download/bgd_admin_boundaries.xlsx",
                                   DL / "ocha_cod/bgd_admin_boundaries.xlsx")
    ary = DL / "asiariceyield4km/zenodo_11443978_latest"
    status["asiariceyield4km"] = get_retry("https://zenodo.org/records/11443978/files/Version1.zip?download=1", ary / "Version1.zip")
    if (ary / "Version1.zip").exists() and not (ary / "Version1/Data").exists():
        unzip(ary / "Version1.zip", ary)
    sp = DL / "mapspam/2010"
    want = [f"spam2010V2r0_global_H_{c}_A.tif" for c in ("RICE", "POTA", "OFIB")]
    if not all((sp / w).exists() for w in want):
        zp = sp / "spam2010V2r0_global_harv_area.geotiff.zip"
        status["mapspam2010"] = get_retry("https://dataverse.harvard.edu/api/access/datafile/3985008", zp)
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if Path(n).name in want:
                    (sp / Path(n).name).write_bytes(z.read(n))
        zp.unlink()
    for v in CRU_VARS:
        for dec in DECADES:
            fn = f"cru_ts4.10.{dec}.{v}.dat.nc.gz"
            status[f"cru/{fn}"] = get_retry(f"{CRU}/{v}/{fn}", DL / "cru" / v / fn)
        print("CRU", v, flush=True)
    st = pd.read_csv(PKG / "metadata/gsod_stations.csv")
    for _, r in st.iterrows():
        for y in range(1984, 2024):
            fid = f"{r.station_number}099999.csv"
            status[f"gsod/{y}/{fid}"] = get_retry(
                f"https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{y}/{fid}",
                DL / "gsod" / str(y) / fid, keep=False)
            time.sleep(0.1)
        print("GSOD", r["name"], flush=True)
    gsod = sorted((DL / "gsod").rglob("*.csv"))
    manifest["gsod/"] = {"url": "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/",
                         "files": len(gsod), "bytes": sum(p.stat().st_size for p in gsod),
                         "sha256_of_sorted_file_hashes": hashlib.sha256(
                             "".join(sha256(p) for p in gsod).encode()).hexdigest(),
                         "accessed": dt.date.today().isoformat()}
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    (DL / "fetch_status.json").write_text(json.dumps(status, indent=1))
    print("SUMMARY", pd.Series(status).value_counts().to_dict())


if __name__ == "__main__":
    main()
