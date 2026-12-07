#!/usr/bin/env python3
"""Write croissant.json (MLCommons Croissant 1.0 metadata) at the package root and check it with mlcroissant.

Usage: python make_croissant.py <package_root>
"""
import hashlib, json, sys
from pathlib import Path
import pandas as pd

PKG = Path(sys.argv[1]).resolve()
TITLE = "A Multi-Decadal Subnational Crop-Climate Dataset for Machine Learning-Based Yield Prediction in Bangladesh"
DOI = "https://doi.org/10.5281/zenodo.24686153"
CONTEXT = {
    "@language": "en", "@vocab": "https://schema.org/", "citeAs": "cr:citeAs", "column": "cr:column",
    "conformsTo": "dct:conformsTo", "cr": "http://mlcommons.org/croissant/", "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"}, "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/", "examples": {"@id": "cr:examples", "@type": "@json"}, "extract": "cr:extract",
    "field": "cr:field", "fileProperty": "cr:fileProperty", "fileObject": "cr:fileObject", "fileSet": "cr:fileSet",
    "format": "cr:format", "includes": "cr:includes", "isLiveDataset": "cr:isLiveDataset", "jsonPath": "cr:jsonPath",
    "key": "cr:key", "md5": "cr:md5", "parentField": "cr:parentField", "path": "cr:path", "recordSet": "cr:recordSet",
    "references": "cr:references", "regex": "cr:regex", "repeated": "cr:repeated", "replace": "cr:replace",
    "sc": "https://schema.org/", "separator": "cr:separator", "source": "cr:source", "subField": "cr:subField",
    "transform": "cr:transform", "samplingRate": "cr:samplingRate", "equivalentProperty": "cr:equivalentProperty"}
dd = pd.read_csv(PKG / "metadata/data_dictionary.csv")


def desc(col):
    for r in dd.itertuples():
        if col in [c.strip() for c in str(r.column).replace("/", ",").split(",")]:
            return f"{r.description}" + (f" ({r.unit})" if isinstance(r.unit, str) and r.unit else "")
    return col.replace("_", " ")


def dtype(s):
    if s.dtype == bool:
        return "sc:Boolean"
    if s.dtype.kind in "iu":
        return "sc:Integer"
    if s.dtype.kind == "f":
        return "sc:Float" if s.notna().any() else "sc:Text"
    return "sc:Text"


FILES = [("crops_district", "data/crops_district.csv", ["district", "crop", "year"], "Area, production and yield by district (64), crop and harvest year"),
         ("crops_former_district", "data/crops_former_district.csv", ["former_district", "crop", "year"], "Area, production and yield by former district (23), crop and harvest year"),
         ("cru_season_district", "data/cru_season_district.csv", ["district", "crop", "year"], "CRU TS 4.10 climate over the season of each district crop record"),
         ("cru_season_former_district", "data/cru_season_former_district.csv", ["former_district", "crop", "year"], "CRU TS 4.10 climate over the season of each former-district crop record"),
         ("cru_monthly_district", "data/cru_monthly_district.csv", ["district", "year", "month"], "CRU TS 4.10 monthly climate by district, 1982-2025"),
         ("districts", "metadata/districts.csv", ["district"], "District codes: former district, division, OCHA P-codes, geoBoundaries ID"),
         ("chirps_season_district", "data/chirps_season_district.csv", ["district", "crop", "year"], "CHIRPS v3.0 precipitation over the season of each district crop record"),
         ("chirps_monthly_district", "data/chirps_monthly_district.csv", ["district", "year", "month"], "CHIRPS v3.0 monthly precipitation by district, 1982-2025"),
         ("era5land_season_district", "data/era5land_season_district.csv", ["district", "crop", "year"], "ERA5-Land climate over the season of each district crop record"),
         ("era5land_monthly_district", "data/era5land_monthly_district.csv", ["district", "year", "month"], "ERA5-Land monthly climate by district, 1982-2025"),
         ("modis_season_district", "data/modis_season_district.csv", ["district", "crop", "year"], "MODIS NDVI and EVI over the rice land of each district during the season of each crop record"),
         ("modis_vi_district", "data/modis_vi_district.csv", ["district", "mask", "start"], "MODIS 16-day NDVI and EVI by district and rice mask, 2000-2025")]
FILES = [f for f in FILES if (PKG / f[1]).exists()]
dist, rsets = [], []
for rid, path, key, d in FILES:
    p = PKG / path
    dist.append({"@type": "cr:FileObject", "@id": rid + "_file", "name": p.name, "contentUrl": path,
                 "encodingFormat": "text/csv", "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    df = pd.read_csv(p)
    fields = [{"@type": "cr:Field", "@id": f"{rid}/{c}", "name": c, "description": desc(c), "dataType": dtype(df[c]),
               "source": {"fileObject": {"@id": rid + "_file"}, "extract": {"column": c}}} for c in df.columns]
    rsets.append({"@type": "cr:RecordSet", "@id": rid, "name": rid, "description": d,
                  "key": [{"@id": f"{rid}/{k}"} for k in key], "field": fields})
meta = {"@context": CONTEXT, "@type": "sc:Dataset", "name": "bangladesh_crop_climate", "alternateName": TITLE,
        "description": ("Area, production and yield of Aus, Aman and Boro rice, jute and potato for the 64 districts "
                        "(2004-2006 to 2025) and 23 former districts (1983-2025) of Bangladesh, extracted from "
                        "Bangladesh Bureau of Statistics publications with source edition, table and page for every "
                        "value, paired with crop-season climate (CRU TS 4.10, CHIRPS v3.0, ERA5-Land) and MODIS vegetation indices."),
        "conformsTo": "http://mlcommons.org/croissant/1.0", "license": "https://creativecommons.org/licenses/by/4.0/",
        "url": DOI, "version": "1.0.0", "datePublished": "2026",
        "citeAs": f"Ifty, R. A., Ifaz, N. S. & Shikder, S. H. {TITLE}. Zenodo (2026). {DOI}",
        "creator": [{"@type": "sc:Person", "name": n} for n in ("Rashedul Arefin Ifty", "Nasif Shahriar Ifaz", "Sabrina Hoque Shikder")],
        "keywords": ["crop yield", "Bangladesh", "subnational statistics", "climate", "machine learning", "rice"],
        "distribution": dist, "recordSet": rsets}
(PKG / "croissant.json").write_text(json.dumps(meta, indent=1))
try:
    import mlcroissant as mlc
    ds = mlc.Dataset(jsonld=str(PKG / "croissant.json"))
    n = sum(1 for _ in ds.records(record_set="crops_district"))
    print("croissant.json valid; crops_district records read:", n)
except ImportError:
    print("croissant.json written (mlcroissant not installed, not checked)")
