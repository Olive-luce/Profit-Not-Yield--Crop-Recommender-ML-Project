#!/usr/bin/env python3
"""Rebuild the whole dataset from the BBS PDF files and the public climate and validation inputs.

Usage: python run_all.py <package_root> <work_dir> <downloads_dir>
  <package_root>  repository folder (needs metadata/sources.csv); data/, metadata/, validation/ are rewritten
  <work_dir>      folder for the downloaded PDFs, their text and intermediate files
  <downloads_dir> folder written by the fetch_* scripts
Steps: fetch_sources, extract45, checks45, build45, extract_yb, merge_yb, assemble, climate_layer, climate_extra,
vegetation_layer, validate_new, validate_climate_new, validate_satellite, validate_gridded, benchmark, package,
make_figures, make_numbers, make_croissant, checksums.
The downloads come from fetch_external.py (CRU TS, GSOD, FAOSTAT, USDA, GDHY, geoBoundaries, OCHA, Sentinel-1 rice
maps, AsiaRiceYield4km, SPAM 2010), fetch_chirps.py, fetch_era5land.py (needs a Copernicus CDS account) and
fetch_modis.py.
The line ranges used for the 45 Years book refer to the file with the checksum in metadata/sources.csv, converted
with poppler pdftotext 26.11.
"""
import subprocess, sys
from pathlib import Path

PKG, WORK, DL = (Path(a).resolve() for a in sys.argv[1:4])
S = Path(__file__).resolve().parent
WORK.mkdir(parents=True, exist_ok=True); (WORK / "out").mkdir(exist_ok=True)
py = sys.executable


def run(script, *args):
    print(f"--- {script}", flush=True)
    subprocess.run([py, str(S / script), *map(str, args)], check=True)


run("fetch_sources.py", PKG, WORK)
run("extract45.py", WORK / "BBS45Y.txt", WORK / "raw45.csv")
run("checks45.py", WORK / "BBS45Y.txt", WORK / "raw45.csv")
run("build45.py", WORK / "raw45.csv", WORK / "clean45.csv", WORK / "corrections45.csv")
run("extract_yb.py", WORK, WORK / "raw_yb.csv")
run("merge_yb.py", WORK / "raw_yb.csv", WORK / "yb_best.csv")
run("assemble.py", WORK / "clean45.csv", WORK / "yb_best.csv", WORK / "out", WORK / "raw45.csv")
run("climate_layer.py", WORK / "out", DL, WORK / "out/crops_district.csv", WORK / "out/crops_former_district.csv")
run("climate_extra.py", WORK / "out", DL, WORK / "out/crops_district.csv", WORK / "out/crops_former_district.csv")
run("vegetation_layer.py", WORK / "out", DL, WORK / "out/crops_district.csv", WORK / "out/crops_former_district.csv")
run("validate_new.py", WORK, DL)
run("validate_climate_new.py", WORK, DL)
run("validate_satellite.py", WORK, DL)
run("validate_gridded.py", WORK, DL)
run("benchmark.py", WORK)
run("package.py", WORK, PKG, DL)
run("make_figures.py", PKG, DL, WORK)
run("make_numbers.py", PKG)
run("make_croissant.py", PKG)
run("package.py", WORK, PKG, DL, "--checksums-only")   # last, so that figures and numbers are included
print("done")
