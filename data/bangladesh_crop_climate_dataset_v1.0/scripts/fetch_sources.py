#!/usr/bin/env python3
"""Download the BBS publications listed in metadata/sources.csv, check their SHA-256 and extract their text layer.

Usage: python fetch_sources.py <package_root> <work_dir>
Writes <work_dir>/<file_id>.pdf and <work_dir>/<file_id>.txt (pdftotext -layout, poppler).
"""
import hashlib, subprocess, sys, urllib.request
from pathlib import Path
import pandas as pd

PKG, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
WORK.mkdir(parents=True, exist_ok=True)
src = pd.read_csv(PKG / "metadata/sources.csv")
for r in src.itertuples():
    pdf = WORK / f"{r.file_id}.pdf"
    if not pdf.exists():
        req = urllib.request.Request(r.url, headers={"User-Agent": "Mozilla/5.0"})
        pdf.write_bytes(urllib.request.urlopen(req, timeout=600).read())
    h = hashlib.sha256(pdf.read_bytes()).hexdigest()
    status = "ok" if h == r.sha256 else "CHECKSUM DIFFERS (the publisher may have replaced the file)"
    txt = WORK / f"{r.file_id}.txt"
    if not txt.exists():
        subprocess.run(["pdftotext", "-layout", str(pdf), str(txt)], check=True)
    print(f"{r.file_id:8s} {r.publication[:48]:48s} {status}")
