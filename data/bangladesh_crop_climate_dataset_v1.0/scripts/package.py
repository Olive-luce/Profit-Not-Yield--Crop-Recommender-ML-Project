#!/usr/bin/env python3
"""Write the repository package: data files, metadata (district list, sources with use counts, corrections,
QC flags, data dictionary, season windows) and checksums.

Usage: python package.py <rebuild_dir> <package_root> <downloads_dir>
"""
import hashlib, json, shutil, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bbs_rows import DISTRICTS, D2R

R, PKG, DL = (Path(a).resolve() for a in sys.argv[1:4])


def write_checksums():
    lines = []
    for f in sorted(PKG.rglob("*")):
        if f.is_file() and f.name != "checksums_sha256.txt" and not f.name.startswith(".") and "__pycache__" not in f.parts:
            lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(PKG)}")
    (PKG / "metadata/checksums_sha256.txt").write_text("\n".join(lines) + "\n")
    print("checksums for", len(lines), "files")


if "--checksums-only" in sys.argv:
    write_checksums()
    sys.exit(0)
for sub in ("data", "metadata", "validation", "scripts"):
    (PKG / sub).mkdir(parents=True, exist_ok=True)
DIV = {"Barisal": ["Barguna", "Barisal", "Bhola", "Jhalokati", "Patuakhali", "Pirojpur"],
       "Chittagong": ["Bandarban", "Brahmanbaria", "Chandpur", "Chittagong", "Comilla", "Cox's Bazar", "Feni",
                      "Khagrachhari", "Lakshmipur", "Noakhali", "Rangamati"],
       "Dhaka": ["Dhaka", "Faridpur", "Gazipur", "Gopalganj", "Kishoreganj", "Madaripur", "Manikganj", "Munshiganj",
                 "Narayanganj", "Narsingdi", "Rajbari", "Shariatpur", "Tangail"],
       "Khulna": ["Bagerhat", "Chuadanga", "Jessore", "Jhenaidah", "Khulna", "Kushtia", "Magura", "Meherpur", "Narail", "Satkhira"],
       "Mymensingh": ["Jamalpur", "Mymensingh", "Netrokona", "Sherpur"],
       "Rajshahi": ["Bogra", "Chapai Nawabganj", "Joypurhat", "Naogaon", "Natore", "Pabna", "Rajshahi", "Sirajganj"],
       "Rangpur": ["Dinajpur", "Gaibandha", "Kurigram", "Lalmonirhat", "Nilphamari", "Panchagarh", "Rangpur", "Thakurgaon"],
       "Sylhet": ["Habiganj", "Moulvibazar", "Sunamganj", "Sylhet"]}
D2DIV = {d: v for v, ds in DIV.items() for d in ds}
assert sorted(D2DIV) == sorted(DISTRICTS)

# data
for f in ["crops_district", "crops_former_district", "cru_monthly_district", "cru_monthly_former_district",
          "cru_season_district", "cru_season_former_district"]:
    shutil.copy2(R / "out" / f"{f}.csv", PKG / "data" / f"{f}.csv")
# finer climate and vegetation layers (written when their inputs were downloaded)
for prod in ("chirps", "era5land"):
    for kind in ("monthly", "season"):
        for unit in ("district", "former_district"):
            f = R / "out" / f"{prod}_{kind}_{unit}.csv"
            if f.exists():
                shutil.copy2(f, PKG / "data" / f.name)
for kind in ("vi", "season"):
    for unit in ("district", "former_district"):
        f = R / "out" / f"modis_{kind}_{unit}.csv"
        if f.exists():
            shutil.copy2(f, PKG / "data" / f.name)
cd = pd.read_csv(PKG / "data/crops_district.csv")
cr = pd.read_csv(PKG / "data/crops_former_district.csv")

# qc flag columns from the outlier screen
for df, key, name, f in [(cd, "district", "crops_district", "qc_outliers_district"),
                         (cr, "former_district", "crops_former_district", "qc_outliers_former_district")]:
    q = pd.read_csv(R / "validation/tables" / f"{f}.csv")
    k = set(zip(q.crop, q[key], q.year))
    df["qc_outlier"] = [(c, u, y) in k for c, u, y in zip(df.crop, df[key], df.year)]
    df["yield"] = df["yield"].round(6)
    df.to_csv(PKG / "data" / f"{name}.csv", index=False)
    q.round(4).to_csv(PKG / "metadata" / f"{f}.csv", index=False)

# metadata
gj = json.load(open(DL / "geoboundaries/geoBoundaries-BGD-ADM2_simplified.geojson"))
XW = {"Brahamanbaria": "Brahmanbaria", "Nawabganj": "Chapai Nawabganj", "Maulvibazar": "Moulvibazar", "Netrakona": "Netrokona"}
sid = {XW.get(f["properties"]["shapeName"], f["properties"]["shapeName"]): f["properties"]["shapeID"] for f in gj["features"]}
from bbs_rows import ALIAS, norm
oc = pd.read_excel(DL / "ocha_cod/bgd_admin_boundaries.xlsx", sheet_name="bgd_admin2")
oc["district"] = [ALIAS.get(norm(n)) or {"chapainababganj": "Chapai Nawabganj"}.get(norm(n)) for n in oc.adm2_name]
assert oc.district.notna().all() and oc.district.nunique() == 64, oc[oc.district.isna()].adm2_name.tolist()
oc = oc.set_index("district")
pd.DataFrame([dict(district=d, former_district=D2R[d], division=D2DIV[d], ocha_adm2_pcode=oc.loc[d, "adm2_pcode"],
                   ocha_adm1_pcode=oc.loc[d, "adm1_pcode"], ocha_adm2_name=oc.loc[d, "adm2_name"],
                   geoboundaries_shape_id=sid[d]) for d in DISTRICTS]).to_csv(PKG / "metadata/districts.csv", index=False)
base_cols = ["file_id", "publication", "edition", "publisher", "url", "sha256", "pages", "accessed"]
src = (pd.read_csv(PKG / "metadata/sources.csv") if (PKG / "metadata/sources.csv").exists()
       else pd.read_csv(R / "sources_draft.csv"))[base_cols]
use = pd.concat([cd[["source", "edition"]], cr[cr.source.isin(["BBS_45Y"])][["source", "edition"]]])
cnt = use.edition.value_counts()
src["edition_label"] = src.apply(lambda r: "45 Years (2018)" if r.file_id == "BBS45Y" else f"Yearbook {r.edition}", axis=1)
src["records_taken"] = src.edition_label.map(cnt).fillna(0).astype(int)
yrs = pd.concat([cd, cr[cr.source == "BBS_45Y"]]).groupby("edition").fy_label.agg(lambda s: f"{s.min()} to {s.max()}")
src["agricultural_years_taken"] = src.edition_label.map(yrs).fillna("none (cross-check only)")
src.to_csv(PKG / "metadata/sources.csv", index=False)
shutil.copy2(R / "corrections45.csv", PKG / "metadata/corrections_45years.csv")
shutil.copy2(R / "out/crop_seasons.csv", PKG / "metadata/crop_seasons.csv")
shutil.copy2(R / "yb_best_candidates.csv", PKG / "metadata/yearbook_values_by_edition.csv")
shutil.copy2(R / "yb_best_page_shifts.csv", PKG / "metadata/yearbook_pages_relabelled.csv")
DD = [
 ("crops_*", "district / former_district", "", "District (64, boundaries of 1984) or former district (23 BBS regions)"),
 ("crops_district", "region", "", "Former district containing the district"),
 ("crops_*", "crop", "", "Aus, Aman, Boro (rice), Jute, Potato"),
 ("crops_*", "year", "", "Calendar year of harvest: first year of the agricultural year for Aus, Aman and jute, second for Boro and potato"),
 ("crops_*", "fy_label", "", "BBS agricultural year (July-June), e.g. 2010-11"),
 ("crops_*", "area_acres", "acres", "Area as printed by BBS (1 acre = 0.404686 ha)"),
 ("crops_*", "production", "t or bales", "Production as printed: rice as clean (husked) rice in metric tonnes; potato in metric tonnes; jute in bales of 180 kg"),
 ("crops_*", "production_unit", "", "t or bales"),
 ("crops_*", "yield", "t or bales per acre", "production / area_acres (empty when area is 0)"),
 ("crops_*", "area_ha", "ha", "area_acres converted to hectares (x 0.40468564224)"),
 ("crops_*", "yield_per_ha", "t or bales per ha", "production / area_ha (empty when area is 0)"),
 ("crops_district", "n_editions", "editions", "Number of BBS editions printing a valid value for the record: 1 or 2 for Yearbook years (each edition prints two agricultural years), 1 for values from the 45 Years book"),
 ("crops_district", "area_revision_pct, production_revision_pct", "%", "Difference between the largest and smallest edition value as a percentage of the published value; 0 when the editions agree, empty when only one edition printed the record (values of every edition: metadata/yearbook_values_by_edition.csv)"),
 ("districts", "ocha_adm2_pcode, ocha_adm1_pcode", "","OCHA common operational dataset P-codes of the district and division (COD-AB v03, 2023)"),
 ("crops_*", "source", "", "BBS_45Y (45 Years book) or BBS_YB (Yearbook); former-district rows summed from districts list both"),
 ("crops_*", "edition", "", "Publication edition the value was taken from (see metadata/sources.csv)"),
 ("crops_*", "source_table", "", "Table number (45 Years) or table used (Yearbook: total_table or sum_of_varieties)"),
 ("crops_*", "source_page", "", "PDF page number of the value in the source file"),
 ("crops_*", "flag", "", "label_corrected, total_reconstructed, production_unusable, source_duplicated, cell_recovered, sum_of_varieties, other_edition, from_45Y_book, not_readable_in_source, sum_of_districts (see README)"),
 ("crops_*", "note", "", "Reason for the flag"),
 ("crops_*", "qc_outlier", "", "True when log area or production departs from the unit's own trend (3 years either side) by a robust z-score above 5 (units of at least 1,000 acres); values kept"),
 ("cru_monthly_*", "tmax_mean_c, tmin_mean_c", "degC", "CRU TS 4.10 mean daily maximum and minimum temperature, area-weighted over the unit"),
 ("cru_monthly_*", "rain_total_mm", "mm", "CRU TS precipitation total"),
 ("cru_monthly_*", "vapour_pressure_hpa", "hPa", "CRU TS vapour pressure"),
 ("cru_monthly_*", "cloud_mean_okta", "okta", "CRU TS cloud cover converted from percent"),
 ("cru_monthly_*", "wet_days", "days", "CRU TS wet-day frequency"),
 ("cru_*", "cru_stations_tmx, cru_stations_pre", "stations", "Mean number of stations informing the CRU cells of the unit"),
 ("cru_season_*", "season_start, season_end", "YYYY-MM", "Season window of the crop and harvest year (metadata/crop_seasons.csv)"),
 ("cru_season_*", "cru_zero_station_months", "months", "Season months in which no station informed temperature or precipitation"),
 ("chirps_monthly_*", "rain_total_mm", "mm", "CHIRPS v3.0 precipitation total, area-weighted over the unit (0.05 degree cells)"),
 ("chirps_season_*", "rain_total_mm", "mm", "CHIRPS v3.0 precipitation total over the season window"),
 ("chirps_season_*", "rain_max_pentad_mm", "mm", "Largest pentad (5-6 day) precipitation total in the season"),
 ("chirps_season_*", "dry_pentads", "pentads", "Pentads with less than 5 mm in the season"),
 ("era5land_*", "t2m_mean_c", "degC", "ERA5-Land mean 2 m temperature, area-weighted over the unit (0.1 degree cells)"),
 ("era5land_*", "tmax_diurnal_c, tmin_diurnal_c", "degC", "Highest and lowest hour of the mean diurnal cycle of ERA5-Land 2 m temperature (monthly means by hour of day); slightly below and above the mean daily maximum and minimum"),
 ("era5land_*", "rh_mean_pct, vpd_mean_hpa", "%, hPa", "Relative humidity and vapour pressure deficit from monthly mean 2 m temperature and dew point (Magnus formula)"),
 ("era5land_*", "rain_total_mm", "mm", "ERA5-Land total precipitation"),
 ("era5land_*", "solar_mj_m2_day", "MJ m-2 per day", "ERA5-Land surface solar radiation downwards, daily mean"),
 ("era5land_*", "soil_moisture_m3m3", "m3 m-3", "ERA5-Land volumetric soil water, layer 1 (0-7 cm)"),
 ("modis_vi_*", "start", "date", "First day of the MOD13A1 16-day composite"),
 ("modis_*", "mask", "", "Cells averaged: rice_any (at least half rice in a 2017 season, Singha et al. 2019), aman or boro (at least half rice in that season)"),
 ("modis_vi_*", "ndvi_mean, evi_mean", "", "MODIS Terra MOD13A1 v061 (500 m) NDVI and EVI averaged over the valid mask cells of the unit"),
 ("modis_vi_*", "valid_share, mask_cells", "", "Share of mask cells with good or marginal pixel reliability (clouds lower it); number of mask cells"),
 ("modis_season_*", "ndvi_max, ndvi_mean, evi_max, evi_mean", "", "Largest and mean 16-day value over the composites starting in the season window with valid_share >= 0.1"),
 ("modis_season_*", "n_composites, n_composites_window", "", "Composites used; composites starting in the season window"),
]
pd.DataFrame(DD, columns=["file", "column", "unit", "description"]).to_csv(PKG / "metadata/data_dictionary.csv", index=False)
# validation outputs and scripts
if (PKG / "validation").exists():
    shutil.rmtree(PKG / "validation")
shutil.copytree(R / "validation", PKG / "validation")
for f in Path(__file__).resolve().parent.glob("*.py"):
    if f.resolve() != (PKG / "scripts" / f.name).resolve():
        shutil.copy2(f, PKG / "scripts" / f.name)
write_checksums()
print(src[["file_id", "records_taken", "agricultural_years_taken"]].to_string(index=False))
