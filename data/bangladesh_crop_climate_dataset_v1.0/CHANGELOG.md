# Changelog

## Version 1.0 (30 November 2026)

First release, on Zenodo (doi:10.5281/zenodo.24686153).

### Contents
- **Crop values:** area and production of Aus, Aman and Boro rice, jute and potato, extracted by script from 14
  public BBS PDF files. Every value records its source edition, table and page (`metadata/sources.csv`).
- **Two panels:** 64 districts from 2004-2006 to 2025, and 23 former districts from 1983 to 2025.
- **Checks:** every value is checked against the arithmetic of its row, against other editions and against printed
  national totals.
- **Revisions between editions:** `n_editions`, `area_revision_pct` and `production_revision_pct` in
  `crops_district.csv`; the values of every edition are in `metadata/yearbook_values_by_edition.csv`.
- **Corrections:** errors in the source publications are corrected by stated rules or flagged, and logged
  (`metadata/corrections_45years.csv`).
- **Units and codes:** `area_ha` and `yield_per_ha` columns; OCHA P-codes for district and division in
  `metadata/districts.csv`.
- **Climate layers** for both panels, by crop season and by month, 1982-2025:
  - CRU TS 4.10 (0.5 degree; files `cru_*`);
  - CHIRPS v3.0 precipitation (0.05 degree; files `chirps_*`), with the wettest pentad and dry pentads per season;
  - ERA5-Land (0.1 degree; files `era5land_*`): mean temperature, the highest and lowest hour of the mean diurnal
    cycle, relative humidity, vapour pressure deficit, precipitation, solar radiation and soil moisture.
- **Vegetation layer:** MODIS MOD13A1 v061 NDVI and EVI (500 m) over the rice land of each district, 2000-2025
  (16-day files `modis_vi_*`, season files `modis_season_*`).
- **Machine-learning support:** `croissant.json` (Croissant 1.0, checked with mlcroissant); baseline yield models in
  `validation/benchmark/` (`scripts/benchmark.py`).
- **Validation:** FAOSTAT and USDA national totals; documented disasters; the 2017 Sentinel-1 rice maps of Singha et
  al. (2019); AsiaRiceYield4km (1995-2015); SPAM 2010; NOAA GSOD stations for all three climate layers.
- **Scripts:** the scripts rebuild every file from the downloaded sources (also at doi:10.5281/zenodo.24683700).
