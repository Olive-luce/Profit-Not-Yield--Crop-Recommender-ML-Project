# A Multi-Decadal Subnational Crop-Climate Dataset for Machine Learning-Based Yield Prediction in Bangladesh

District and former-district crop statistics and crop-season climate for Bangladesh, 1983-2025.

Area and production of five crops are given for the districts and former districts of Bangladesh: Aus, Aman and Boro rice, jute and potato. The values are taken from the official publications of the Bangladesh Bureau of Statistics (BBS). Each record is paired with climate over the crop's growing season from CRU TS 4.10, CHIRPS v3.0 and ERA5-Land, and from 2000 with MODIS vegetation indices over the district's rice land.

Every value is extracted by script from the text layer of public BBS PDF files, and each one names its source edition, table and PDF page. Errors found in the source publications are corrected by stated rules or flagged, and each such case is logged.

**DOI:** https://doi.org/10.5281/zenodo.24686153 (Zenodo, version 1.0). Code: https://doi.org/10.5281/zenodo.24683700 (all versions).

## Files

| File | Rows | Content |
|---|---|---|
| `data/crops_district.csv` | 6,336 | 64 districts. Rice harvests 2006/2007-2024/2025; jute 2004-2024; potato 2005-2025 |
| `data/crops_former_district.csv` | 4,761 | 23 former districts (BBS "regions"), harvests 1983/1984-2024/2025 |
| `data/cru_season_district.csv`, `data/cru_season_former_district.csv` | 6,336 / 4,761 | CRU TS climate over the season of each crop record |
| `data/cru_monthly_district.csv`, `data/cru_monthly_former_district.csv` | 33,792 / 12,144 | CRU TS monthly climate, 1982-2025 |
| `data/chirps_season_*.csv`, `data/chirps_monthly_*.csv` | as CRU | CHIRPS v3.0 precipitation by season (total, wettest pentad, dry pentads) and by month |
| `data/era5land_season_*.csv`, `data/era5land_monthly_*.csv` | as CRU | ERA5-Land temperature (mean, and highest and lowest hour of the mean diurnal cycle), humidity, vapour pressure deficit, precipitation, solar radiation, soil moisture |
| `data/modis_season_*.csv` | 6,336 / 4,761 | MODIS NDVI and EVI over the rice land of the district during each crop record's season (from 2000) |
| `data/modis_vi_district.csv`, `data/modis_vi_former_district.csv` | 111,744 / 40,158 | MODIS 16-day NDVI and EVI by rice mask, 2000-2025 |
| `croissant.json` | | Croissant 1.0 metadata (MLCommons): files, columns, types and keys, for loading with machine-learning tools |
| `metadata/sources.csv` | 14 | The BBS publications used, with URL, SHA-256, page count, access date, years and record counts taken |
| `metadata/districts.csv` | 64 | District, former district, division, OCHA P-codes (COD-AB v03) and geoBoundaries shape ID |
| `metadata/corrections_45years.csv` | | Every change made to a value printed in the *45 Years* book, with its reason, table and page |
| `metadata/yearbook_values_by_edition.csv` | | Value of each district and year in every Yearbook edition that prints it |
| `metadata/yearbook_pages_relabelled.csv` | | Yearbook pages whose year headers were stale copies, identified against the other editions |
| `metadata/qc_outliers_*.csv` | | Values flagged by the trend-based outlier screen |
| `metadata/gsod_stations.csv` | 28 | NOAA GSOD stations used to validate the climate layer (from the GSOD files) |
| `metadata/data_dictionary.csv`, `metadata/crop_seasons.csv`, `metadata/checksums_sha256.txt` | | Column definitions, season windows and file checksums |
| `validation/` | | Validation tables and figures, `facts.json`; `validation/benchmark/` holds baseline yield models (ridge, random forest, gradient boosting) for temporal and spatial designs |
| `scripts/` | | Python scripts that download the sources and rebuild every file |

Keys: `district` or `former_district`, `crop` and `year`.

## Conventions

- **Area** is in acres, as printed, and in hectares (`area_ha`); yield is given per acre (`yield`) and per hectare (`yield_per_ha`).
- **Production:** rice is clean (husked) rice in metric tonnes. FAOSTAT's paddy series equals these figures multiplied by 1.5. Potato is in metric tonnes and jute in bales of 180 kg.
- **`year`** is the calendar year of harvest. It is the first year of the BBS agricultural year for Aus, Aman and jute, and the second for Boro and potato. `fy_label` keeps the BBS label.
- **District units:**
  - Districts are the 64 created in 1984; boundaries have not changed since.
  - Before 2006-07 (rice), 2004-05 (jute) and 2003-04 (potato), BBS reported only the 23 former districts. Only `crops_former_district.csv` covers those years.
  - For later years, the former-district values are sums of their districts (`flag = sum_of_districts`).

## Sources and how values were chosen

1. **To 2009-10:** *45 Years Agriculture Statistics of Major Crops* (BBS, 2018).
2. **From 2010-11:** the *Yearbook of Agricultural Statistics*, editions 2012-2025. The 2021 edition is not online.
   - Each edition reports two agricultural years. For each crop and year we use the latest edition that covers at least 60 districts.
   - The Yearbook rows carry their own checks: hectares against acres, and production against yield per acre and per hectare.
   - Where a Total table is missing or fails these checks, the total is the sum of the variety tables (`flag = sum_of_varieties`).
3. **Overlap years, 2010-11 to 2014-15:** the *45 Years* book was compared with the Yearbooks. The national totals agree. 12% of the district values differ because the book prints values against the wrong district (for example Boro 2014-15 in Mymensingh division). The Yearbook values are used.

`scripts/fetch_sources.py` downloads the BBS PDFs and checks their checksums. `scripts/fetch_external.py` downloads the
climate and validation inputs: CRU TS 4.10, geoBoundaries, NOAA GSOD, FAOSTAT, USDA PSD, GDHY, the Sentinel-1 rice maps of
Singha et al. (2019), AsiaRiceYield4km, SPAM 2010 and the OCHA district codes. `scripts/fetch_chirps.py`, `scripts/fetch_era5land.py`
(needs a free Copernicus CDS account) and `scripts/fetch_modis.py` download CHIRPS v3.0, ERA5-Land and MODIS MOD13A1.
The code is also on GitHub (https://github.com/RashedIfty/bangladesh-crop-climate), archived at Zenodo (https://doi.org/10.5281/zenodo.24683700).
`scripts/run_all.py <repository> <work folder> <downloads folder>` then rebuilds every data, metadata and validation
file; a rebuild in an empty folder reproduces them byte for byte. It needs Python 3.14 with pandas, numpy, scipy,
shapely, netCDF4, matplotlib, rasterio, scikit-learn, openpyxl, mlcroissant and cdsapi, and poppler `pdftotext` 26.11.

## Flags

| `flag` | Meaning |
|---|---|
| `total_reconstructed` | Printed total missing or wrong; rebuilt from the varieties of the same row |
| `production_unusable` | Aus 1987-88. Local production is printed at about one tenth of plausible values; production left empty, area kept |
| `source_duplicated` | Potato 2004-05. Printed twice in the book; assigned to 2004-05 by the book's national series |
| `label_corrected` | Row printed as "Mymensingh Region" that holds the Mymensingh district value (checked against national totals) |
| `cell_recovered` | A cell lost in the text layer, recovered from the same row's components and total |
| `sum_of_varieties` | Yearbook total computed as the sum of the variety tables |
| `other_edition` | Value taken from another Yearbook edition because the base edition's row is unreadable |
| `from_45Y_book` | Mymensingh jute 2012-13, unreadable in the Yearbooks, taken from the book |
| `not_readable_in_source` | Value missing: unreadable in every source (3 jute values) |

These crop-years are absent because the source prints a copy of the previous year: Aus 1992-93, potato 1994-95 and potato 2003-04.

## Licence

Crop files, metadata, validation outputs, scripts and the CHIRPS, ERA5-Land and MODIS files are released under CC BY 4.0 (CHIRPS v3.0 is in the public domain, ERA5-Land is CC BY 4.0 from the Copernicus Climate Change Service, and MODIS data carry no restrictions). The CRU TS files (`cru_*`) are derived from CRU TS 4.10 (University of East Anglia, Climatic Research Unit) and are under the Open Database License. Please cite the BBS publications listed in `metadata/sources.csv` and the source of each climate or vegetation layer used.
