#!/usr/bin/env python3
"""Baseline yield models on the district panel: does the crop-season climate add predictive skill?

Usage: python benchmark.py <rebuild_dir>
Target: yield per hectare of each crop (t per ha; jute bales per ha), district records with at least 1,000 acres.
Feature sets (each adds to the one before):
  trend        harvest year (plus district identity in the temporal design)
  cru          + the six CRU TS crop-season variables
  climate      + CHIRPS (season rain, wettest pentad, dry pentads) and ERA5-Land (eight variables)
  climate_ndvi + MODIS season NDVI and EVI (largest and mean)
Designs:
  temporal  train on harvest years up to 2019, test on 2020-2025;
  spatial   five-fold cross-validation with folds grouped by former district (no district identity), all years.
Models: ridge regression, random forest and histogram gradient boosting (scikit-learn), untuned, fixed seeds; missing
feature values (MODIS composites without usable cells) are filled with the training median. The table in the paper
uses one model per design, chosen before the runs: ridge for the temporal design (tree models cannot extrapolate a
trend beyond the training years) and random forest for the spatial design. All results are kept.
Writes validation/benchmark/benchmark_results.csv (all designs, feature sets and models), benchmark_table.csv (the
paper table), README.md, and facts["benchmark"].
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

R = Path(sys.argv[1]).resolve()
OUT = R / "validation/benchmark"; OUT.mkdir(parents=True, exist_ok=True)
K = ["district", "crop", "year"]
CRU = ["tmax_mean_c", "tmin_mean_c", "rain_total_mm", "vapour_pressure_hpa", "cloud_mean_okta", "wet_days"]
CH = ["rain_total_mm", "rain_max_pentad_mm", "dry_pentads"]
ER = ["t2m_mean_c", "tmax_diurnal_c", "tmin_diurnal_c", "rh_mean_pct", "vpd_mean_hpa", "rain_total_mm",
      "solar_mj_m2_day", "soil_moisture_m3m3"]
MO = ["ndvi_max", "ndvi_mean", "evi_max", "evi_mean"]


def layer(f, cols, prefix):
    d = pd.read_csv(R / "out" / f)[K + cols]
    return d.rename(columns={c: prefix + c for c in cols})


df = pd.read_csv(R / "out/crops_district.csv")
for f, cols, pre in [("cru_season_district.csv", CRU, "cru_"), ("chirps_season_district.csv", CH, "chirps_"),
                     ("era5land_season_district.csv", ER, "era5_"), ("modis_season_district.csv", MO, "modis_")]:
    df = df.merge(layer(f, cols, pre), on=K)
df = df[(df.area_acres >= 1000) & df.yield_per_ha.notna()].copy()
df["y"] = df.yield_per_ha
FS = {"trend": []}
FS["cru"] = ["cru_" + c for c in CRU]
FS["climate"] = FS["cru"] + ["chirps_" + c for c in CH] + ["era5_" + c for c in ER]
FS["climate_ndvi"] = FS["climate"] + ["modis_" + c for c in MO]
TABLE_MODEL = {"temporal": "Ridge", "spatial": "Random forest"}


def model(name, num, cat):
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)] +
                            ([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["district"])] if cat else []))
    est = {"Ridge": Ridge(alpha=1.0),
           "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=1),
           "Gradient boosting": HistGradientBoostingRegressor(random_state=0)}[name]
    return make_pipeline(pre, est)


rows = []
for crop, g in df.groupby("crop"):
    for design in ("temporal", "spatial"):
        for fs, extra in FS.items():
            num = ["year"] + extra
            cat = design == "temporal"
            X = num + (["district"] if cat else [])
            for name in ("Ridge", "Random forest", "Gradient boosting"):
                m = model(name, num, cat)
                if design == "temporal":
                    tr, te = g[g.year <= 2019], g[g.year >= 2020]
                    m.fit(tr[X], tr.y); pred = m.predict(te[X]); obs = te.y.values
                else:
                    pred = np.zeros(len(g)); obs = g.y.values
                    for itr, ite in GroupKFold(n_splits=5).split(g, g.y, g.region):
                        m.fit(g.iloc[itr][X], g.iloc[itr].y); pred[ite] = m.predict(g.iloc[ite][X])
                rows.append(dict(crop=crop, design=design, features=fs, model=name, n=len(obs),
                                 rmse=float(np.sqrt(mean_squared_error(obs, pred))), r2=float(r2_score(obs, pred))))
res = pd.DataFrame(rows)
res.round(4).to_csv(OUT / "benchmark_results.csv", index=False)
tab = res[res.apply(lambda r: r.model == TABLE_MODEL[r.design], axis=1)]
tab.round(4).to_csv(OUT / "benchmark_table.csv", index=False)
(OUT / "README.md").write_text(
    "# Baseline yield models\n\nProduced by `scripts/benchmark.py` on the district panel (records with at least 1,000 acres). "
    "Target: yield per hectare (t per ha; jute bales per ha). Designs: `temporal` (train harvest years to 2019, test "
    "2020-2025) and `spatial` (five folds grouped by former district). Feature sets, each adding to the previous: `trend` "
    "(year, plus district in the temporal design), `cru` (six CRU TS season variables), `climate` (CHIRPS and ERA5-Land "
    "season variables) and `climate_ndvi` (MODIS season NDVI and EVI). Models are untuned. `benchmark_table.csv` holds "
    "the model reported in the paper for each design (ridge for `temporal`, random forest for `spatial`), chosen before "
    "the runs; `benchmark_results.csv` holds all models.\n")
facts = json.loads((R / "validation/facts.json").read_text())
facts["benchmark"] = {f"{r.crop}|{r.design}|{r.features}": dict(n=int(r.n), r2=float(r.r2), rmse=float(r.rmse)) for r in tab.itertuples()}
(R / "validation/facts.json").write_text(json.dumps(facts, indent=1, default=float))
print(tab.pivot_table(index=["design", "crop"], columns="features", values="r2")[list(FS)].round(3).to_string())
