# Bangladesh District Crop Recommender

**Question:** for each of Bangladesh's 64 districts and each of its three crop seasons, which crop is the most profitable to grow?

**Answer:** `outputs_v2/best_crop_by_season.csv` — 192 rows (64 districts × 3 seasons) with the best trained crop, predicted yield, profit per hectare, benefit–cost ratio, profit per month, the recommended crop's ten-year win rate and the most robust alternative.

The reported model is the walk-forward v2 model in `Project Report/train_v2.py`; the v1 notebook was kept for provenance but its numbers are superseded. The v2 results are in `outputs_v2/` and `Project Report/v2_metrics.json`.

## Dashboard

A self-contained visual dashboard is generated from the v2 outputs and metrics:

```powershell
python dashboard/build.py
```

Open `dashboard/index.html` in a browser — no server, no network, no build toolchain. It has a district × season explorer, the map, the full 192-row table, the forecast-skill regret curve and the robustness summary. `dashboard/build.py` reads `outputs_v2/*.csv` and `Project Report/v2_metrics.json`, copies the v2 map and robustness figures into `dashboard/assets/`, inlines the data into `dashboard/template.html`, and writes `dashboard/index.html`.

![Best crop by district and season](Project%20Report/best_crop_map_v2.png)

## Data

| Data | Coverage | Source |
|---|---|---|
| Field-crop panel (aus, aman, boro, jute, potato) | 2004–2025, 64 districts, 6,336 rows | Zenodo, [10.5281/zenodo.24686153](https://doi.org/10.5281/zenodo.24686153) |
| Onion + 7 vegetables | 2014–2024, 64 districts, 5,632 rows | BBS via [Kaggle](https://www.kaggle.com/datasets/mdsiam2003/bbs-crop-production) (CC BY 4.0) |
| Weather | 2003–2025, monthly, district points | [NASA POWER](https://power.larc.nasa.gov/) |
| Tier-2 crop/climate snapshot | 2020–21, 73 crops | AgriClimateBD |
| Prices | Bangladesh producer prices, BDT/t | [FAOSTAT](https://www.fao.org/faostat/en/#data/PP) |
| Costs | 2008–09 cost/value shares | BBS, *Report on the Cost of Production for 10 Crops* |

The merged Tier-1 panel is 11,547 rows (64 districts, 13 crops: aus, aman, boro, jute, potato, onion, garlic, tomato, cabbage, cauliflower, radish, beans, laushak). Dropping the first year of each district–crop series to form the prior-year mean leaves 10,750 rows for walk-forward evaluation, of which 5,795 are held out in 2018–2025.

## Method

- **Model (v2):** LightGBM regression of log yield after subtracting a per-crop log-linear trend, on district, crop, the prior-year district–crop mean and 13 seasonal weather features. Rows are weighted by producer price and `year` is not a feature. The trend is added back when predicting 2026.
- **Validation:** walk-forward — train on all years before `t`, predict `t`, for `t = 2018…2025`.
- **Deployment rule:** 50/50 blend of the model and the naive district–crop mean, chosen because it minimises regret, not RMSE.
- **Scenario:** mean weather of the last 10 years per district × crop, predicted for 2026.
- **Seasons:** Rabi (boro, potato, onion, garlic, tomato, cabbage, cauliflower, radish, beans, laushak), Kharif 1 (aus, jute), Kharif 2 (aman).
- **Profit:** `yield × 1000 × price − cost` per hectare, ranked **within district × season**. Benefit–cost ratio and profit per month (profit ÷ crop duration) are also reported.
- **Prices:** FAOSTAT Bangladesh producer prices averaged over 2019–2021 and CPI-inflated to 2024 BDT (World Bank `FP.CPI.TOTL`). Where the Bangladesh series ends earlier the latest available years are used and recorded in `outputs/prices_costs.csv`: jute 2011–2013, cabbage 2019 only, cauliflower 2012–2014. Radish uses the cabbage price and laushak the spinach price as documented proxies.
- **Costs:** BBS 2008–09 cost/value shares (e.g. boro 0.89, jute 0.72, potato 0.64) calibrated on each crop's national median yield. Vegetables not surveyed by BBS use 0.60–0.65, flagged in the CSV.
- **Uncertainty:** the ten-year weather replay below, not model quantiles.
- **Tier 2:** 38 annual crops from the one-year AgriClimateBD snapshot, scored by climate suitability (not a trained forecast, no profit ranking) and shown only as a low-confidence alternative.

## What is new here

The district × season recommendation table is necessary but not novel; district-level crop recommenders already exist. The contribution is two decision analyses that turn forecast error into something a farmer or extension officer can act on.

### 1. Value of forecast skill, measured in Tk/ha

RMSE does not say what a worse forecast costs at decision time. For each held-out year from 2018 to 2025 we retrain on earlier years only, rank the crops actually grown in each district-season, and vary the weight `w` on the ML forecast versus the naive district–crop mean. `w=0` is the naive mean, `w=1` is the trained model.

| Model weight `w` | RMSE (t/ha) | Top-1 hit | Top-3 hit | Spearman | Mean regret (Tk/ha) |
|---|---|---|---|---|---|
| 0.00 (naive) | 2.701 | 0.708 | 0.910 | 0.796 | 40,849 |
| 0.25 | 2.533 | 0.725 | 0.915 | **0.802** | 38,982 |
| **0.50** | 2.437 | **0.726** | **0.922** | 0.801 | **38,307** |
| 0.75 | **2.421** | 0.719 | **0.922** | 0.796 | 41,635 |
| 1.00 (model) | 2.486 | 0.716 | 0.921 | 0.791 | 42,679 |

The 50/50 blend cuts mean regret by 6% versus the naive mean and 10% versus the pure model. Paired bootstrap over the 857 district-season-years gives blend−naive −2,542 Tk/ha, 95% CI [−5,968, 692] (not significant) and blend−model −4,372 [−8,350, −1,121] (significant). The pure model is *not* better than the naive mean on regret, so the model's value is as a shrunken signal, not a replacement forecast. This is the main result of the project.

### 2. Rank robustness across recent weather years

The 2026 scenario uses the mean weather of the last 10 years, which can hide year-to-year swings. We replay each of those 10 years, predict every district × crop with the same model and 50/50 blend, and count how often each crop is the profit winner in its district-season. `outputs_v2/robustness_by_crop.csv` reports win rate, 10th-percentile profit (`profit_p10`) and worst-year profit per district × season × crop.

| Season | Mean win rate of recommended crop | Recommended crop = most robust crop |
|---|---|---|
| Kharif 1 | 0.948 | 95.3% |
| Kharif 2 | 1.00 | 100% |
| Rabi | 0.902 | 90.6% |
| Overall | — | 95.3% |

Kharif 1 is effectively a jute-vs-aus choice (jute wins 52 districts) and Kharif 2 has only aman, so both are stable. Rabi is where the decision is genuinely uncertain: the recommended crop wins 90% of replayed years and is the most robust crop in 91% of district-seasons. `outputs_v2/best_crop_by_season.csv` carries `recommended_win_rate`, `robust_crop` and its win rate.

### Positioning

The IGC *Crop Cost and Return Guide for Bangladesh* (April 2026, [policy brief](https://www.theigc.org/sites/default/files/2026-06/Antu-Azanta-Joy-Aman-Lowenberg-DeBoer-Al-Amin-Policy-Brief-April-2026_0.pdf)) covers six crops (Aman, Boro, wheat, maize, lentil, mustard) at **division** level and reports costs and returns; it does not rank crops for each district and season. This project covers **64 districts × 3 seasons × 13 trained crops** plus a heuristic Tier-2 list, and adds the forecast-skill regret curve and multi-year rank robustness. It does **not** claim to be the first ML crop recommender for Bangladesh; the novelty is the decision analysis on top of the ranking.

## Evaluation

Walk-forward 2018–2025, 5,795 held-out rows.

| Model | RMSE (t/ha) | MAE | R² | MAPE |
|---|---|---|---|---|
| Naive district–crop mean | 2.701 | 1.389 | 0.832 | 15.0% |
| Original, fixed 2018 split | 3.198 | 1.878 | 0.765 | 22.3% |
| Original, walk-forward | 2.579 | 1.448 | 0.847 | 17.5% |
| v2, price-weighted | 2.486 | 1.316 | 0.858 | 14.6% |
| 50/50 blend | **2.437** | **1.210** | **0.864** | **13.2%** |

- **Extrapolation, not hyperparameters:** the fixed 2018 split is 0.62 t/ha worse than retraining the same features walk-forward, because a tree cannot extrapolate a `year` feature. Detrending fixes it.
- **Weather ablation (original features):** removing weather did not raise future-year RMSE (3.23 with vs 3.15 without). District and prior-year mean carry the skill; weather adds little forward.
- **Recommender backtest** (walk-forward 2018–2025, only district-seasons with ≥2 candidate crops):

| Season | Model | Top-1 hit | Regret (Tk/ha) | n |
|---|---|---|---|---|
| Kharif 1 | 50/50 blend | 0.870 | 1,697 | 346 |
| Kharif 1 | naive mean | 0.873 | 1,629 | 346 |
| Rabi | 50/50 blend | 0.628 | 63,096 | 511 |
| Rabi | naive mean | 0.597 | 67,406 | 511 |

Kharif 2 has one trained crop (aman), so it cannot be ranked.

## What the model recommends

Best trained crop per season (count of districts):

| Season | Recommendations |
|---|---|
| Kharif 1 | jute 52, aus 12 |
| Kharif 2 | aman 64 |
| Rabi | tomato 19, cabbage 11, onion 10, potato 10, garlic 6, radish 4, cauliflower 3, beans 1 |

Mean profit of the districts where each crop is the top pick (Tk/ha): Rabi onion 623,812, tomato 491,834, cauliflower 488,239, cabbage 453,048, garlic 392,416, radish 355,966, potato 281,503, beans 261,887; Kharif 1 jute 43,505, aus 20,864; Kharif 2 aman 15,999. Nine Kharif 2 districts land at or below break-even for aman, which is a warning rather than a recommendation.

## Outputs

Reported v2 outputs (used by the report):

| File | Contents |
|---|---|
| `outputs_v2/best_crop_by_season.csv` | 192 rows: best crop per district × season, with win rate and robust alternative |
| `outputs_v2/recommendations_2026.csv` | 832 trained-model rows (64 × 13) with model, naive and blend yields and profits |
| `outputs_v2/robustness_by_crop.csv` | Win rate, p10 and worst-year profit per district × season × crop |
| `Project Report/v2_metrics.json` | Accuracy, by-year, by-season, by-crop, blend, bootstrap and robustness metrics |
| `Project Report/fig_v2_*.png` | Model comparison, diagnostics, walk-forward and robustness figures |

Earlier v1 outputs are kept in `outputs/` for provenance:

| File | Contents |
|---|---|
| `outputs/best_crop_by_season.csv` | 192 rows: best crop per district × season |
| `outputs/recommendations_by_season.csv` | All Tier-1 + Tier-2 rows, ranked |
| `outputs/recommendations_tier1.csv` | 832 trained-model rows (64 × 13) |
| `outputs/recommendations_tier2.csv` | 2,086 heuristic rows, 38 crops |
| `outputs/prices_costs.csv` | Prices, costs, and their sources |
| `outputs/backtest_by_season.csv` | Recommender backtest |
| `outputs/skill_value_curve.csv` | Forecast-skill blend → RMSE, hit rate and Tk/ha regret |
| `outputs/best_crop_map.png` | District map, one panel per season |
| `outputs/robustness_summary.png` | Win-rate distribution and most robust crop by season |

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install lightgbm pandas scikit-learn matplotlib
python -X utf8 "Project Report/train_v2.py"   # reported model, several minutes
python dashboard/build.py                     # optional, v1 dashboard
```

Requires `data/BBS_vegetables_2014_2024.csv` and `data/bangladesh_crop_climate_dataset_v1.0/data/crops_district.csv` (or the zip in `data/`). `AgriclimateBD.csv` enables Tier 2. `cache/` holds the 64 NASA POWER responses; delete it to refetch. First run needs internet.

## Limitations

- **Prices and costs are national, not district-level**, and the cost shares are from 2008–09 (inflated via yield calibration, not a current farm budget). Profit is a relative ranking, not a financial plan.
- FAOSTAT Bangladesh prices stop in 2021; jute (2013), cabbage (2019) and cauliflower (2014) are older still. Radish has no FAOSTAT series and uses a cabbage proxy.
- **Weather adds little skill** beyond district, crop and the prior-year mean (see ablation); the strong R² comes mostly from between-crop and between-district variation.
- **Tier 2 is a one-year heuristic**, not a trained forecast, and is not profit-ranked.
- The backtest can only rank crops that were actually grown in a district-season; it cannot test crops with no historical production there.
- **The skill curve tests only crops actually grown** in the held-out years; it measures within-season ranking skill, not the counterfactual yield of every crop.
- **Rank robustness captures climate variability only** — not price, cost, technology or policy risk. It reuses the same trained model, so model error is common across all replayed years; Kharif 2 has a single crop and Kharif 1 is effectively jute vs aus.
- BBS vegetable area/production are subjective "minor crop" estimates, lower quality than rice/potato/jute.
