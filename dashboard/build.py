"""Build dashboard/index.html from the project's v2 outputs.

Run:  python dashboard/build.py
Then open dashboard/index.html (no server needed).
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs_v2"
FIG = ROOT / "Project Report"
ASSETS = HERE / "assets"
MODEL_LABELS = {"deploy": "50/50 blend", "naive": "Naive mean", "v2w": "Pure v2"}


def records(df: pd.DataFrame, cols: dict[str, str]) -> list[dict]:
    """DataFrame -> JSON-safe records with short keys, NaN -> None."""
    rows = []
    for _, row in df.iterrows():
        rec = {}
        for src, key in cols.items():
            val = row[src]
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                rec[key] = None if pd.isna(val) else round(float(val), 4)
            else:
                rec[key] = None if pd.isna(val) else str(val)
        rows.append(rec)
    return rows


def metrics() -> dict:
    path = FIG / "v2_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    best = pd.read_csv(OUT / "best_crop_by_season.csv")
    recs = pd.read_csv(OUT / "recommendations_2026.csv")
    prices = pd.read_csv(ROOT / "outputs" / "prices_costs.csv")
    m = metrics()

    skill = pd.DataFrame(m.get("blend", []))
    rmse = pd.DataFrame(m.get("blend_overall", [])).set_index("model")["RMSE"]
    skill["rmse_yield"] = [rmse.get(f"blend_{w:.2f}") for w in skill["weight"]]
    skill["model"] = [f"blend_{w:.2f}" for w in skill["weight"]]

    backtest = pd.DataFrame(m.get("season", []))
    backtest["model"] = backtest["model"].map(MODEL_LABELS).fillna(backtest["model"])

    assert len(best) == 192, f"expected 192 district-seasons, got {len(best)}"
    assert len(recs) == 832, f"expected 832 crop rows, got {len(recs)}"
    assert len(skill) == 5 and len(backtest) >= 4, "blend/backtest metrics missing"
    assert recs["profit_tk_ha"].notna().all(), "missing profit in recommendations"

    ASSETS.mkdir(exist_ok=True)
    shutil.copyfile(FIG / "best_crop_map_v2.png", ASSETS / "best_crop_map.png")
    shutil.copyfile(FIG / "robustness_summary_v2.png", ASSETS / "robustness_summary.png")

    payload = {
        "best": records(
            best,
            {
                "district": "d",
                "season": "s",
                "crop": "crop",
                "blend_yield": "yield",
                "profit_tk_ha": "profit",
                "benefit_cost_ratio": "bcr",
                "profit_per_month": "ppm",
                "recommended_win_rate": "win",
                "recommended_p10": "p10",
                "robust_crop": "robust",
                "robust_win_rate": "rwin",
                "robust_p10": "rp10",
                "robust_worst": "rworst",
            },
        ),
        "crops": records(
            recs.sort_values(["district", "season", "rank"]),
            {
                "district": "d",
                "season": "s",
                "crop": "crop",
                "blend_yield": "yield",
                "profit_tk_ha": "profit",
                "benefit_cost_ratio": "bcr",
                "profit_per_month": "ppm",
                "rank": "rank",
            },
        ),
        "skill": records(
            skill,
            {
                "weight": "w",
                "rmse_yield": "rmse",
                "top1": "top1",
                "top3": "top3",
                "regret": "regret",
            },
        ),
        "backtest": records(
            backtest,
            {
                "season": "s",
                "model": "model",
                "top1": "top1",
                "top3": "top3",
                "regret": "regret",
                "n": "n",
            },
        ),
        "prices": records(
            prices,
            {
                "crop": "crop",
                "price_tk_per_kg": "price",
                "cost_tk_per_ha": "cost",
                "price_basis": "basis",
            },
        ),
        "meta": {
            "generated": dt.date.today().isoformat(),
            "districts": int(best["district"].nunique()),
            "crops": int(recs["crop"].nunique()),
            "rows": int(len(best)),
            "blend": m.get("blend_w", 0.5),
        },
    }

    template = (HERE / "template.html").read_text(encoding="utf-8")
    html = template.replace(
        "__PAYLOAD__",
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False),
    )
    target = HERE / "index.html"
    target.write_text(html, encoding="utf-8")
    print(f"wrote {target.relative_to(ROOT)}  {target.stat().st_size / 1024:.0f} KB")
    print(f"{len(payload['best'])} district-seasons, {len(payload['crops'])} crop rows")


if __name__ == "__main__":
    main()
