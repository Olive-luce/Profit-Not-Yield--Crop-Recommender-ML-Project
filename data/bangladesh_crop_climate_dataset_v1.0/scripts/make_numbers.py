#!/usr/bin/env python3
"""Write every number quoted in the manuscript to validation/numbers.tex (LaTeX macros) from the package files.
Usage: python numbers.py <package_root>"""
import json, sys
from pathlib import Path
import pandas as pd

PKG = Path(sys.argv[1]).resolve()
f = json.loads((PKG / "validation/facts.json").read_text())
T = PKG / "validation/tables"
cd = pd.read_csv(PKG / "data/crops_district.csv"); cr = pd.read_csv(PKG / "data/crops_former_district.csv")
src = pd.read_csv(PKG / "metadata/sources.csv"); cor = pd.read_csv(PKG / "metadata/corrections_45years.csv")
M = {}
WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def num(v, d=0):
    if d == 0:
        s = f"{int(round(v)):,}"
    else:
        s = f"{v:,.{d}f}"
    return s.replace("-", "\\textminus ")


def put(k, v, d=0, year=False):
    if hasattr(v, "item"):
        v = v.item()
    if year:
        M[k] = str(int(v))
    else:
        M[k] = num(v, d) if isinstance(v, (int, float)) else str(v)


put("nRecDistrict", len(cd)); put("nRecFormer", len(cr)); put("nRecAll", len(cd) + len(cr))
put("nMonthDistrict", len(pd.read_csv(PKG / "data/cru_monthly_district.csv")))
put("nMonthFormer", len(pd.read_csv(PKG / "data/cru_monthly_former_district.csv")))
put("nSources", len(src)); put("nEditions", len(src) - 1)
put("nPagesAll", src.pages.sum())
put("nMissingDistrict", int(cd.area_acres.isna().sum()))
put("nQcDistrict", int(cd.qc_outlier.sum())); put("nQcFormer", int(cr.qc_outlier.sum()))
put("nVarietySum", int(cd.flag.fillna("").str.contains("sum_of_varieties").sum()))
put("nLabelCorrected", int(cd.flag.fillna("").str.contains("label_corrected").sum()))
put("nOtherEdition", int(cd.flag.fillna("").str.contains("other_edition").sum()))
put("ybRows", f["yb_rows_checked"]); put("ybRowsOk", f["yb_rows_all_checks_ok"])
put("ybRowsOkPct", 100 * f["yb_rows_all_checks_ok"] / f["yb_rows_checked"], 1)
put("ybRowsValidPct", 100 * f["yb_rows_valid"] / f["yb_rows_checked"], 1)
put("edPairs", f["edition_pairs_n"]); put("edSame", f["edition_pairs_identical"])
put("edSamePct", 100 * f["edition_pairs_identical"] / f["edition_pairs_n"], 1)
put("ybNatN", f["yb_national_n"]); put("ybNatWithin", f["yb_national_within_01pct"]); put("ybNatMax", f["yb_national_max_dev_pct"], 1)
put("bookYears", f["book_years_n"]); put("bookWithin", f["book_within_02pct_of_series"])
put("bookCorrected", f["book_corrected_values"])
put("bookTotalRebuilt", int(cor.action.isin(["total_from_local_hyv", "total_from_components"]).sum()))
put("bookProdNa", int((cor.action == "production_na").sum()))
put("bookCells", int((cor.action == "cell_recovered").sum()))
put("bookDup", int((cor.action == "flag").sum()))
put("bookVsYbN", f["book_vs_yb_n"]); put("bookVsYbSame", f["book_vs_yb_identical"])
put("bookVsYbDiffPct", 100 * (1 - f["book_vs_yb_identical"] / f["book_vs_yb_n"]), 0)
put("bookVsYbNatSame", f["book_vs_yb_national_identical"]); put("bookVsYbNatN", f["book_vs_yb_national_n"])
pages = pd.read_csv(PKG / "metadata/yearbook_pages_relabelled.csv"); put("nPagesRelabelled", WORDS.get(len(pages), len(pages)))
fa = pd.DataFrame(f["faostat"]).set_index(["crop", "measure"])
for c in ["Rice", "Potato", "Jute"]:
    for m in ["Area", "Production", "Yield"]:
        k = f"fao{c}{m}"
        put(k + "R", fa.loc[(c, m), "r"], 3); put(k + "Chg", fa.loc[(c, m), "r_changes"], 2); put(k + "Ratio", fa.loc[(c, m), "median_ratio"], 3)
        put(k + "Lo", fa.loc[(c, m), "ci_low"], 3); put(k + "Hi", fa.loc[(c, m), "ci_high"], 3)
put("faoN", int(fa.loc[("Rice", "Area"), "n"])); put("faoLast", f["faostat_last_year"], year=True)
cmp_ = pd.read_csv(T / "faostat_comparison_by_year.csv"); cmp_["ra"] = cmp_.area_ha / cmp_["Area harvested"]
cmp_["rp"] = cmp_.prod_t / cmp_["Production"]
for c in ["Rice", "Potato", "Jute"]:
    g = cmp_[cmp_.crop == c]
    base = 1.5 if c == "Rice" else 1.0
    put(f"faoYear{c}AreaWithin", int(((g.ra - 1).abs() <= 0.01).sum()))
    put(f"faoYear{c}ProdWithin", int(((g.rp * (1.5 if c == 'Rice' else 1) - 1).abs() <= 0.01).sum()))
    put(f"faoYear{c}N", len(g))
lag = pd.DataFrame(f["lag_test"]).set_index(["crop", "offset_years"]).r_changes
for c, n in [("Rice", "Rice"), ("Potato", "Potato"), ("Jute", "Jute")]:
    put(f"lag{n}Zero", lag[(c, 0)], 2); put(f"lag{n}Minus", lag[(c, -1)], 2); put(f"lag{n}Plus", lag[(c, 1)], 2)
us = pd.DataFrame(f["usda"]).set_index("measure")
put("usdaProdR", us.loc["Production", "r"], 3); put("usdaProdChg", us.loc["Production", "r_changes"], 2)
put("usdaAreaR", us.loc["Area", "r"], 3); put("usdaAreaChg", us.loc["Area", "r_changes"], 2)
put("usdaProdRatio", us.loc["Production", "median_ratio"], 3); put("usdaN", int(us.loc["Production", "n"]))
ev = pd.DataFrame(f["events"]).set_index("year")
for y, k in [(1988, "EightyEight"), (1998, "NinetyEight"), (2007, "Sidr"), (2017, "Haor")]:
    e = ev.loc[y]
    put(f"ev{k}Aff", e.change_affected_pct, 1); put(f"ev{k}AffAbs", abs(e.change_affected_pct), 1)
    put(f"ev{k}Other", e.change_other_pct if pd.notna(e.change_other_pct) else 0, 1)
    put(f"ev{k}OtherAbs", abs(e.change_other_pct) if pd.notna(e.change_other_pct) else 0, 1)
    put(f"ev{k}Falling", int(e.n_falling)); put(f"ev{k}N", int(e.n_units)); put(f"ev{k}Worst", e.worst)
    if k == "NinetyEight":
        a8, b8 = int(ev.loc[1988].n_falling), int(e.n_falling)
        put("evFloodFalling", f"{a8} of the 23 former districts falling in each year" if a8 == b8 else
            f"{a8} and {b8} of the 23 former districts falling")
    put(f"ev{k}WorstPct", e.worst_pct, 1); put(f"ev{k}Rain", e.season_rain_vs_median, 2)
gd = pd.DataFrame(f["gdhy"]).set_index("comparison")
put("gdhyAmanR", gd.iloc[0].median_r, 2); put("gdhyAmanPos", 100 * gd.iloc[0].share_positive, 0); put("gdhyBoroR", gd.iloc[1].median_r, 2)
put("gdhyN", int(gd.iloc[0].n_units))
cg = f["cru_vs_gsod"]
put("cgStations", cg["tmax"]["stations"]); put("cgDistricts", cg["tmax"]["districts"])
for v, n in [("tmax", "Tmax"), ("tmin", "Tmin"), ("rain", "Rain")]:
    put(f"cg{n}Med", cg[v]["r_median"], 2); put(f"cg{n}Lo", cg[v]["r_min"], 2); put(f"cg{n}Hi", cg[v]["r_max"], 2)
put("cgTmaxBias", cg["tmax"]["bias_median"], 1); put("cgTminBias", cg["tmin"]["bias_median"], 1); put("cgRainRatio", cg["rain"]["bias_median"], 2)
sup = pd.read_csv(T / "cru_station_support_by_year.csv").set_index("year")
put("cruTmxTwentyFour", sup.loc[2024, "tmx"], 1); put("cruPreTwentyFour", sup.loc[2024, "pre"], 1)
put("cruTmxTypical", sup.loc[2014:2022, "tmx"].median(), 1)
put("cruZeroPct", 100 * f["cru_support"]["zero_tmx_share"], 1)
nat = pd.read_csv(T / "national_totals.csv").set_index(["crop", "year"])
put("natBoroAreaFirst", nat.loc[("Boro", 1984), "area_acres"] / 1e6, 1); put("natBoroAreaLast", nat.loc[("Boro", 2025), "area_acres"] / 1e6, 1)
put("natAusAreaFirst", nat.loc[("Aus", 1983), "area_acres"] / 1e6, 1); put("natAusAreaLast", nat.loc[("Aus", 2024), "area_acres"] / 1e6, 1)
put("natPotatoProdFirst", nat.loc[("Potato", 1984), "production"] / 1e6, 1); put("natPotatoProdLast", nat.loc[("Potato", 2025), "production"] / 1e6, 1)
put("natBoroProdLast", nat.loc[("Boro", 2025), "production"] / 1e6, 1); put("natAmanProdLast", nat.loc[("Aman", 2024), "production"] / 1e6, 1)
am = nat.loc["Aman"].area_acres
put("amanAreaMin", am.min() / 1e6, 1); put("amanAreaMax", am.max() / 1e6, 1)
bp = nat.loc["Boro"].production; ap = nat.loc["Aman"].production
put("boroAboveAmanSince", year=True, v=int(min(y for y in bp.index if all(bp.get(t, 0) > ap.get(t, 1e12) for t in bp.index if t >= y and t in ap.index))))
sr = f["satellite_rice_2017"]
for c in ("Aman", "Boro", "Aus"):
    put(f"sat{c}R", sr[c]["r"], 2); put(f"sat{c}Rlog", sr[c]["r_log"], 2); put(f"sat{c}Rho", sr[c]["rho"], 2)
    put(f"sat{c}Ratio", sr[c]["national_ratio"], 2); put(f"sat{c}N", sr[c]["n"])
# revisions between editions (same definition as the edition-agreement check: a difference of at least one acre or
# tonne; smaller differences come from editions that print decimals)
ve = pd.read_csv(PKG / "metadata/yearbook_values_by_edition.csv")
ve = ve[ve.unit.isin(cd.district.unique()) & (ve.fy >= "2010-11")]
gv = ve.groupby(["crop", "fy", "unit"]).agg(n=("edition", "nunique"), a0=("area", "min"), a1=("area", "max"),
                                             p0=("production", "min"), p1=("production", "max"))
gv = gv[gv.n > 1]
da, dp = gv.a1 - gv.a0, gv.p1 - gv.p0
whole = (da >= 1) | (dp >= 1); frac = ((da > 0) | (dp > 0)) & ~whole
assert int(whole.sum()) == f["edition_pairs_n"] - f["edition_pairs_identical"], (int(whole.sum()), f["edition_pairs_n"], f["edition_pairs_identical"])
pct = 100 * pd.concat([da / gv.a1.where(gv.a1 > 0), dp / gv.p1.where(gv.p1 > 0)], axis=1).max(axis=1)
put("nRevMulti", len(gv)); put("nRevUnit", int(whole.sum())); put("nRevFrac", int(frac.sum()))
put("nRevUnitTiny", int((whole & (pct < 0.01)).sum())); put("nRevUnitMid", int((whole & (pct >= 0.01) & (pct < 1)).sum()))
put("nRevLarge", WORDS.get(int((whole & (pct >= 1)).sum()), int((whole & (pct >= 1)).sum())))
big = cd.loc[cd.production_revision_pct.idxmax()]
put("revBigDistrict", big.district); put("revBigCrop", big.crop.lower()); put("revBigFy", big.fy_label)
put("revBigArea", big.area_revision_pct, 0); put("revBigProd", big.production_revision_pct, 0)
# gridded products built from subnational statistics
ar = f["asiariceyield4km"]
for c in ("Aus", "Aman", "Boro"):
    put(f"ary{c}R", ar["district"][c]["r"], 2); put(f"ary{c}Yy", ar["district"][c]["r_year_to_year"], 2)
    put(f"ary{c}Rf", ar["former_district"][c]["r"], 2); put(f"ary{c}Yyf", ar["former_district"][c]["r_year_to_year"], 2)
    put(f"ary{c}Season", ar["district"][c]["season"])
ratios = [ar[p][c]["median_ratio"] for p in ar for c in ar[p]]
put("aryRatioLo", min(ratios), 1); put("aryRatioHi", max(ratios), 1)
put("aryN", sum(ar["district"][c]["n"] for c in ar["district"])); put("aryNf", sum(ar["former_district"][c]["n"] for c in ar["former_district"]))
sp = f["spam2010"]
for c in ("Rice", "Potato", "Jute"):
    put(f"spam{c}R", sp[c]["r"], 2); put(f"spam{c}Ratio", sp[c]["total_ratio"], 2); put(f"spam{c}N", sp[c]["n"])
# climate products vs GSOD over the same station-months
cv = f.get("climate_vs_gsod", {})
for prod, k in [("CHIRPS", "chirps"), ("ERA5-Land", "era")]:
    for v, n in [("tmax", "Tmax"), ("tmin", "Tmin"), ("rain", "Rain")]:
        if prod in cv and v in cv[prod]:
            put(f"{k}{n}Med", cv[prod][v]["r_median"], 2)
            put(f"{k}{n}Bias", cv[prod][v]["bias_median"], 2 if v == "rain" else 1)
            put(f"{k}{n}BiasAbs", abs(cv[prod][v]["bias_median"]), 2 if v == "rain" else 1)
for name, fn in [("Chirps", "chirps_monthly_district.csv"), ("Era", "era5land_monthly_district.csv")]:
    if (PKG / "data" / fn).exists():
        put(f"nMonth{name}District", len(pd.read_csv(PKG / "data" / fn)))
if (PKG / "data/chirps_monthly_district.csv").exists():
    ch = pd.read_csv(PKG / "data/chirps_monthly_district.csv"); cru = pd.read_csv(PKG / "data/cru_monthly_district.csv")
    j = ch.merge(cru[["district", "year", "month", "rain_total_mm"]], on=["district", "year", "month"], suffixes=("_ch", "_cru"))
    put("chirpsCruR", j.rain_total_mm_ch.corr(j.rain_total_mm_cru), 2); put("chirpsCruRatio", j.rain_total_mm_ch.mean() / j.rain_total_mm_cru.mean(), 2)
# MODIS vegetation layer
if (PKG / "data/modis_vi_district.csv").exists():
    vi = pd.read_csv(PKG / "data/modis_vi_district.csv"); ms = pd.read_csv(PKG / "data/modis_season_district.csv")
    put("nModisViDistrict", len(vi)); put("nModisViFormer", len(pd.read_csv(PKG / "data/modis_vi_former_district.csv")))
    put("modisComposites", vi.start.nunique()); put("modisFirst", vi.start.min()[:4], year=True); put("modisLast", vi.start.max()[:4], year=True)
    put("modisSeasonWith", int(ms.ndvi_max.notna().sum())); put("modisSeasonN", len(ms))
    put("modisValidMedian", 100 * vi[vi["mask"] == "rice_any"].valid_share.median(), 0)
    mo = pd.to_datetime(vi.start).dt.month
    put("modisValidMonsoon", 100 * vi[(vi["mask"] == "rice_any") & mo.between(6, 9)].valid_share.median(), 0)
    put("modisValidDry", 100 * vi[(vi["mask"] == "rice_any") & mo.isin([12, 1, 2, 3])].valid_share.median(), 0)
# FAOSTAT rice years outside 1%: years that equal the agricultural-year total (Aus and Aman of year Y and the Boro
# harvested in Y+1) instead of the harvest-year total
crf = cr[cr.crop.isin(["Aus", "Aman", "Boro"])]
fyt = crf.groupby("fy_label").production.sum(min_count=69)
rice = cmp_[cmp_.crop == "Rice"].set_index("year")
off = [y for y in rice.index if abs(rice.loc[y, "prod_t"] * 1.5 / rice.loc[y, "Production"] - 1) > 0.01]
fy_match = [y for y in off if f"{y}-{(y + 1) % 100:02d}" in fyt.index and
            abs(fyt[f"{y}-{(y + 1) % 100:02d}"] * 1.5 / rice.loc[y, "Production"] - 1) <= 0.01]
rest = [y for y in off if y not in fy_match]
put("faoOffN", len(off)); put("faoOffFirst", min(off), year=True); put("faoOffLast", max(off), year=True)
put("faoFyMatchN", len(fy_match)); put("faoRestN", WORDS.get(len(rest), len(rest)))
put("faoRestYears", ", ".join(map(str, rest[:-1])) + " and " + str(rest[-1]) if len(rest) > 1 else ", ".join(map(str, rest)))
# benchmark table (validation/benchmark/benchmark_table.csv)
bm = f["benchmark"]
for crop in ("Aus", "Aman", "Boro", "Jute", "Potato"):
    for d, dk in (("temporal", "T"), ("spatial", "S")):
        for fs, fk in (("trend", "Trend"), ("cru", "Cru"), ("climate", "Clim"), ("climate_ndvi", "Ndvi")):
            put(f"bm{crop}{dk}{fk}", bm[f"{crop}|{d}|{fs}"]["r2"], 2)
        put(f"bm{crop}{dk}N", bm[f"{crop}|{d}|trend"]["n"])
gain = {c: max(bm[f"{c}|spatial|{fs}"]["r2"] for fs in ("cru", "climate", "climate_ndvi")) - bm[f"{c}|spatial|trend"]["r2"]
        for c in ("Aus", "Aman", "Boro", "Jute", "Potato")}
ng = sum(v > 0 for v in gain.values())
put("bmSpatialGainN", "all five crops" if ng == 5 else f"{WORDS.get(ng, ng)} of the five crops")
put("bmSpatialGainLo", min(gain.values()), 2); put("bmSpatialGainHi", max(gain.values()), 2)
tbest = {c: max(bm[f"{c}|temporal|{fs}"]["r2"] for fs in ("cru", "climate", "climate_ndvi")) - bm[f"{c}|temporal|trend"]["r2"]
         for c in ("Aus", "Aman", "Boro", "Jute", "Potato")}
put("bmTemporalGainMax", max(tbest.values()), 2)
(PKG / "validation/numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(len(M), "macros"); print({k: M[k] for k in list(M)[:12]})
