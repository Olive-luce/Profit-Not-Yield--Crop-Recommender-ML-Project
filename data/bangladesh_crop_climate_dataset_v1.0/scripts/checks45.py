"""Checks on the extracted 45 Years rows: units vs national row, national row vs the book's national summary series,
and blocks copied between years."""
import re, sys
import pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bbs_rows import read_pages

txt, raw = sys.argv[1], sys.argv[2]
lines = read_pages(txt)
# national summary series: "sl  fy  area  area_lakh_ha  production  production_lakh  yield"
SUMM = {"Aus": (520, 625), "Aman": (1810, 1910), "Boro": (3930, 4030), "Jute": (6330, 6430), "Potato": (7270, 7370)}
nat = []
for crop, (a, b) in SUMM.items():
    for i in range(a, b):
        m = re.match(r"^\s*\d+\s+((?:19|20)\d\d-\d\d)\s+([\d,]+)\s+[\d.]+\s+([\d,]+)\s+[\d.]+", lines[i][1])
        if m:
            nat.append(dict(crop=crop, fy=m.group(1), s_area=float(m.group(2).replace(",", "")),
                            s_prod=float(m.group(3).replace(",", "")), s_page=lines[i][0]))
nat = pd.DataFrame(nat).drop_duplicates(["crop", "fy"])
d = pd.read_csv(raw)
print("summary series years per crop:", nat.groupby("crop").fy.agg(["min", "max", "size"]).to_dict("index"))
n = d[d.level == "national"][["crop", "fy", "area", "production", "table"]]
u = d[d.level.isin(["region"]) | ((d.level == "district") & ~d.table.isin([]))]
# sum of units per crop-year, region level where the table is a region table, else district level
lv = d[d.level.isin(["district", "region"])].groupby(["crop", "fy"])["level"].agg(lambda s: "district" if (s == "district").sum() >= 40 else "region")
rows = []
for (crop, y), level in lv.items():
    g = d[(d.crop == crop) & (d.fy == y) & (d.level == level)].drop_duplicates("unit")
    if level == "district":   # add single-district regions printed only as region rows
        r = d[(d.crop == crop) & (d.fy == y) & (d.level == "region") & d.unit.isin(["Bandarban", "Khagrachhari", "Rangamati", "Kishoreganj", "Tangail"])]
        r = r[~r.unit.isin(g.unit)]
        g = pd.concat([g, r])
    rows.append(dict(crop=crop, fy=y, level=level, n_units=g.unit.nunique(), u_area=g.area.sum(), u_prod=g.production.sum()))
c = pd.DataFrame(rows).merge(n, on=["crop", "fy"], how="left").merge(nat, on=["crop", "fy"], how="left")
c["units_vs_row_a"] = (c.u_area / c.area).round(4); c["units_vs_row_p"] = (c.u_prod / c.production).round(4)
c["row_vs_summ_a"] = (c.area / c.s_area).round(4); c["row_vs_summ_p"] = (c.production / c.s_prod).round(4)
c["units_vs_summ_a"] = (c.u_area / c.s_area).round(4); c["units_vs_summ_p"] = (c.u_prod / c.s_prod).round(4)
flag = c[(c[["units_vs_row_a", "units_vs_row_p", "row_vs_summ_a", "row_vs_summ_p"]].sub(1).abs() > 0.002).any(axis=1)]
print(flag[["crop", "fy", "level", "n_units", "units_vs_row_a", "units_vs_row_p", "row_vs_summ_a", "row_vs_summ_p", "units_vs_summ_a", "units_vs_summ_p"]].to_string())
print("crop-years checked:", len(c), " flagged:", len(flag))
# copied blocks: same unit has identical (area, production) in two different years
k = d[d.level.isin(["district", "region"]) & d.area.notna()]
dup = k.groupby(["crop", "level", "unit", "area", "production"]).fy.apply(lambda s: sorted(set(s))).reset_index()
dup = dup[dup.fy.str.len() > 1]
cp = dup.groupby(["crop", dup.fy.astype(str)]).size().reset_index(name="n_units")
print("identical values in different years (n units):"); print(cp[cp.n_units >= 3].to_string())
c.to_csv(raw.replace(".csv", "_national_checks.csv"), index=False)
