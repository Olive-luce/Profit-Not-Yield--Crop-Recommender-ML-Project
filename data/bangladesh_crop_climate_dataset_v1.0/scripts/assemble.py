"""Assemble the crop panels from the cleaned 45 Years rows (to 2009-10) and the Yearbook values (from 2010-11).

district panel: 64 districts, from the first year BBS reported districts (rice 2006-07, jute and potato 2004-05)
region panel:   23 former districts, 1983-84 to 2024-25 (district values summed where BBS reported districts)
Harvest year: Aus, Aman and jute are harvested in the first calendar year of the agricultural year, Boro and potato
in the second.
"""
import sys
import pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bbs_rows import DISTRICTS, D2R

c45, yb, outd = sys.argv[1], sys.argv[2], sys.argv[3]
b = pd.read_csv(c45)
y = pd.read_csv(yb)
y = y[(y.fy >= "2010-11") & y.unit.isin(DISTRICTS)].copy()
y = y.rename(columns={"area": "area_acres"})
y["source"] = "BBS_YB"
y["source_table"] = y["how"].str.replace(";region_row_as_district", "")
y["source_page"] = y["page"]
y["edition"] = "Yearbook " + y.edition.astype(int).astype(str)
y["flag"] = ""
y.loc[y["how"].str.contains("region_row_as_district"), "flag"] = "label_corrected"
y.loc[y["edition_role"] == "filled_from_other_edition", "flag"] = "other_edition"
y.loc[y["how"].str.startswith("sum_of_varieties"), "flag"] = (y["flag"] + ";sum_of_varieties").str.strip(";")
y["note"] = ""
y["level"] = "district"
cols = ["crop", "fy", "level", "unit", "area_acres", "production", "source", "edition", "source_table",
        "source_page", "flag", "note"]
allrows = pd.concat([b[cols], y[cols]], ignore_index=True)

# complete grid of districts for district years (missing values stay empty and are flagged)
dist = allrows[allrows.level == "district"]
grid = []
for crop, g in dist.groupby("crop"):
    for f in sorted(g.fy.unique()):
        for u in DISTRICTS:
            grid.append((crop, f, u))
grid = pd.DataFrame(grid, columns=["crop", "fy", "unit"])
dist = grid.merge(dist, on=["crop", "fy", "unit"], how="left")
dist["level"] = "district"
# a district-year unreadable in every Yearbook edition is taken from the 45 Years book when the book agrees with
# the Yearbooks for (nearly) every other district of that crop and year
raw45 = pd.read_csv(sys.argv[4]) if len(sys.argv) > 4 else None
if raw45 is not None:
    bk = raw45[(raw45.level.isin(["district", "region"])) & (raw45.status == "ok")].drop_duplicates(["crop", "fy", "unit"])
    for i in dist.index[dist.area_acres.isna()]:
        r = dist.loc[i]
        same = bk[(bk.crop == r.crop) & (bk.fy == r.fy)].merge(dist[(dist.crop == r.crop) & (dist.fy == r.fy)],
                                                               on="unit", suffixes=("_b", ""))
        agree = ((same.area - same.area_acres).abs() < 1).mean() if len(same) else 0
        hit = bk[(bk.crop == r.crop) & (bk.fy == r.fy) & (bk.unit == r.unit)]
        if len(hit) and agree >= 0.95:
            h = hit.iloc[0]
            dist.loc[i, ["area_acres", "production", "source", "edition", "source_table", "source_page", "flag", "note"]] = [
                h.area, h.production, "BBS_45Y", "45 Years (2018)", h.table, h.page, "from_45Y_book",
                f"unreadable in the Yearbooks; book agrees with the Yearbooks for {agree:.0%} of districts this year"]
dist.loc[dist.area_acres.isna() & dist.source.isna(), "flag"] = "not_readable_in_source"
dist["region"] = dist.unit.map(D2R)

# revision between Yearbook editions: every edition prints two agricultural years, so most Yearbook records appear
# in two editions. n_editions counts the editions with a valid value (1 for values from the 45 Years book);
# *_revision_pct = (largest - smallest edition value) / published value x 100, empty when only one edition exists
cand = pd.read_csv(yb.replace(".csv", "_candidates.csv"))
cand = cand[cand.unit.isin(DISTRICTS) & (cand.fy >= "2010-11")]
rv = cand.groupby(["crop", "fy", "unit"]).agg(n_editions=("edition", "nunique"), amin=("area", "min"),
                                               amax=("area", "max"), pmin=("production", "min"),
                                               pmax=("production", "max")).reset_index()
dist = dist.merge(rv, on=["crop", "fy", "unit"], how="left")
dist.loc[dist.source == "BBS_45Y", "n_editions"] = 1
multi = dist.n_editions >= 2
dist["area_revision_pct"] = (100 * (dist.amax - dist.amin) / dist.area_acres.where(dist.area_acres > 0)).where(multi).round(6)
dist["production_revision_pct"] = (100 * (dist.pmax - dist.pmin) / dist.production.where(dist.production > 0)).where(multi).round(6)
dist["n_editions"] = dist.n_editions.where(dist.area_acres.notna()).astype("Int64")
dist = dist.drop(columns=["amin", "amax", "pmin", "pmax"])

# region panel: printed region values, plus district sums for district years
reg = allrows[allrows.level == "region"].copy()
agg = dist.groupby(["crop", "fy", "region"]).agg(
    area_acres=("area_acres", lambda s: s.sum() if s.notna().all() else float("nan")),
    production=("production", lambda s: s.sum() if s.notna().all() else float("nan")),
    source=("source", lambda s: "+".join(sorted(set(s.dropna())))),
    edition=("edition", lambda s: "+".join(sorted(set(s.dropna())))),
    flag=("flag", lambda s: "sum_of_districts" + ("" if s.fillna("").eq("").all() else ";district_flags"))).reset_index()
agg = agg.rename(columns={"region": "unit"})
agg["level"] = "region"; agg["source_table"] = ""; agg["source_page"] = None; agg["note"] = ""
reg = pd.concat([reg[cols], agg[cols]], ignore_index=True)


def harvest_year(crop, f):
    y0 = int(f[:4])
    return y0 if crop in ("Aus", "Aman", "Jute") else y0 + 1


for df in (dist, reg):
    df["year"] = [harvest_year(c, f) for c, f in zip(df.crop, df.fy)]
    df["production_unit"] = df.crop.map(lambda c: "bales" if c == "Jute" else "t")
    df["yield"] = df.production / df.area_acres.where(df.area_acres > 0)
    df["area_ha"] = (df.area_acres * 0.40468564224).round(2)
    df["yield_per_ha"] = (df.production / df.area_ha.where(df.area_ha > 0)).round(6)
dist = dist.rename(columns={"unit": "district", "fy": "fy_label"})
reg = reg.rename(columns={"unit": "former_district", "fy": "fy_label"})
order_d = ["district", "region", "crop", "year", "fy_label", "area_acres", "area_ha", "production", "production_unit", "yield", "yield_per_ha",
           "n_editions", "area_revision_pct", "production_revision_pct",
           "source", "edition", "source_table", "source_page", "flag", "note"]
order_r = ["former_district", "crop", "year", "fy_label", "area_acres", "area_ha", "production", "production_unit", "yield", "yield_per_ha",
           "source", "edition", "source_table", "source_page", "flag", "note"]
dist[order_d].sort_values(["crop", "district", "year"]).to_csv(outd + "/crops_district.csv", index=False)
reg[order_r].sort_values(["crop", "former_district", "year"]).to_csv(outd + "/crops_former_district.csv", index=False)
print("district panel:", dist.groupby("crop").agg(first=("year", "min"), last=("year", "max"), rows=("year", "size"),
                                                 missing=("area_acres", lambda s: int(s.isna().sum()))).to_string())
print("former-district panel:", reg.groupby("crop").agg(first=("year", "min"), last=("year", "max"), years=("year", "nunique"),
                                                       rows=("year", "size"), missing=("area_acres", lambda s: int(s.isna().sum())),
                                                       prod_missing=("production", lambda s: int(s.isna().sum()))).to_string())
