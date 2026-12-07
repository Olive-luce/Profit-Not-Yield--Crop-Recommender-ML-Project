"""Choose one value per crop, agricultural year and district from the Yearbook editions.

Candidate per edition: the Total table row if it passes the checks, else the sum of the variety tables if every
variety row passes. Valid row: hectares agree with acres and production agrees with at least one printed yield.
The latest edition with a valid candidate is used; the others are kept for the revision check.
"""
import sys, json
import pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bbs_rows import DISTRICTS

raw = pd.read_csv(sys.argv[1])
raw = raw[raw.fy.notna()]
VARS = {"Aus": ["Local", "HYV", "Hybrid"], "Aman": ["Broadcast", "Transplant", "HYV", "Hybrid"],
        "Boro": ["Local", "HYV", "Hybrid"], "Potato": ["Local", "HYV"], "Jute": []}


def valid(st):
    """Acres and production are the values used: valid when production agrees with at least one printed yield.
    A hectare misprint alone does not invalidate the row (it is kept as a flag)."""
    s = set(str(st).split(","))
    return not {"yield_acre", "yield_ha"} <= s and "prod_without_area" not in s


raw["valid"] = raw.status.map(valid)


def shift_fy(f, s):
    y = int(f[:4]) + s
    return f"{y}-{(y + 1) % 100:02d}"


# Page-level year check: consecutive editions repeat the shared year identically, so a page whose values match
# other editions only after shifting its year labels by one has a stale header. Such pages are relabelled.
raw["page_key"] = raw.edition.astype(str) + "|" + raw.crop + "|" + raw.component + "|" + raw.page.astype(str)
key = raw[raw.level == "district"].set_index(["crop", "component", "unit", "fy", "edition"])[["area", "production"]]
lookup = {}
for (crop, comp, unit, f, ed), v in key.iterrows():
    lookup.setdefault((crop, comp, unit, f), []).append((ed, v.area, v.production))
shifts = []
for pk, g in raw[raw.level == "district"].groupby("page_key"):
    score = {}
    for s in (-1, 0, 1):
        hit = tot = 0
        for r in g.itertuples():
            others = [o for o in lookup.get((r.crop, r.component, r.unit, shift_fy(r.fy, s)), []) if o[0] != r.edition]
            if others and r.area > 0:
                tot += 1
                hit += any(o[1] == r.area and o[2] == r.production for o in others)
        score[s] = (hit / tot if tot else 0, tot)
    best = max(score, key=lambda s: score[s][0])
    # relabel only when other editions print the page's years as labelled and disagree with it (score[0] needs
    # evidence too), so that a page is never moved onto another page's mislabelled years
    if best != 0 and score[best][0] >= 0.5 and score[0][0] <= 0.2 and score[best][1] >= 5 and score[0][1] >= 5:
        shifts.append(dict(page_key=pk, shift=best, match_shifted=round(score[best][0], 2), match_as_labelled=round(score[0][0], 2)))
shifts = pd.DataFrame(shifts, columns=["page_key", "shift", "match_shifted", "match_as_labelled"])
for r in shifts.itertuples():
    m = raw.page_key == r.page_key
    raw.loc[m, "fy"] = raw.loc[m, "fy"].map(lambda f: shift_fy(f, r.shift))
    raw.loc[m, "status"] = raw.loc[m, "status"] + f";year_label_shifted_{r.shift:+d}"
shifts.to_csv(sys.argv[2].replace(".csv", "_page_shifts.csv"), index=False)
print("pages relabelled:", len(shifts)); print(shifts.to_string())
d = raw[raw.level.isin(["district", "region_mym"])].copy()
d.loc[d.level == "region_mym", "unit"] = "Mymensingh*"   # resolved below
cand = []
for (crop, fy, ed), g in d.groupby(["crop", "fy", "edition"]):
    tot = g[g.component == "Total"].drop_duplicates("unit", keep="first").set_index("unit")
    comps = g[g.component != "Total"]
    cc = comps.groupby("component").unit.nunique()
    expected = set(cc.index)                    # every variety table printed for this crop and year
    for unit in sorted(set(g.unit)):
        row = None
        if unit in tot.index and tot.loc[unit, "valid"]:
            t = tot.loc[unit]
            row = dict(area=t.area, production=t.production, how="total_table", page=t.page)
        c = comps[comps.unit == unit].drop_duplicates("component", keep="first")
        csum = None
        if len(c) and c.valid.all() and expected and set(c.component) >= expected:
            # Hybrid tables start in 2023-24 for Aus and Aman; earlier, varieties without a table are zero
            csum = dict(area=c.area.sum(), production=c.production.sum(), n=len(c), comps="+".join(sorted(c.component)))
        if row is None and csum is not None:
            row = dict(area=csum["area"], production=csum["production"], how="sum_of_varieties:" + csum["comps"],
                       page=int(c.page.iloc[0]))
        if row is not None:
            if csum is not None and row["how"] == "total_table":
                row["check_vs_varieties"] = round(row["area"] - csum["area"]), round(row["production"] - csum["production"])
            cand.append(dict(crop=crop, fy=fy, edition=ed, unit=unit, **row))
cand = pd.DataFrame(cand)
# "Mymensingh Region" rows in the 2012-2013 editions hold the Mymensingh district (checked against the 2014 edition)
mym = cand.unit == "Mymensingh*"
has = cand[cand.unit == "Mymensingh"].set_index(["crop", "fy", "edition"]).index
cand.loc[mym, "how"] = cand.loc[mym, "how"] + ";region_row_as_district"
cand.loc[mym, "unit"] = "Mymensingh"
cand = cand.drop_duplicates(["crop", "fy", "edition", "unit"], keep="first")
cand.to_csv(sys.argv[2].replace(".csv", "_candidates.csv"), index=False)
# one base edition per crop and year: the latest edition with values for at least 60 districts; districts it lacks
# are taken from the other edition and flagged
nd = cand[cand.unit.isin(DISTRICTS)].groupby(["crop", "fy", "edition"]).unit.nunique().reset_index(name="n")
base = nd[nd.n >= 60].sort_values("edition").groupby(["crop", "fy"]).tail(1).set_index(["crop", "fy"]).edition
parts = []
for (crop, fy), g in cand.groupby(["crop", "fy"]):
    be = base.get((crop, fy))
    if be is None:
        be = g.edition.max()
    b = g[g.edition == be].copy()
    b["edition_role"] = "base"
    rest = g[(g.edition != be) & ~g.unit.isin(b.unit)].sort_values("edition").groupby("unit").tail(1).copy()
    rest["edition_role"] = "filled_from_other_edition"
    parts += [b, rest]
best = pd.concat(parts, ignore_index=True)
cov = best[best.unit.isin(DISTRICTS)].groupby(["crop", "fy"]).unit.nunique().unstack(0)
print("districts with a value (of 64):"); print(cov.to_string())
miss = {(c, f): sorted(set(DISTRICTS) - set(best[(best.crop == c) & (best.fy == f)].unit)) for c, f in cov.stack().index}
for k, v in miss.items():
    if v:
        print(k, v)
best.to_csv(sys.argv[2], index=False)
# disagreement between Total table and sum of varieties within an edition
cv = cand.dropna(subset=["check_vs_varieties"]) if "check_vs_varieties" in cand else pd.DataFrame()
if len(cv):
    bad = cv[cv.check_vs_varieties.map(lambda t: abs(t[0]) > 2 or abs(t[1]) > 2)]
    print("Total table vs sum of varieties: rows compared", len(cv), "disagree", len(bad))
