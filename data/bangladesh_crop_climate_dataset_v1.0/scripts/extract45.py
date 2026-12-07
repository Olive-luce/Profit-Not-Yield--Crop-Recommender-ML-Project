"""Extract area and production from the BBS '45 Years Agriculture Statistics of Major Crops' (pdftotext -layout).

Output: one row per crop, agricultural year, spatial unit (district, region or national) with the total area and
production, the component values, the table and PDF page, and check results.
"""
import re, sys, json
import pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bbs_rows import read_pages, rows_in, REGIONS


def fy(y):
    return f"{y}-{(y + 1) % 100:02d}"


SPEC = {}   # table -> (crop, [fy...], pairs per year, level)
for k, y in zip(range(7, 15), range(1983, 1999, 2)):
    SPEC[f"1.1.{k}"] = ("Aus", [fy(y), fy(y + 1)], 4, "region")
for k, y in [(15, 1999), (16, 2001), (17, 2003)]:
    SPEC[f"1.1.{k}"] = ("Aus", [fy(y), fy(y + 1)], 3, "region")
SPEC["1.1.18"] = ("Aus", [fy(2005)], 3, "region")
for k, y in [(19, 2006), (20, 2008), (21, 2010), (22, 2012)]:
    SPEC[f"1.1.{k}"] = ("Aus", [fy(y), fy(y + 1)], 3, "district")
SPEC["1.1.23"] = ("Aus", [fy(2014)], 3, "district")
for k in range(10, 42):
    y = 1983 + k - 10
    SPEC[f"1.2.{k}"] = ("Aman", [fy(y)], 5 if y <= 1998 else 4, "region" if y <= 2005 else "district")
for k in range(15, 35):
    y = 1983 + k - 15
    SPEC[f"1.3.{k}"] = ("Boro", [fy(y)], 4 if y <= 1997 else 3, "region")
SPEC["1.3.35"] = ("Boro", [fy(2003), fy(2004), fy(2005)], 3, "region")   # three tables under one marker
for k in range(38, 47):
    SPEC[f"1.3.{k}"] = ("Boro", [fy(2006 + k - 38)], 4, "district")
SPEC["2.6"] = ("Jute", [fy(1983), fy(1984)], 3, "region")
SPEC["2.7"] = ("Jute", [fy(1985), fy(1986)], 3, "region")
SPEC["2.8"] = ("Jute", [fy(1987), fy(1988)], 3, "region")
SPEC["2.10"] = ("Jute", [fy(y) for y in range(1989, 1995)], 1, "region")
SPEC["2.9"] = ("Jute", [fy(y) for y in range(1995, 2001)], 1, "region")
SPEC["2.11"] = ("Jute", [fy(y) for y in range(2001, 2004)], 1, "region")
SPEC["2.12"] = ("Jute", [fy(y) for y in range(2004, 2008)], 1, "district")
SPEC["2.13"] = ("Jute", [fy(y) for y in range(2008, 2012)], 1, "district")
SPEC["2.14"] = ("Jute", [fy(y) for y in range(2012, 2015)], 1, "district")
SPEC["3.7"] = ("Potato", [fy(1983)], 4, "region")
SPEC["3.6"] = ("Potato", [fy(1984)], 4, "region")
for k in range(8, 26):
    SPEC[f"3.{k}"] = ("Potato", [fy(1985 + k - 8)], 4, "region")
for k, y in [(26, 2003), (27, 2005), (28, 2007), (29, 2009), (30, 2011)]:
    SPEC[f"3.{k}"] = ("Potato", [fy(y), fy(y + 1)], 3, "district")
SPEC["3.30b"] = ("Potato", [fy(2013)], 3, "district")   # second table under the 3.30 marker (6 cells)
SPEC["3.33"] = ("Potato", [fy(2014)], 3, "district")

SECT = [("Aus", 600, 1886), ("Aman", 1886, 3975), ("Boro", 3975, 6316), ("Jute", 6316, 7242), ("Potato", 7242, 9165)]


def segments(lines):
    marks = []
    for crop, a, b in SECT:
        for i in range(a, b):
            m = re.search(r"Table\s*[:.]?\s*([0-9]+\s*\.\s*[0-9.]+)", lines[i][1])
            if m:
                marks.append((crop, re.sub(r"\s", "", m.group(1)).rstrip("."), i))
        marks.append((crop, None, b))
    for k in range(len(marks) - 1):
        crop, tab, i = marks[k]
        if tab is not None:
            yield crop, tab, i, marks[k + 1][2]


def main(txt, out):
    lines = read_pages(txt)
    recs, issues = [], []
    for crop, tab, a, b in segments(lines):
        rs = [r for r in rows_in(lines, a, b) if r["kind"] in ("district", "region", "national")]
        if tab == "3.30":   # split by cell count: 12 cells = 3.30, 6 cells = the next table
            parts = {"3.30": [r for r in rs if len(r["cells"]) == 12], "3.30b": [r for r in rs if len(r["cells"]) == 6]}
        elif tab == "1.3.35":   # split at each national row
            parts, cur, k = {}, [], 0
            for r in rs:
                cur.append(r)
                if r["kind"] == "national":
                    parts[f"1.3.35#{k}"] = cur; cur, k = [], k + 1
        else:
            parts = {tab: rs}
        for ptab, prow in parts.items():
            key = ptab.split("#")[0]
            if key not in SPEC:
                continue
            crop_s, years, ppy, level = SPEC[key]
            if ptab.startswith("1.3.35#"):
                years = [years[int(ptab.split("#")[1])]]
            ncell = 2 * ppy * len(years)
            for r in prow:
                c = r["cells"]
                status = "ok" if len(c) == ncell else f"cells={len(c)}"
                if r["kind"] == "national":
                    unit, kind = "Bangladesh", "national"
                elif level == "region":
                    unit, kind = (r["unit"], "region") if r["unit"] in REGIONS else (r["unit"], "district?")
                else:
                    unit, kind = r["unit"], r["kind"]
                for yi, y in enumerate(years):
                    if len(c) != ncell:
                        recs.append(dict(crop=crop_s, fy=y, level=kind, unit=unit, area=None, production=None,
                                         table=key, page=r["page"], line=r["line"], raw_name=r["raw_name"], sl=r["sl"],
                                         status=status, cells=json.dumps(c)))
                        continue
                    g = c[yi * 2 * ppy:(yi + 1) * 2 * ppy]
                    ta, tp = g[-2], g[-1]
                    chk = "ok"
                    if ppy > 1:
                        sa, sp = sum(g[0:-2:2]), sum(g[1:-2:2])
                        if abs(sa - ta) > 1 or abs(sp - tp) > max(2, 0.001 * tp):
                            chk = f"sum({sa:.0f},{sp:.0f})"
                    recs.append(dict(crop=crop_s, fy=y, level=kind, unit=unit, area=ta, production=tp, table=key,
                                     page=r["page"], line=r["line"], raw_name=r["raw_name"], sl=r["sl"], status=chk,
                                     cells=json.dumps(g)))
    df = pd.DataFrame(recs)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    df = main(sys.argv[1], sys.argv[2])
    print(df.groupby(["crop", "level"]).size().unstack(fill_value=0))
    print(df.status.value_counts().head(20))
    cnt = df[df.level.isin(["district", "region"])].groupby(["crop", "fy", "level"]).unit.nunique().unstack()
    print(cnt.to_string())
