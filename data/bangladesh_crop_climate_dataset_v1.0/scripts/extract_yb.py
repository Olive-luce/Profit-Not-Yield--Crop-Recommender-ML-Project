"""Extract district area and production from the BBS Yearbook of Agricultural Statistics (pdftotext -layout).

Every district table of the five crops is read: totals and, where printed, the variety tables (Local, HYV, Hybrid,
Broadcast, Transplant). Each table gives two agricultural years with area (acres, hectares), yield (per acre, per
hectare) and production. Rows are checked internally (hectares vs acres, yields vs production/area).
"""
import re, sys, os, json
import pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bbs_rows import read_pages, rows_in, DIVISIONS

CROP = {"Aus": r"\baus\b", "Aman": r"\baman\b", "Boro": r"\bboro\b", "Potato": r"\bpotato\b", "Jute": r"\bjute\b"}
EXCLUDE = re.compile(r"(?i)damage|export|seed\s*bed|import|price|wage|laushak|flood|index|cost")
YR = re.compile(r"((?:19|20)\d\d)\s*-\s*(?:(?:19|20)(\d\d)|(\d\d))(?!\d)")
MAUND_PER_T = 1000 / 37.3242
SINGLE = ["Bandarban", "Khagrachhari", "Rangamati", "Kishoreganj", "Tangail"]
ED = {f"YB{e}": e for e in (2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2022, 2023, 2024, 2025)}   # file_id -> edition


def fy(y):
    return f"{y}-{(y + 1) % 100:02d}"


def component(title):
    t = title.lower()
    if re.search(r"total", t):
        return "Total"
    if re.search(r"hybrid", t):
        return "Hybrid"
    if re.search(r"hyv|high yielding", t):
        return "HYV"
    if re.search(r"broadcast|bona", t):
        return "Broadcast"
    if re.search(r"transplant|l\.\s*t\b", t):
        return "Transplant"
    if re.search(r"local", t):
        return "Local"
    return "Total"      # jute tables have no varieties


def find_tables(lines):
    anytab = [i for i, (p, l) in enumerate(lines) if re.search(r"(?i)^\W*table\b|\btable\s*[-:]?\s*\d", l)]
    hits = []
    for i, (p, l) in enumerate(lines):
        if not re.search(r"(?i)\btable\b", l) or EXCLUDE.search(l):
            continue
        if not re.search(r"(?i)estimat|area and production", l):
            continue
        crops = [c for c, rx in CROP.items() if re.search(rx, l, re.I)]
        if len(crops) != 1:
            continue
        hits.append((crops[0], component(l), i, l.strip()))
    import bisect
    for crop, comp, i, title in hits:
        k = bisect.bisect_right(anytab, i)
        j = anytab[k] if k < len(anytab) else i + 250      # a table ends at the next table title of any kind
        yield crop, comp, i, min(j, i + 250), title


def header_years(lines, i, n_needed):
    ys = []
    for _, l in lines[i:i + 12]:
        if re.match(r"^\s*1\s+[A-Za-z]", l):      # first data row
            break
        for a, b4, b2 in YR.findall(l):
            y = int(a)
            if fy(y) not in ys:
                ys.append(fy(y))
    ys = sorted(ys)
    if len(ys) > n_needed:
        ys = ys[-n_needed:]
    if len(ys) == 1 and n_needed == 2:          # typo in the second label (e.g. "2020-22")
        ys = [ys[0], fy(int(ys[0][:4]) + 1)]
    return ys


def year_split(lines, i, ys2):
    """Column of the boundary between the two year blocks: midpoint of the two year labels in the header."""
    pos = {}
    for _, l in lines[i:i + 12]:
        if re.match(r"^\s*1\s+[A-Za-z]", l):
            break
        for m in YR.finditer(l):
            pos.setdefault(fy(int(m.group(1))), (m.start() + m.end()) / 2)
    return (pos[ys2[0]] + pos[ys2[1]]) / 2 if all(y in pos for y in ys2) else None


NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?|(?<!\S)-(?!\S)")


def extract(path, edition):
    lines = read_pages(path)
    out = []
    for crop, comp, a, b, title in find_tables(lines):
        rows = list(rows_in(lines, a + 1, b))
        ncell = pd.Series([len(r["cells"]) for r in rows if r["kind"] == "district"]).mode()
        if ncell.empty or ncell.iloc[0] % 5:
            continue
        nyear = int(ncell.iloc[0] // 5)
        ty = sorted({fy(int(x[0])) for x in YR.findall(title)})
        if len(ty) == 2 and nyear == 2 and int(ty[1][:4]) - int(ty[0][:4]) == 1:
            ys = ty          # the title names both years; column headers are sometimes stale copies
        else:
            ys = header_years(lines, a + 1, nyear)
        if len(ys) != nyear:
            continue
        # a two-year table in which most rows print only one year (a new variety table, or rows the text layer
        # breaks): the year of each five-cell row is taken from the column position of its numbers
        split = None
        if nyear == 1:
            ys2 = header_years(lines, a + 1, 2)
            if len(ys2) == 2:
                split = (ys2, year_split(lines, a + 1, ys2))
        maxsl = 0
        for r in rows:
            c, kind, unit = r["cells"], r["kind"], r["unit"]
            if kind == "region" and unit in SINGLE:
                kind = "district"
            elif kind == "region" and unit == "Mymensingh":
                kind = "region_mym"
            if kind == "district" and r["sl"] is not None:
                sl = int(r["sl"])
                # a repeated low serial on a division name is a division subtotal printed without "Division"
                if sl <= maxsl and unit in DIVISIONS and not re.search(r"(?i)reg", r["raw_name"]):
                    kind = "division?"
                else:
                    maxsl = max(maxsl, sl)
            if kind == "district" and len(c) < 5 * nyear and c and all(v == 0 for v in c):
                c = [0.0] * (5 * nyear)       # a row of dashes with blank cells: no crop
            if kind not in ("district", "region", "region_mym", "national"):
                continue
            base = dict(edition=edition, crop=crop, component=comp, level=kind, unit=unit, raw_name=r["raw_name"],
                        page=r["page"], line=r["line"], title=title[:90])
            if len(c) != 5 * nyear:
                out.append(dict(base, fy=None, status=f"cells={len(c)}", cells=json.dumps(c)))
                continue
            row_ys = ys
            if split is not None:
                toks = list(NUM.finditer(lines[r["line"] - 1][1]))
                if split[1] is not None and len(toks) >= 5:
                    row_ys = [split[0][0] if toks[-5].start() < split[1] else split[0][1]]
                elif all(v == 0 for v in c):
                    row_ys = [split[0][1]]          # a row of dashes: no crop
                else:
                    out.append(dict(base, fy=None, status="year_ambiguous", cells=json.dumps(c)))
                    continue
            for k, y in enumerate(row_ys):
                ac, ha, ya, yh, pr = c[5 * k:5 * k + 5]
                st = []
                if ac > 0:
                    # tolerances allow for rounding of printed values (hectares and production to integers,
                    # yields to two decimals)
                    if abs(ha - 0.404686 * ac) > max(1.0, 0.01 * ac):
                        st.append("ha")
                    f = 1 if crop == "Jute" else MAUND_PER_T
                    exp_a = ya * ac / f                       # production implied by yield per acre
                    exp_h = yh * ac * 0.404686                # production implied by yield per hectare
                    if not (abs(pr - exp_a) <= max(2.0, 0.02 * pr) or abs(pr - exp_a) <= 0.006 * ac / f):
                        st.append("yield_acre")
                    if not (abs(pr - exp_h) <= max(2.0, 0.02 * pr) or abs(pr - exp_h) <= 0.0006 * ac * 0.404686):
                        st.append("yield_ha")
                elif pr > 0:
                    st.append("prod_without_area")
                out.append(dict(base, fy=y, area=ac, area_ha=ha, production=pr, status=",".join(st) or "ok",
                                cells=json.dumps(c[5 * k:5 * k + 5])))
    return pd.DataFrame(out)


if __name__ == "__main__":
    D, outp = sys.argv[1], sys.argv[2]
    df = pd.concat([extract(os.path.join(D, f + ".txt"), e) for f, e in ED.items()], ignore_index=True)
    df.to_csv(outp, index=False)
    ok = df[df.fy.notna() & (df.level == "district")]
    tab = ok.groupby(["crop", "edition", "component"]).apply(
        lambda g: f"{'/'.join(s[2:] for s in sorted(g.fy.unique()))}:{g.unit.nunique()}", include_groups=False).unstack()
    print(tab.to_string())
    print(df.status.value_counts().head(12).to_string())
