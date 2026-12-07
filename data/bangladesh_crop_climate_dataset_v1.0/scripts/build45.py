"""Clean the rows extracted from the BBS 45 Years book (agricultural years 1983-84 to 2009-10).

Units: 23 former districts ("regions") while BBS reported them; the 64 districts once BBS reported districts.
Every change to a printed value is listed in CORRECTIONS with its reason and written to the corrections log.
"""
import sys, json
import pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bbs_rows import DISTRICTS, REGIONS

SINGLE = ["Bandarban", "Khagrachhari", "Rangamati", "Kishoreganj", "Tangail"]
LAST_BOOK_YEAR = "2009-10"
REGION_YEARS = {"Aus": "2005-06", "Aman": "2005-06", "Boro": "2005-06", "Jute": "2003-04", "Potato": "2002-03"}

# (crop, fy, unit or "*" for all units of that crop-year) -> (action, reason)
CORRECTIONS = {
    ("Aus", "1987-88", "*"): ("production_na",
        "Local Aus production printed at about one tenth of plausible values in 21 of 23 regions (digit lost); "
        "the book's national series repeats the error"),
    ("Aus", "1992-93", "*"): ("drop", "1992-93 block is a copy of 1991-92 in every region"),
    ("Aus", "1995-96", "*"): ("total_from_local_hyv",
        "Pajam and Total columns of 1995-96 overprinted with 1996-97 values; total = Local + HYV (Pajam about 0.2%)"),
    ("Aman", "1997-98", "Rangpur"): ("total_from_components", "total production printed as 0"),
    ("Boro", "2003-04", "Bandarban"): ("total_from_components", "total area printed as 0"),
    ("Potato", "1994-95", "*"): ("drop", "1994-95 table is a copy of 1993-94"),
    ("Potato", "2003-04", "*"): ("drop", "Table 3.26 prints identical blocks for 2003-04 and 2004-05; the values "
                                          "match the book's national production for 2004-05, not 2003-04"),
    ("Potato", "2004-05", "*"): ("flag", "values printed twice in Table 3.26 (under 2003-04 and 2004-05); assigned "
                                         "to 2004-05 by the national production series"),
    ("Potato", "2009-10", "Patuakhali"): ("total_from_components", "total area column shifted by one row"),
    ("Potato", "2009-10", "Barguna"): ("total_from_components", "total area column shifted by one row"),
}
MANUAL = {   # rows that lost a cell in the PDF text layer; values fixed by components and totals of the same row
    ("Jute", "1983-84", "Chittagong"): (145.0, 310.0, "jute production cell blank; equals total (no mesta)"),
    ("Jute", "1984-85", "Chittagong"): (140.0, 240.0, "row lost one cell; values from the 1984-85 block"),
    ("Potato", "2001-02", "Rangpur"): (67420.0, 220605.0, "Indian potato production cell blank; total printed"),
}


def main(raw_csv, out_csv, log_csv):
    d = pd.read_csv(raw_csv)
    d = d[d.fy <= LAST_BOOK_YEAR].copy()
    d["cells"] = d.cells.map(json.loads)
    out, log = [], []
    for (crop, fy), g in d.groupby(["crop", "fy"]):
        level = "region" if fy <= REGION_YEARS[crop] else "district"
        if level == "region":
            u = g[g.level == "region"]
        else:
            u = g[g.level == "district"].copy()
            r = g[(g.level == "region") & g.unit.isin(SINGLE + ["Mymensingh"])].copy()
            r = r[~r.unit.isin(u.unit)]
            r["flag_label"] = r.unit.map(lambda x: "region_row_is_district" if x == "Mymensingh" else "")
            u = pd.concat([u, r])
        u = u.drop_duplicates(["unit", "area", "production"])        # rows printed twice across a page break
        for row in u.itertuples():
            key = (crop, fy, row.unit)
            area, prod, flag, note = row.area, row.production, "", ""
            if getattr(row, "flag_label", "") == "region_row_is_district":
                flag, note = "label_corrected", "printed as 'Mymensingh Region'; checked against the national total"
            if key in MANUAL:
                area, prod, note = MANUAL[key]
                flag = "cell_recovered"
            act = CORRECTIONS.get(key) or CORRECTIONS.get((crop, fy, "*"))
            if act:
                a, why = act
                c = row.cells
                if a == "drop":
                    log.append(dict(crop=crop, fy=fy, unit=row.unit, action=a, reason=why, table=row.table, page=row.page))
                    continue
                if a == "production_na":
                    prod, flag, note = float("nan"), "production_unusable", why
                elif a == "total_from_local_hyv":
                    area, prod, flag, note = c[0] + c[2], c[1] + c[3], "total_reconstructed", why
                elif a == "total_from_components":
                    area, prod, flag, note = sum(c[0:-2:2]), sum(c[1:-2:2]), "total_reconstructed", why
                elif a == "flag":
                    flag, note = "source_duplicated", why
                log.append(dict(crop=crop, fy=fy, unit=row.unit, action=a, reason=why, table=row.table, page=row.page,
                                printed_area=row.area, printed_production=row.production, area=area, production=prod))
            elif key in MANUAL:
                log.append(dict(crop=crop, fy=fy, unit=row.unit, action="cell_recovered", reason=note, table=row.table,
                                page=row.page, printed_area=row.area, printed_production=row.production, area=area,
                                production=prod))
            out.append(dict(crop=crop, fy=fy, level=level, unit=row.unit, area_acres=area, production=prod,
                            source="BBS_45Y", source_table=row.table, source_page=row.page, edition="45 Years (2018)",
                            flag=flag, note=note))
    o = pd.DataFrame(out)
    o.to_csv(out_csv, index=False)
    pd.DataFrame(log).to_csv(log_csv, index=False)
    return o


if __name__ == "__main__":
    o = main(*sys.argv[1:4])
    cnt = o.groupby(["crop", "level"]).agg(years=("fy", "nunique"), units=("unit", "nunique"))
    print(cnt.to_string())
    bad = o.groupby(["crop", "fy", "level"]).unit.nunique().reset_index()
    bad = bad[((bad.level == "region") & (bad.unit != 23)) | ((bad.level == "district") & (bad.unit != 64))]
    print("crop-years with an unexpected number of units:"); print(bad.to_string())
    print(o.flag.value_counts().to_string())
