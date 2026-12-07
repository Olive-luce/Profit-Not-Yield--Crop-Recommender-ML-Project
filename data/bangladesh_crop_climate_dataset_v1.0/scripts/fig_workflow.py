"""Figure 1: sources, extraction and verification, harmonisation and data records (schematic).

Numbers shown in the figure are read from validation/facts.json and the data files.
"""
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import pandas as pd

INK, INK2, MUTED, RULE = "#1d1d1b", "#55544f", "#8f8e88", "#c9c7c0"
SRC_F, SRC_E = "#f4f2ec", "#a19f97"
PRO_F, PRO_E = "#ffffff", "#6b6a64"
CHK_F, CHK_E, CHK_T = "#e7f3ee", "#2f8a6b", "#1f6b52"
COR_F, COR_E, COR_T = "#fbece2", "#c8693a", "#9a4a22"
OUT_F, OUT_E, OUT_T = "#e9f0f9", "#2f64a8", "#1c477f"
EXT_F = "#f7f7f4"
CROP_COL = dict(zip(["Aus", "Aman", "Boro", "Jute", "Potato"], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))


def _fmt(n):
    return f"{int(round(n)):,}"


def draw(pkg, fig_dir):
    pkg, fig_dir = Path(pkg), Path(fig_dir)
    f = json.loads((pkg / "validation/facts.json").read_text())
    cd = pd.read_csv(pkg / "data/crops_district.csv")
    cr = pd.read_csv(pkg / "data/crops_former_district.csv")
    src = pd.read_csv(pkg / "metadata/sources.csv")
    cor = pd.read_csv(pkg / "metadata/corrections_45years.csv")
    n_corr = int((cor.action != "drop").sum()) + int(cd.flag.fillna("").str.contains("label_corrected").sum())

    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
    W, H = 183 / 25.4, 112 / 25.4                       # double-column width (183 mm)
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 183); ax.set_ylim(0, 112); ax.set_axis_off()

    MM_PER_PT = 0.3528

    def chars(w, size, bold=False):
        return max(8, int((w - 4.6) / ((0.56 if bold else 0.5) * size * MM_PER_PT)))

    def box(x, y, w, h, title, lines, fc, ec, tc=INK, lw=0.7, ls="-", tsize=6.4, dsize=5.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec=ec, lw=lw, ls=ls))
        t = textwrap.fill(title, chars(w, tsize, True))
        ax.text(x + 2.3, y + h - 2.3, t, fontsize=tsize, color=tc, weight="bold", va="top", ha="left", linespacing=1.15)
        nt = t.count("\n") + 1
        txt = "\n".join(textwrap.fill(l, chars(w, dsize)) for l in lines)
        ax.text(x + 2.3, y + h - 2.3 - nt * tsize * MM_PER_PT * 1.3 - 0.9, txt, fontsize=dsize, color=INK2, va="top",
                ha="left", linespacing=1.3)

    def path(pts, color=INK2, lw=0.75):
        xs, ys = zip(*pts)
        ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, solid_capstyle="butt")
        ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                                          mutation_scale=6.5))

    # column headers
    cols = [(3, 35, "a", "Sources"), (43, 47, "b", "Extraction and verification"), (95, 39, "c", "Harmonisation"),
            (139, 41, "d", "Data records")]
    for x, w, k, name in cols:
        ax.text(x, 107.2, k, fontsize=8, weight="bold", color=INK, va="baseline")
        ax.text(x + 3.6, 107.2, name, fontsize=7.2, weight="bold", color=INK, va="baseline")
        ax.plot([x, x + w], [105.4, 105.4], color=RULE, lw=0.6)

    # a sources
    box(3, 80, 35, 22, "45 Years Agriculture Statistics of Major Crops", ["BBS, 2018 edition; 216 pages",
        "former districts and districts, 1983-84 to 2009-10"], SRC_F, SRC_E)
    box(3, 54, 35, 22, "Yearbook of Agricultural Statistics", ["BBS, 13 editions, 2012-2025",
        "district totals and varieties, 2010-11 to 2024-25"], SRC_F, SRC_E)
    ax.text(3.2, 50.5, f"{len(src)} public PDF files, {_fmt(src.pages.sum())} pages;\nURL and SHA-256 of every file recorded",
            fontsize=5.2, color=MUTED, va="top", linespacing=1.3)

    # b extraction and verification
    box(43, 86, 47, 16, "Text-layer extraction", ["page, table and row of every value kept; name spellings mapped to the "
        "64 districts, 23 former districts, divisions and national totals"], PRO_F, PRO_E)
    checks = [("Row arithmetic", f"varieties sum to the total; hectares and yields agree with acres and production in "
                                  f"{100 * f['yb_rows_all_checks_ok'] / f['yb_rows_checked']:.1f}% of {_fmt(f['yb_rows_checked'])} rows"),
              ("Agreement between editions", f"shared year identical in consecutive editions for "
                                             f"{100 * f['edition_pairs_identical'] / f['edition_pairs_n']:.1f}% of {_fmt(f['edition_pairs_n'])} values"),
              ("National totals", f"district sums within 0.1% of printed totals in {f['yb_national_within_01pct']} of "
                                  f"{f['yb_national_n']} crop-years; book within 0.2% of its national series in "
                                  f"{f['book_within_02pct_of_series']} of {f['book_years_n']}")]
    for i, (t, d) in enumerate(checks):
        yy = 69.5 - i * 15.4
        box(43, yy, 47, 13.6, t, [d], CHK_F, CHK_E, tc=CHK_T, tsize=6.1, dsize=5.25)
    path([(66.5, 86), (66.5, 83.3)])
    for i in range(2):
        path([(66.5, 69.5 - i * 15.4), (66.5, 69.5 - i * 15.4 - 1.8)], color=CHK_E)
    # merge from the sources
    ax.plot([38, 40.6], [91, 91], color=INK2, lw=0.75); ax.plot([38, 40.6], [65, 65], color=INK2, lw=0.75)
    ax.plot([40.6, 40.6], [65, 94], color=INK2, lw=0.75)
    path([(40.6, 94), (43, 94)])

    # c harmonisation
    box(95, 80, 39, 22, "Corrections to the source", [f"copied years, a lost digit, totals printed as zero, shifted rows "
        f"and mislabelled units: {n_corr} values corrected or flagged, each logged with table and page"], COR_F, COR_E, tc=COR_T)
    box(95, 60, 39, 16.5, "Edition selection", ["latest edition covering at least 60 districts for each crop and year; "
        "values of every edition kept"], PRO_F, PRO_E)
    box(95, 39, 39, 17.5, "Units and harvest year", ["64 districts (boundaries of 1984) and 23 former districts; "
        "calendar year of harvest"], PRO_F, PRO_E)
    path([(114.5, 80), (114.5, 76.5)]); path([(114.5, 60), (114.5, 56.5)])
    path([(90, 61.5), (92.4, 61.5), (92.4, 91), (95, 91)])

    # d data records with coverage strips
    def panel(y0, h, title, sub, df, first=1983, last=2025):
        box(139, y0, 41, h, title, [sub], OUT_F, OUT_E, tc=OUT_T)
        x0, x1 = 149.5, 177.2
        cw = (x1 - x0) / (last - first + 1)
        sx = lambda yr: x0 + (yr - first) * cw
        for k, crop in enumerate(["Aus", "Aman", "Boro", "Jute", "Potato"]):
            yy = y0 + 15.6 - k * 2.4
            ax.add_patch(Rectangle((x0, yy - 0.6), x1 - x0, 1.2, fc="#ffffff", ec="none"))
            for yr in sorted(df[(df.crop == crop) & df.area_acres.notna()].year.unique()):
                ax.add_patch(Rectangle((sx(yr), yy - 0.6), cw * 1.02, 1.2, fc=CROP_COL[crop], ec="none"))
            ax.text(x0 - 0.8, yy, crop, fontsize=4.7, color=INK2, ha="right", va="center")
        for yr in (1985, 1995, 2005, 2015, 2025):
            xc = sx(yr) + cw / 2
            ax.plot([xc, xc], [y0 + 3.0, y0 + 3.7], color=MUTED, lw=0.5)
            ax.text(xc, y0 + 1.7, str(yr), fontsize=4.7, color=MUTED, ha="center", va="center")
        ax.plot([x0, x1], [y0 + 3.7, y0 + 3.7], color=MUTED, lw=0.5)

    panel(72.5, 29.5, "District panel", f"64 districts; {_fmt(len(cd))} records", cd)
    panel(39.5, 29.5, "Former-district panel", f"23 former districts; {_fmt(len(cr))} records", cr)
    box(139, 21, 41, 15, "Climate and vegetation", ["CRU TS, CHIRPS and ERA5-Land climate and MODIS NDVI and EVI for "
        "every record; monthly and 16-day values"], OUT_F, OUT_E, tc=OUT_T)
    box(139, 2.5, 41, 16, "Metadata and code", ["provenance, corrections log, Croissant metadata, validation, checksums; "
        "one command rebuilds all files"], OUT_F, OUT_E, tc=OUT_T)
    path([(134, 47.75), (136.5, 47.75), (136.5, 87), (139, 87)])
    path([(136.5, 54), (139, 54)])

    # external inputs lane
    ax.add_patch(FancyBboxPatch((3, 2.5), 131, 33, boxstyle="round,pad=0,rounding_size=1.3", fc=EXT_F, ec=RULE,
                                lw=0.6, ls=(0, (3, 2))))
    ax.text(5.3, 33.6, "External inputs", fontsize=6.2, weight="bold", color=INK2, va="top")
    box(6, 19.5, 125, 11.5, "Climate and vegetation layers", ["CRU TS 4.10 (0.5\u00b0), CHIRPS v3.0 (0.05\u00b0) and "
        "ERA5-Land (0.1\u00b0) grids; MODIS MOD13A1 (500 m) over Sentinel-1 rice masks; geoBoundaries polygons"],
        "#ffffff", RULE, tsize=6.0, dsize=5.3)
    box(6, 5.0, 125, 11.5, "Validation references", ["FAOSTAT and USDA national totals; Sentinel-1 rice maps; GDHY, "
        "AsiaRiceYield4km and SPAM 2010 grids; NOAA GSOD stations; four documented disasters"], "#ffffff", RULE,
        tsize=6.0, dsize=5.3)
    path([(131, 25.25), (139, 25.25)], color=MUTED)
    path([(131, 10.75), (139, 10.75)], color=MUTED)

    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig1_workflow.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    draw(sys.argv[1], Path(sys.argv[1]) / "validation/figures")
