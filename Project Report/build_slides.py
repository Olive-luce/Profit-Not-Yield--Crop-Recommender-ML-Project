# -*- coding: utf-8 -*-
"""Build the 10-slide v2 deck: Profit, Not Yield (Group 3)."""
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "profit_not_yield.pptx")

PAPER = RGBColor(0xF7, 0xF4, 0xEC)
FOREST = RGBColor(0x1E, 0x4B, 0x38)
TEAL = RGBColor(0x2F, 0x6F, 0x7C)
GOLD = RGBColor(0xB5, 0x85, 0x2F)
INK = RGBColor(0x33, 0x35, 0x2E)
MUTED = RGBColor(0x6E, 0x6A, 0x5E)
RULE = RGBColor(0xE1, 0xD9, 0xC6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Segoe UI"

W, H = 13.333, 7.5
prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
BLANK = prs.slide_layouts[6]


def slide():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = PAPER
    return s


def box(s, x, y, w, h, text="", size=15, color=INK, bold=False,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0,
        space_after=0):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    p.space_after = Pt(space_after)
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def rect(s, x, y, w, h, color, line=None, shape=MSO_SHAPE.RECTANGLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    if line:
        sh.line.color.rgb = line
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def eyebrow(s, text, y=0.5):
    box(s, 0.75, y, 10.0, 0.3, text, 11, TEAL, bold=True)


def head(s, text, y=0.85, size=30):
    box(s, 0.75, y, 11.9, 0.9, text, size, FOREST, bold=True)
    rect(s, 0.75, y + 0.78, 1.15, 0.045, GOLD)


def footer(s, n):
    box(s, 0.75, 6.95, 7.0, 0.3, "Group 3  ·  Profit, Not Yield", 9, MUTED)
    box(s, 11.6, 6.95, 0.95, 0.3, f"{n} / 10", 9, MUTED, align=PP_ALIGN.RIGHT)


def picture(s, path, x, y, w, h, card=True):
    """Fit image inside the box, preserving aspect ratio, centred."""
    iw, ih = Image.open(path).size
    ar = iw / ih
    if w / h > ar:
        ph, pw = h, h * ar
    else:
        pw, ph = w, w / ar
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    if card:
        rect(s, px, py, pw, ph, WHITE, line=RULE)
    s.shapes.add_picture(path, Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


def tile(s, x, y, w, value, label, accent=FOREST):
    rect(s, x, y, w, 1.12, WHITE, line=RULE)
    box(s, x + 0.25, y + 0.16, w - 0.4, 0.55, value, 26, accent, bold=True)
    box(s, x + 0.25, y + 0.72, w - 0.4, 0.3, label, 10.5, MUTED)


def bullets(s, x, y, w, items, size=19, gap=0.72, color=INK):
    for i, (lead, rest) in enumerate(items):
        yy = y + i * gap
        rect(s, x, yy + 0.11, 0.11, 0.11, GOLD, shape=MSO_SHAPE.OVAL)
        box(s, x + 0.32, yy, w - 0.32, 0.4, lead, size, color, bold=True)
        if rest:
            box(s, x + 0.32, yy + 0.36, w - 0.32, 0.35, rest, 13.5, MUTED)


def fig(name):
    p = os.path.join(HERE, name)
    assert os.path.exists(p), p
    return p


# ---------------------------------------------------------------- 1 title
s = slide()
rect(s, 0, 0, 0.22, H, FOREST)
box(s, 1.15, 1.15, 11.0, 0.35, "CSE 3202  ·  GROUP 3", 12, TEAL, bold=True)
box(s, 1.15, 2.0, 11.2, 1.5, "Profit, Not Yield", 60, FOREST, bold=True)
rect(s, 1.15, 3.55, 2.4, 0.06, GOLD)
box(s, 1.15, 3.95, 10.8, 1.0,
    "A crop recommender for Bangladesh\n64 districts  ·  3 seasons  ·  13 crops  ·  2026 season",
    21, INK, spacing=1.3)
box(s, 1.15, 5.75, 11.2, 0.4,
    "Kazi Sadat Hossain   ·   Urnisha Ashrafe Lia   ·   Most. Masuma Mobasherin",
    15, FOREST, bold=True)
box(s, 1.15, 6.2, 11.2, 0.35, "December 2026", 12, MUTED)

# ---------------------------------------------------------------- 2 question
s = slide()
eyebrow(s, "01  ·  THE QUESTION")
head(s, "Yield is not profit")
box(s, 0.75, 1.85, 11.9, 0.9,
    "Which crop earns the most per hectare — in this district, this season?",
    22, INK, spacing=1.15)
picture(s, fig("fig_economics.png"), 0.75, 2.75, 11.85, 3.55)
box(s, 0.75, 6.42, 11.85, 0.35,
    "Same yield, different price and cost → very different profit per hectare.",
    12, MUTED)
footer(s, 2)

# ---------------------------------------------------------------- 3 data
s = slide()
eyebrow(s, "02  ·  DATA & SCOPE")
head(s, "64 districts, 3 seasons, 11,547 crop-years")
box(s, 0.75, 1.85, 11.9, 0.5,
    "13 Tier-1 crops. 10,750 rows in the 2018–2025 walk-forward test.",
    16, INK)
picture(s, fig("fig_data_overview.png"), 0.75, 2.45, 11.85, 4.35)
footer(s, 3)

# ---------------------------------------------------------------- 4 method
s = slide()
eyebrow(s, "03  ·  METHOD")
head(s, "From panel to profit rank")
box(s, 0.75, 1.85, 11.9, 0.5,
    "Detrended LightGBM, blended 50/50 with the district–crop mean, ranked by profit per hectare.",
    16, INK)
picture(s, fig("fig_pipeline.png"), 1.4, 2.5, 10.5, 4.3)
footer(s, 4)

# ---------------------------------------------------------------- 5 choices
s = slide()
eyebrow(s, "04  ·  MODEL CHOICES")
head(s, "Four choices that mattered")
items = [
    ("01   Detrend log yield", "Remove each district–crop trend before learning, so features explain deviations."),
    ("02   Prior-year mean", "Last year's district–crop yield carries the local signal."),
    ("03   Price-weighted loss", "Errors are weighted by 2019–21 real prices, not by tonnes."),
    ("04   No year feature", "Forces weather and cost signal; blocks a trend shortcut."),
]
for i, (h_txt, sub) in enumerate(items):
    yy = 1.95 + i * 1.12
    box(s, 0.8, yy, 11.8, 0.4, h_txt, 21, FOREST, bold=True)
    box(s, 0.8, yy + 0.42, 11.8, 0.35, sub, 14, MUTED)
    if i < 3:
        rect(s, 0.8, yy + 0.98, 11.7, 0.012, RULE)
box(s, 0.8, 6.45, 11.8, 0.35,
    "Deployment = 50/50 blend with the naive mean: it wins on regret and top-1, not on RMSE.",
    12.5, TEAL, bold=True)
footer(s, 5)

# ---------------------------------------------------------------- 6 accuracy
s = slide()
eyebrow(s, "05  ·  ACCURACY")
head(s, "Yield error, 2018–2025 walk-forward")
tw, gap = 2.86, 0.24
for i, (v, l) in enumerate([
    ("2.437", "RMSE (t/ha)"),
    ("1.210", "MAE (t/ha)"),
    ("13.2%", "MAPE"),
    ("58.3%", "Within 10%"),
]):
    tile(s, 0.75 + i * (tw + gap), 1.85, tw, v, l)
picture(s, fig("fig_v2_model.png"), 0.75, 3.25, 11.85, 2.75)
box(s, 0.75, 6.25, 11.85, 0.5,
    "Rabi is the hardest season (RMSE 2.742); Kharif 1 is 0.295 and Kharif 2 is 0.256.",
    12, MUTED)
footer(s, 6)

# ---------------------------------------------------------------- 7 regret
s = slide()
eyebrow(s, "06  ·  WHAT ERROR COSTS")
head(s, "What prediction error costs")
tw, gap = 3.78, 0.25
for i, (v, l, c) in enumerate([
    ("38,307", "Blend regret (Tk/ha)", GOLD),
    ("40,849", "Naive mean", FOREST),
    ("42,679", "Pure v2 model", FOREST),
]):
    tile(s, 0.75 + i * (tw + gap), 1.8, tw, v, l, c)
box(s, 0.75, 3.05, 11.85, 0.55,
    "Blend beats the pure model by 4,372 Tk/ha (95% CI −8,350 to −1,121); the edge over naive is not significant.",
    12.5, INK)
picture(s, fig("fig_v2_walkforward.png"), 0.75, 3.6, 11.85, 2.5)
box(s, 0.75, 6.2, 11.85, 0.4,
    "Regret = profit lost against the best crop in hindsight. Top-1 accuracy: 0.726.",
    12, MUTED)
footer(s, 7)

# ---------------------------------------------------------------- 8 picks
s = slide()
eyebrow(s, "07  ·  2026 PICKS")
head(s, "What it recommends for 2026")
box(s, 0.75, 1.85, 4.4, 0.35, "KHARIF 1", 11, TEAL, bold=True)
box(s, 0.75, 2.18, 4.4, 0.4, "Jute 52  ·  Aus 12", 19, FOREST, bold=True)
box(s, 0.75, 2.95, 4.4, 0.35, "KHARIF 2", 11, TEAL, bold=True)
box(s, 0.75, 3.28, 4.4, 0.4, "Aman in all 64", 19, FOREST, bold=True)
box(s, 0.75, 4.05, 4.4, 0.35, "RABI", 11, TEAL, bold=True)
box(s, 0.75, 4.38, 4.6, 1.4,
    "Tomato 19  ·  Cabbage 11\nOnion 10  ·  Potato 10  ·  Garlic 6\nRadish 4  ·  Cauliflower 3  ·  Beans 1",
    15, INK, spacing=1.35)
box(s, 0.75, 6.35, 4.4, 0.5, "84% agreement with the v1 model.", 12, MUTED)
picture(s, fig("best_crop_map_v2.png"), 5.35, 1.9, 7.25, 4.6)
footer(s, 8)

# ---------------------------------------------------------------- 9 stability
s = slide()
eyebrow(s, "08  ·  STABILITY")
head(s, "The ranking barely moves")
tw, gap = 3.78, 0.25
for i, (v, l, c) in enumerate([
    ("90%", "Rabi win rate, by year", GOLD),
    ("91%", "Rabi matches robust pick", FOREST),
    ("95.3%", "Overall agreement", FOREST),
]):
    tile(s, 0.75 + i * (tw + gap), 1.8, tw, v, l, c)
picture(s, fig("robustness_summary_v2.png"), 0.75, 3.15, 11.85, 2.95)
box(s, 0.75, 6.3, 11.85, 0.4,
    "Win rate = share of walk-forward years the pick is top-1 per season.",
    12, MUTED)
footer(s, 9)

# ---------------------------------------------------------------- 10 close
s = slide()
eyebrow(s, "09  ·  CONTRIBUTION")
head(s, "A decision tool, not another yield model")
box(s, 0.8, 1.9, 7.0, 0.35, "WHAT IS NEW", 11, TEAL, bold=True)
for i, t in enumerate([
    "Ranked by profit per hectare, not yield.",
    "Evaluated by regret and rank robustness, per season.",
    "Shows where the pick is weak, not just what to plant.",
]):
    yy = 2.3 + i * 0.62
    rect(s, 0.8, yy + 0.1, 0.1, 0.1, GOLD, shape=MSO_SHAPE.OVAL)
    box(s, 1.02, yy, 6.8, 0.5, t, 15, INK)
box(s, 0.8, 4.45, 7.0, 0.35, "WHAT IS LIMITED", 11, TEAL, bold=True)
for i, t in enumerate([
    "National prices and cost shares, not local ones.",
    "Static weather snapshot; Rabi is hardest (RMSE 2.74).",
    "Nine Kharif 2 districts sit at break-even for aman.",
]):
    yy = 4.85 + i * 0.62
    rect(s, 0.8, yy + 0.1, 0.1, 0.1, RULE, shape=MSO_SHAPE.OVAL)
    box(s, 1.02, yy, 6.8, 0.5, t, 15, INK)
picture(s, fig("dashboard_shot.png"), 8.15, 1.95, 4.45, 3.0)
box(s, 8.15, 5.05, 4.45, 0.3, "Live dashboard, v2 outputs", 10.5, MUTED,
    align=PP_ALIGN.CENTER)
box(s, 0.8, 6.55, 11.8, 0.35,
    "Kazi Sadat Hossain  ·  Urnisha Ashrafe Lia  ·  Most. Masuma Mobasherin",
    11, FOREST, bold=True)
footer(s, 10)

prs.save(OUT)
assert len(prs.slides) == 10, len(prs.slides)
print("slides:", len(prs.slides))
print("saved:", OUT, round(os.path.getsize(OUT) / 1024), "KB")
