"""Extract table rows (with PDF page numbers) from pdftotext -layout output of BBS publications.

A row is: optional serial number, a name, then numeric cells. '-' is read as 0. Names are mapped to the 64 districts,
the 23 former districts ("regions"), divisions or the national total.
"""
import re

DISTRICTS = ['Bagerhat', 'Bandarban', 'Barguna', 'Barisal', 'Bhola', 'Bogra', 'Brahmanbaria', 'Chandpur',
             'Chapai Nawabganj', 'Chittagong', 'Chuadanga', 'Comilla', "Cox's Bazar", 'Dhaka', 'Dinajpur', 'Faridpur',
             'Feni', 'Gaibandha', 'Gazipur', 'Gopalganj', 'Habiganj', 'Jamalpur', 'Jessore', 'Jhalokati', 'Jhenaidah',
             'Joypurhat', 'Khagrachhari', 'Khulna', 'Kishoreganj', 'Kurigram', 'Kushtia', 'Lakshmipur', 'Lalmonirhat',
             'Madaripur', 'Magura', 'Manikganj', 'Meherpur', 'Moulvibazar', 'Munshiganj', 'Mymensingh', 'Naogaon',
             'Narail', 'Narayanganj', 'Narsingdi', 'Natore', 'Netrokona', 'Nilphamari', 'Noakhali', 'Pabna',
             'Panchagarh', 'Patuakhali', 'Pirojpur', 'Rajbari', 'Rajshahi', 'Rangamati', 'Rangpur', 'Satkhira',
             'Shariatpur', 'Sherpur', 'Sirajganj', 'Sunamganj', 'Sylhet', 'Tangail', 'Thakurgaon']
# former districts (BBS "regions") and their present districts
REGIONS = {"Bandarban": ["Bandarban"], "Chittagong": ["Chittagong", "Cox's Bazar"],
           "Comilla": ["Comilla", "Chandpur", "Brahmanbaria"], "Khagrachhari": ["Khagrachhari"],
           "Noakhali": ["Noakhali", "Feni", "Lakshmipur"], "Rangamati": ["Rangamati"],
           "Sylhet": ["Sylhet", "Sunamganj", "Habiganj", "Moulvibazar"],
           "Dhaka": ["Dhaka", "Gazipur", "Narayanganj", "Narsingdi", "Manikganj", "Munshiganj"],
           "Faridpur": ["Faridpur", "Rajbari", "Gopalganj", "Madaripur", "Shariatpur"],
           "Jamalpur": ["Jamalpur", "Sherpur"], "Kishoreganj": ["Kishoreganj"], "Mymensingh": ["Mymensingh", "Netrokona"],
           "Tangail": ["Tangail"], "Barisal": ["Barisal", "Bhola", "Jhalokati", "Pirojpur"],
           "Jessore": ["Jessore", "Jhenaidah", "Magura", "Narail"], "Khulna": ["Khulna", "Bagerhat", "Satkhira"],
           "Kushtia": ["Kushtia", "Chuadanga", "Meherpur"], "Patuakhali": ["Patuakhali", "Barguna"],
           "Bogra": ["Bogra", "Joypurhat"], "Dinajpur": ["Dinajpur", "Thakurgaon", "Panchagarh"],
           "Pabna": ["Pabna", "Sirajganj"], "Rajshahi": ["Rajshahi", "Naogaon", "Natore", "Chapai Nawabganj"],
           "Rangpur": ["Rangpur", "Gaibandha", "Kurigram", "Lalmonirhat", "Nilphamari"]}
D2R = {d: r for r, ds in REGIONS.items() for d in ds}
DIVISIONS = ["Barisal", "Chittagong", "Dhaka", "Khulna", "Mymensingh", "Rajshahi", "Rangpur", "Sylhet"]


def norm(s):
    s = s.lower().replace("gonj", "ganj").replace("’", "'")
    return re.sub(r"[^a-z]", "", s)


ALIAS = {norm(d): d for d in DISTRICTS}
ALIAS.update({norm(k): v for k, v in {
    "nawabganj": "Chapai Nawabganj", "chapainawabganj": "Chapai Nawabganj", "cnawabganj": "Chapai Nawabganj",
    "coxsbazar": "Cox's Bazar", "coxbazar": "Cox's Bazar", "bbaria": "Brahmanbaria", "maulvibazar": "Moulvibazar",
    "maulavibazar": "Moulvibazar", "moulavibazar": "Moulvibazar", "netrakona": "Netrokona", "jhalakati": "Jhalokati",
    "jhalakathi": "Jhalokati", "jhalokathi": "Jhalokati", "jalakati": "Jhalokati", "jhallokati": "Jhalokati",
    "khagrachari": "Khagrachhari", "khagrachori": "Khagrachhari", "laxmipur": "Lakshmipur", "lakhsmipur": "Lakshmipur",
    "bogura": "Bogra", "barishal": "Barisal", "barissal": "Barisal", "chattogram": "Chittagong", "chittagonj": "Chittagong",
    "cumilla": "Comilla", "jashore": "Jessore", "narshingdi": "Narsingdi", "narsinghdi": "Narsingdi",
    "jaipurhat": "Joypurhat", "hobiganj": "Habiganj", "jhenaidaha": "Jhenaidah", "jhenidah": "Jhenaidah",
    "kustia": "Kushtia", "khustia": "Kushtia", "gaibanda": "Gaibandha", "noagaon": "Naogaon", "panchagar": "Panchagarh",
    "perojpur": "Pirojpur", "mymenshing": "Mymensingh", "munsiganj": "Munshiganj", "thakurgoan": "Thakurgaon",
    "kishorganj": "Kishoreganj", "netrokona": "Netrokona", "rangamati": "Rangamati", "bandarbon": "Bandarban",
    "sirajgonj": "Sirajganj", "potuakhali": "Patuakhali", "chapai": "Chapai Nawabganj",
    "chapinawabgonj": "Chapai Nawabganj", "laksmipur": "Lakshmipur", "chattagram": "Chittagong",
    "chittagang": "Chittagong", "maulovibazar": "Moulvibazar", "mymensing": "Mymensingh", "mymensinghh": "Mymensingh",
    "brahmanbari": "Brahmanbaria", "brahmanbara": "Brahmanbaria", "tahkurgaon": "Thakurgaon", "khushtia": "Kushtia",
    "patuakhalin": "Patuakhali", "jamapur": "Jamalpur", "khagrachri": "Khagrachhari", "khulnam": "Khulna"}.items()})

NUM = r"(?:\d[\d,]*(?:\.\d*)?|-)"
ROW = re.compile(r"^\s*(?P<sl>\d{1,2})?\s*\.?\s*(?P<name>[A-Za-z][A-Za-z'’.\-/ ]*?[A-Za-z.)])\s+(?P<cells>(?:" + NUM + r"\s+)*" + NUM + r")\s*$")


def classify(name):
    """Return (kind, canonical) where kind is district, region, division, national or None."""
    n = name.strip()
    low = n.lower()
    if re.search(r"bangladesh|bangladsh|total|^national$", low):
        return "national", "Bangladesh"
    m = re.match(r"(.*?)\s*(region|regin|reg\.?|division|divison|div\.?)\s*$", n, re.I)
    if m:
        base = ALIAS.get(norm(m.group(1)))
        kind = "region" if m.group(2).lower().startswith("reg") else "division"
        if kind == "region" and base in REGIONS:
            return "region", base
        if kind == "division" and base in DIVISIONS:
            return "division", base
        return None, n
    if re.search(r"h\.?\s*t\.?$|hill", low):
        return None, n
    d = ALIAS.get(norm(n))
    return ("district", d) if d else (None, n)


def read_pages(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    out = []
    for p, page in enumerate(text.split("\f"), start=1):
        for line in page.split("\n"):
            out.append((p, line))
    return out


def parse_cells(s):
    vals = []
    for tok in s.split():
        vals.append(0.0 if tok == "-" else float(tok.replace(",", "").rstrip(".")))
    return vals


NAME_ONLY = re.compile(r"^\s*(?P<sl>\d{1,2})?\s*\.?\s*(?P<name>[A-Za-z][A-Za-z'’.\- ]*[A-Za-z.])\s*$")
NUM_ONLY = re.compile(r"^\s*(?:" + NUM + r"\s+){4,}" + NUM + r"\s*$")
TOK = re.compile(NUM)


def tokens(line):
    return [(m.start(), m.group(0)) for m in re.finditer(r"(?<![\w.])(?:\d[\d,]*(?:\.\d*)?|-)(?![\w])", line)]


def rows_in(lines, start, end):
    """Yield dicts for table rows between line indices start and end.

    Handles rows broken by the PDF text layer:
    - a name broken over two lines ("Bandarban" / "Region  460 2114 ...");
    - a numbers-only line between name fragments ("Chapai" / numbers / "49 Nawabganj");
    - a name line with a few numbers followed by a numbers-only line (cells merged by column position)."""
    used = set()
    for i in range(start, end):
        if i in used:
            continue
        page, line = lines[i]
        m = ROW.match(line.rstrip())
        name = sl = None
        cell_line = line
        if m:
            name, sl = m.group("name"), m.group("sl")
            ntok = len(m.group("cells").split())
            if ntok < 5 and i + 1 < end and NUM_ONLY.match(lines[i + 1][1]):
                merged = sorted(tokens(line[m.start("cells"):].rjust(len(line))) + tokens(lines[i + 1][1]))
                cell_line = None
                cells_txt = " ".join(t for _, t in merged)
                used.add(i + 1)
            else:
                cells_txt = m.group("cells")
        elif NUM_ONLY.match(line):
            prev = NAME_ONLY.match(lines[i - 1][1].rstrip()) if i - 1 >= start else None
            nxt = NAME_ONLY.match(lines[i + 1][1].rstrip()) if i + 1 < end else None
            if not prev and not nxt:
                continue
            parts = [x for x in (prev, nxt) if x]
            name = " ".join(x.group("name") for x in parts)
            sl = next((x.group("sl") for x in parts if x.group("sl")), None)
            cells_txt = line.strip()
        else:
            continue
        if name.strip().lower() in ("region", "division", "reg.", "div."):
            for j in range(i - 1, max(start, i - 3) - 1, -1):
                pm = NAME_ONLY.match(lines[j][1].rstrip())
                if pm:
                    name, sl = pm.group("name") + " " + name.strip(), pm.group("sl") or sl
                    break
        kind, canon = classify(name)
        cells = parse_cells(cells_txt)
        yield dict(line=i + 1, page=page, sl=sl, raw_name=name.strip(), kind=kind, unit=canon, cells=cells)
