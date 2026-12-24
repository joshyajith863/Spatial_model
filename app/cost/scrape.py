"""Read building rates for Kerala from the pages that publish them.

    python -m app.cost.scrape            write app/cost/rates.json (what the project ships)

The same code runs in the app for "update the rates"; then the result goes to
data/cost/rates.json. Two kinds of source:

* The Kerala Department of Economics and Statistics: market prices of building
  materials and labour wages in all 14 districts, a PDF every quarter.
* Builders' guides: cost per square foot, the share of labour, quantities per
  square foot. Several are read and averaged, because they disagree.

Only pages whose robots.txt allows it are listed here. Every number keeps its
source, so an estimate can say where it comes from. A number that can't be
found, or that jumped more than threefold, keeps its old value.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
from pathlib import Path

DISTRICTS = {
    "KSD": "Kasaragod", "KNR": "Kannur", "WYD": "Wayanad", "KZH": "Kozhikode", "MLP": "Malappuram",
    "PKD": "Palakkad", "TSR": "Thrissur", "EKM": "Ernakulam", "IDK": "Idukki", "KTM": "Kottayam",
    "ALP": "Alappuzha", "PTA": "Pathanamthitta", "KLM": "Kollam", "TVM": "Thiruvananthapuram",
}

# --- the government's quarterly report ------------------------------------------------

GOV = "https://ecostat.kerala.gov.in"
GOV_LIST = f"{GOV}/publication-list?scheme=4046&tab=publications&sort=newest"
# name: (the row's text, what one printed unit is in our unit)
GOV_ROWS = {
    "cement": (r"\(53 grade\)/50 Kg", 1),                     # bag
    "steel": (r"TMT|^2c\)12mm/Metric Ton", 0.001),            # kg; the TMT rows, see below
    "sand": (r"M sand/Cubic Metre", 1),                       # m3
    "aggregate": (r"20mm Gauge\(3/4\).*/Cubic Metre", 1),     # m3
    "block": (r"solid blocks\(12.8.6.\)/1000", 0.001),        # each
    "laterite": (r"Laterite Stone \(16.8.8.\)/1000", 0.001),
    "brick": (r"\(9'*4'*3'*\)/1000", 0.001),                  # wire cut
    "aac": (r"^6c\) 8'*8'*24'*/1000", 0.001),
    "vitrified": (r"Vitrified Tiles", 0.01),                  # m2
    "ceramic": (r"Ceramic Floor Tiles", 0.01),
    "granite": (r"Granite Tiles 18 mm", 0.01),
    "wall_tile": (r"Wall Tiles\(medium\)", 0.01),
    "paint": (r"Plastic emulsion Paint", 1),                  # litre
    "mason": (r"^Mason I Class", 1),                          # a day
    "carpenter": (r"^Carpenter I Class", 1),
    "plumber": (r"^Plumber I Class", 1),
    "electrician": (r"^Wire Man$", 1),
    "helper": (r"^Unskilled Workers - Men", 1),
}


def read_gov_pdf(data: bytes) -> dict[str, dict[str, float]]:
    """{item: {district: price, "avg": state average}} from the report's tables."""
    import pymupdf

    rows = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            for table in page.find_tables().tables:
                for cells in table.extract():
                    if len(cells) == 17:
                        label = re.sub(r"\s+", " ", cells[1] or "").strip()
                        rows.append((label, cells[2:]))
    out = {}
    for item, (pattern, times) in GOV_ROWS.items():
        found = [r for r in rows if re.search(pattern, r[0])]
        if item == "steel":     # "2c)12mm" follows the first TMT row; "1c)" and the angles don't count
            start = next((i for i, r in enumerate(rows) if "TMT" in r[0]), None)
            found = [r for r in rows[start:start + 5] if "12mm" in r[0]] if start is not None else []
        if not found:
            continue
        prices = {}
        for key, cell in zip([*DISTRICTS, "avg"], found[0][1]):
            try:
                prices[key] = round(float((cell or "").replace(",", "")) * times, 3)
            except ValueError:
                pass    # NA in that district
        if "avg" in prices:
            out[item] = prices
    return out


def latest_gov_report(get) -> dict:
    """The newest quarterly report: its title, date, page and PDF."""
    page = html.unescape(get(GOV_LIST).decode("utf-8", "replace"))
    found = re.search(r'\{"id":(\d+),"name":"(Market Price of Building Materials and Labour Wage Rates for the [^"]+)",'
                      r'"url":"([^"]+)".{0,200}?"published_date":"([\d-]+)"', page)
    if not found:
        raise ValueError("the list of reports has changed")
    return {"name": f"Government of Kerala, Economics and Statistics: {found[2]}", "date": found[4],
            "url": f"{GOV}/publication-detail/{found[3]}", "pdf": f"{GOV}/storage/publications/{int(found[1])}.pdf"}


# --- builders' guides ------------------------------------------------------------------

GUIDES = {
    "areena": ("Areena Constructions: House construction cost in Kerala (2026)", "2026-12-22",
               "https://areenaliving.com/house-construction-cost-kerala/"),
    "valluvassery": ("Valluvassery Builders: House construction cost in Kerala (2026)", "2026-11-03",
                     "https://valluvasserybuilders.com/insights/house-construction-cost-kerala-2026"),
    "rzianz": ("Rzian Homez: House construction cost in Kerala 2026", "2026-06",
               "https://rzianz.com/house-construction-cost-in-kerala/"),
    "rplusa": ("R+A Architects: Cost of building a house in Kerala (2026)", "2026-03-19",
               "https://www.rplusaarchitects.com/blog/architecture-4/cost-of-building-a-house-in-kerala-2026-updated-91"),
    "nobroker": ("NoBroker: Low-cost house construction in Kerala (2026)", "2026-01-12",
                 "https://www.nobroker.in/blog/low-cost-house-construction-in-kerala"),
    "estimator": ("Construction Estimator India: Material for a 1000 sq ft house (2026)", "2026-03-27",
                  "https://constructionestimatorindia.com/how-much-material-is-required-for-a-1000-sq-ft-house/"),
    "estimator_labour": ("Construction Estimator India: Labour cost (2026)", "2026-03-27",
                         "https://constructionestimatorindia.com/labor-cost-for-house-construction-in-india/"),
    "houseyog": ("Houseyog: Building material cost list (2026)", "2026",
                 "https://www.houseyog.com/blog/building-material-cost-list/"),
    "houseyog_labour": ("Houseyog: Labour rate per sq ft", "2026-02-26",
                        "https://www.houseyog.com/blog/house-construction-labour-rate-per-sq-ft/"),
}
CFT = 0.0283168   # m3
TRADES = {"foundation": "Excavation & Foundation Work", "concrete": "RCC Structure (Columns, Beams, Slabs)",
          "masonry": "Brickwork / Block Masonry", "plaster": "Plastering Work",
          "flooring": "Flooring Laying (Labour Only)", "painting": "Painting & Finishing Labour"}
# what: [(guide, the words just before the range, factor to our unit)]
FIGURES: dict[str, list[tuple[str, str, float]]] = {
    # rupees per sq ft of built-up area, all in
    "rate.basic": [("areena", "Basic |", 1), ("valluvassery", "Basic |", 1), ("rzianz", "Economy |", 1), ("nobroker", "Basic / Economy |", 1)],
    "rate.standard": [("areena", "Standard (most common) |", 1), ("valluvassery", "Standard |", 1), ("rzianz", "Standard |", 1),
                      ("rplusa", "a budget-friendly home, range between", 1), ("nobroker", "Standard / Mid-Range |", 1)],
    "rate.premium": [("areena", "Premium |", 1), ("valluvassery", "Premium |", 1), ("rzianz", "Premium |", 1)],
    # labour only: a share of that, or rupees per sq ft
    "labour.share": [("areena", "Labour: around", .01), ("valluvassery", "Labour: roughly", .01), ("rzianz", "Labour (all trades)", .01)],
    "labour.rate": [("nobroker", "Labour costs in Kerala generally range from", 1)],
    "share.services": [("areena", "Electrical and plumbing: around", .01), ("valluvassery", "Electrical and plumbing: roughly", .01),
                       ("rzianz", "Electrical + plumbing", .01)],
    "share.doors": [("rzianz", "Doors + windows", .01)],
    "contractor": [("rzianz", "Contractor overhead & supervision | |", 1)],
    "walls": [("rzianz", "Red clay bricks (standard Kerala) | ₹11-13/piece |", 1)],
    # quantities per sq ft of built-up area
    "use.cement": [("estimator", "Cement | 0.4 - 0.48 Bags |", .001), ("rzianz", "Cement (OPC 53),", 1), ("houseyog", "Approx Cost | Cement |", .001)],
    "use.steel": [("estimator", "Steel (TMT) |", 1), ("rzianz", "Steel (Fe500D TMT),", 1), ("houseyog", "bags | ₹1.5 – ₹1.8 lakh | Steel |", 1)],
    "use.sand": [("estimator", "Sand (M-Sand) |", CFT), ("houseyog", "₹50k – ₹90k | Sand |", .001 / 1.6)],           # 1.6 t/m3
    "use.aggregate": [("estimator", "Aggregate |", CFT), ("houseyog", "₹50k – ₹80k | Aggregate |", .001 / 1.5)],    # 1.5 t/m3
    "use.paint": [("estimator", "Paint |", 1)],
    "use.floor": [("estimator", "typically yields a carpet area of", .001)],
    # labour by trade, rupees per sq ft: only the split between trades is used
    **{f"trade.{k}": [("houseyog_labour", v, 1)] for k, v in TRADES.items()},
    "trade.services": [("estimator_labour", "Electrical / Plumbing | Per Sq. Ft. |", 1)],
}
_NUMBER = r"(?:₹|Rs\.?)?\s*(\d[\d,]*(?:\.\d+)?)\s*%?"
RANGE = re.compile(rf"{_NUMBER}\s*(?:-|–|—|to|and)\s*{_NUMBER}")


def plain(page: str) -> str:
    """A page as one line of text, with | between table cells."""
    page = re.sub(r"(?is)<(script|style|svg|noscript|head)\b.*?</\1>", " ", page)
    page = re.sub(r"(?i)</t[dh]>", " | ", page)
    page = html.unescape(re.sub(r"<[^>]+>", " ", page))
    return re.sub(r" (?=[:;,.])", "", re.sub(r"\s+", " ", page))


def find_range(text: str, before: str, reach: int = 60) -> tuple[float, float] | None:
    """The first "low - high" that follows the words closely."""
    for start in re.finditer(re.escape(before), text, re.IGNORECASE):
        m = RANGE.search(text[start.end():start.end() + reach])
        if m:
            low, high = (float(g.replace(",", "")) for g in m.groups())
            if low <= high:
                return low, high
    return None


# --- together ----------------------------------------------------------------------------

def _get(url: str) -> bytes:
    import httpx

    reply = httpx.get(url, timeout=60, follow_redirects=True, headers={"User-Agent": "SpatialCopilot/1.0 (cost estimate)"})
    reply.raise_for_status()
    return reply.content


def _near(new: float, old: float | None) -> bool:
    return new > 0 and (not old or old / 3 <= new <= old * 3)


def scrape(old: dict | None = None, get=_get) -> tuple[dict, list[str]]:
    """New rates, and what could not be read (the old value is kept there)."""
    old = old or {}
    missed: list[str] = []
    sources = dict(old.get("sources") or {})
    prices = {k: dict(v) for k, v in (old.get("prices") or {}).items()}
    try:
        report = latest_gov_report(get)
        fresh = read_gov_pdf(get(report["pdf"]))
        for item in GOV_ROWS:
            if item in fresh and _near(fresh[item]["avg"], (prices.get(item) or {}).get("avg")):
                prices[item] = fresh[item]
            else:
                missed.append(f"{item} price")
        sources["gov"] = {k: report[k] for k in ("name", "date", "url")}
    except Exception as exc:  # noqa: BLE001 - offline, moved or changed: the old prices stay
        missed.append(f"government prices ({type(exc).__name__})")

    texts: dict[str, str] = {}
    for key, (name, date, url) in GUIDES.items():
        try:
            texts[key] = plain(get(url).decode("utf-8", "replace"))
            sources.setdefault(key, {"name": name, "date": date, "url": url})
        except Exception as exc:  # noqa: BLE001
            missed.append(f"{url.split('/')[2]} ({type(exc).__name__})")
    figures = {}
    for what, places in FIGURES.items():
        kept = {f["source"]: f for f in (old.get("figures") or {}).get(what, [])}
        for guide, before, times in places:
            got = find_range(texts[guide], before) if guide in texts else None
            before_mid = sum((kept[guide]["low"], kept[guide]["high"])) / 2 if guide in kept else None
            if got and _near(sum(got) / 2 * times, before_mid):
                kept[guide] = {"source": guide, "low": round(got[0] * times, 5), "high": round(got[1] * times, 5)}
            elif guide in texts:
                missed.append(f"{what} at {GUIDES[guide][2].split('/')[2]}")
        figures[what] = list(kept.values())
    return {"read_on": dt.date.today().isoformat(), "sources": sources, "prices": prices, "figures": figures}, missed


if __name__ == "__main__":
    target = Path(__file__).with_name("rates.json")
    rates, missed = scrape(json.loads(target.read_text("utf-8")) if target.exists() else None)
    if not rates["prices"] or not all(rates["figures"].values()):
        raise SystemExit(f"Not written, too much is missing: {missed}")
    target.write_text(json.dumps(rates, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(f"{target}: {len(rates['prices'])} prices, {sum(map(len, rates['figures'].values()))} figures. Missed: {missed or 'nothing'}")
