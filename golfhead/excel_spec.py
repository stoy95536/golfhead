"""Parse the customer requirement Excel (客戶需求表).

Reads the *actual* column headers (分類 / 客戶需求 / 英文簡稱 / 目標值 / 範例 / 公差/備註)
instead of assuming fixed positions.  The 目標值 column is the customer target; the
範例 column is a reference range and is NEVER used as a target.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Optional

import openpyxl

# Canonical keys for every Excel row we understand.  Matching is done on the
# 英文簡稱 column (abbreviation after ':' when present, else whole text).
ABBR_TO_KEY = {
    "volume": "volume",
    "loft": "loft",
    "lie": "lie",
    "fa": "face_angle",
    "fp": "face_progression",
    "face area": "face_area",
    "fb": "fb",
    "het": "het",
    "hot": "hot",
    "sc": "sc",
    "she": "she",
    "head weight": "head_weight",
    "cg-d(a)": "cg_d_a",
    "cg-d(b)": "cg_d_b",
    "cg-d(c)": "cg_d_c",
    "cg-h(a)": "cg_h_a",
    "cg-h(b)": "cg_h_b",
    "cg-h(c)": "cg_h_c",
    "cg-h(d)": "cg_h_d",
    "cg-l(a)": "cg_l_a",
    "cg-l(b)": "cg_l_b",
    "cd-angle": "cg_angle",   # Excel typo "CD-Angle" == CG-Angle
    "cg-angle": "cg_angle",
    "moi (izz / heel-toe)": "moi_izz",
    "moi (ixx / high-low)": "moi_ixx",
}

UNIT_PATTERNS = [
    (r"g\s*[·\.\-]?\s*cm\s*²|g\s*[·\.\-]?\s*cm2", "g·cm²"),
    (r"mm\s*²|mm2", "mm²"),
    (r"cc", "cc"),
    (r"mm", "mm"),
    (r"°|deg", "deg"),
    (r"\bg\b", "g"),
]

NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def parse_quantity(text) -> tuple[Optional[float], Optional[str]]:
    if text is None:
        return None, None
    if isinstance(text, (int, float)):
        return float(text), None
    s = str(text)
    m = NUM_RE.search(s)
    if not m:
        return None, None
    val = float(m.group(0).replace(",", ""))
    unit = None
    rest = s[m.end():]
    for pat, u in UNIT_PATTERNS:
        if re.search(pat, rest, flags=re.I):
            unit = u
            break
    return val, unit


def parse_range(text):
    """'35.0 mm - 42.0 mm' -> (35, 42); '> 4,000 mm²' -> (4000, None); '< 127 mm' -> (None,127)."""
    if text is None:
        return None
    s = str(text)
    nums = [float(n.replace(",", "")) for n in NUM_RE.findall(s)]
    if re.match(r"^\s*>", s) and nums:
        return (nums[0], None)
    if re.match(r"^\s*<", s) and nums:
        return (None, nums[0])
    if len(nums) >= 2 and ("-" in s[1:] or "至" in s or "~" in s):
        return (min(nums[0], nums[1]), max(nums[0], nums[1]))
    return None


def parse_tolerance(text):
    """'± 0.5°' -> (0.5, 0.5); '± 0.5° - 1.0°' -> (0.5, 1.0) (min/max tolerance band)."""
    if text is None:
        return None
    s = str(text)
    if "±" not in s:
        return None
    nums = [float(n.replace(",", "")) for n in NUM_RE.findall(s.split("±", 1)[1])]
    if not nums:
        return None
    return (nums[0], nums[-1])


@dataclass
class SpecItem:
    key: str
    category: str
    name_zh: str
    abbr: str
    target_raw: Optional[str]
    target: Optional[float]
    unit: Optional[str]
    example_raw: Optional[str]
    example_range: Optional[tuple]
    note: Optional[str]
    tolerance: Optional[tuple]
    row: int


@dataclass
class CustomerSpec:
    source: str
    items: dict = field(default_factory=dict)          # key -> SpecItem
    performance_claims: list = field(default_factory=list)
    unparsed_rows: list = field(default_factory=list)

    def value(self, key, default=None):
        it = self.items.get(key)
        return it.target if it and it.target is not None else default

    def to_dict(self):
        return {
            "source": self.source,
            "items": {k: asdict(v) for k, v in self.items.items()},
            "performance_claims": self.performance_claims,
            "unparsed_rows": self.unparsed_rows,
        }


HEADER_ALIASES = {
    "category": ["分類"],
    "name": ["客戶需求"],
    "abbr": ["英文簡稱"],
    "target": ["目標值"],
    "example": ["範例"],
    "note": ["公差 / 備註", "公差/備註", "公差", "備註"],
}


def _find_header(ws):
    for r in ws.iter_rows(min_row=1, max_row=10):
        texts = {str(c.value).strip(): c.column for c in r if c.value is not None}
        cols = {}
        for k, aliases in HEADER_ALIASES.items():
            for a in aliases:
                if a in texts:
                    cols[k] = texts[a]
                    break
        if {"name", "abbr", "target"} <= cols.keys():
            return r[0].row, cols
    raise ValueError("找不到表頭列（需含 客戶需求 / 英文簡稱 / 目標值）")


def read_customer_excel(path) -> CustomerSpec:
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.worksheets[0]
    hdr_row, cols = _find_header(ws)
    spec = CustomerSpec(source=str(path))
    category = None
    for r in range(hdr_row + 1, ws.max_row + 1):
        get = lambda k: ws.cell(r, cols[k]).value if k in cols else None
        if get("category"):
            category = str(get("category")).strip()
        name, abbr, tgt = get("name"), get("abbr"), get("target")
        if not name and not abbr:
            continue
        abbr_s = str(abbr or "").strip()
        short = abbr_s.split(":", 1)[1] if ":" in abbr_s else abbr_s
        key = ABBR_TO_KEY.get(short.strip().lower())
        val, unit = parse_quantity(tgt)
        if key is None or val is None:
            # qualitative performance claim rows (高MOI, 低重心 ...)
            if category and "性能" in category:
                spec.performance_claims.append({"name_zh": str(name), "abbr": abbr_s,
                                                "target": str(tgt) if tgt else None})
            else:
                spec.unparsed_rows.append({"row": r, "name": str(name), "abbr": abbr_s, "target": tgt})
            continue
        spec.items[key] = SpecItem(
            key=key, category=category or "", name_zh=str(name), abbr=abbr_s,
            target_raw=None if tgt is None else str(tgt), target=val, unit=unit,
            example_raw=None if get("example") is None else str(get("example")),
            example_range=parse_range(get("example")),
            note=None if get("note") is None else str(get("note")),
            tolerance=parse_tolerance(get("note")), row=r)
    return spec
