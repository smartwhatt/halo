"""Thai language material shared by question generation and answer normalization.

Canonical answers come first in each alias tuple; a template renders the canonical
form and the reward normalizer accepts every alias. Keeping one lexicon means a
question written by the generator and an answer parsed by the reward can never
disagree about what counts as "left" or "yes". The material here is data, not
logic: normalization rules live in `thai_spatial.rewards.normalization`.
"""

from __future__ import annotations

from .schemas import Direction, RelationType

#: Canonical Thai rendering of each direction answer.
DIRECTION_CANONICAL_TH: dict[Direction, str] = {
    Direction.LEFT: "ทางซ้าย",
    Direction.RIGHT: "ทางขวา",
    Direction.ABOVE: "ด้านบน",
    Direction.BELOW: "ด้านล่าง",
    Direction.FRONT: "ด้านหน้า",
    Direction.BEHIND: "ด้านหลัง",
    Direction.INSIDE: "ด้านใน",
    Direction.OUTSIDE: "ด้านนอก",
}

#: Accepted Thai surface forms per direction; the canonical form is first.
DIRECTION_ALIASES_TH: dict[Direction, tuple[str, ...]] = {
    Direction.LEFT: ("ทางซ้าย", "ด้านซ้าย", "ซ้าย", "ซ้ายมือ", "ข้างซ้าย", "ทางซ้ายมือ"),
    Direction.RIGHT: ("ทางขวา", "ด้านขวา", "ขวา", "ขวามือ", "ข้างขวา", "ทางขวามือ"),
    Direction.ABOVE: ("ด้านบน", "ข้างบน", "บน", "เบื้องบน", "ตอนบน"),
    Direction.BELOW: ("ด้านล่าง", "ข้างล่าง", "ล่าง", "เบื้องล่าง", "ตอนล่าง"),
    Direction.FRONT: ("ด้านหน้า", "ข้างหน้า", "หน้า", "เบื้องหน้า"),
    Direction.BEHIND: ("ด้านหลัง", "ข้างหลัง", "หลัง", "เบื้องหลัง"),
    Direction.INSIDE: ("ด้านใน", "ข้างใน", "ใน", "ภายใน"),
    Direction.OUTSIDE: ("ด้านนอก", "ข้างนอก", "นอก", "ภายนอก"),
}

#: Thai boolean answer forms, canonical first.
BOOLEAN_ALIASES_TH: dict[bool, tuple[str, ...]] = {
    True: ("ใช่", "ใช่ครับ", "ใช่ค่ะ", "จริง", "ถูก", "ถูกต้อง"),
    False: ("ไม่ใช่", "ไม่ใช่ครับ", "ไม่ใช่ค่ะ", "ไม่จริง", "ผิด", "ไม่ถูกต้อง"),
}

#: Relation phrase used inside a Thai question, e.g. "A อยู่ทางซ้ายของ B".
RELATION_QUESTION_TH: dict[RelationType, str] = {
    RelationType.LEFT_OF: "อยู่ทางซ้ายของ",
    RelationType.RIGHT_OF: "อยู่ทางขวาของ",
    RelationType.ABOVE: "อยู่ด้านบนของ",
    RelationType.BELOW: "อยู่ด้านล่างของ",
    RelationType.HORIZONTALLY_ALIGNED: "อยู่ในแนวระดับเดียวกับ",
    RelationType.VERTICALLY_ALIGNED: "อยู่ในแนวตั้งเดียวกับ",
    RelationType.IN_FRONT_OF: "อยู่ด้านหน้าของ",
    RelationType.BEHIND: "อยู่ด้านหลังของ",
    RelationType.SAME_DEPTH_LAYER: "อยู่ในระยะลึกเดียวกันกับ",
    RelationType.INSIDE: "อยู่ข้างใน",
    RelationType.CONTAINS: "มี",
    RelationType.NEAR: "อยู่ใกล้",
    RelationType.FAR_FROM: "อยู่ไกลจาก",
    RelationType.TOUCHING: "สัมผัสกับ",
    RelationType.OCCLUDES: "บัง",
    RelationType.OCCLUDED_BY: "ถูกบังโดย",
    RelationType.LARGER_THAN: "มีขนาดใหญ่กว่า",
    RelationType.SMALLER_THAN: "มีขนาดเล็กกว่า",
    RelationType.ON_PERSONS_LEFT: "อยู่ทางซ้ายมือของ",
    RelationType.ON_PERSONS_RIGHT: "อยู่ทางขวามือของ",
    RelationType.IN_FRONT_OF_PERSON: "อยู่ด้านหน้าของ",
    RelationType.BEHIND_PERSON: "อยู่ด้านหลังของ",
}

#: The direction answer a relative-position relation yields, when it has one.
RELATION_DIRECTION_ANSWER: dict[RelationType, Direction] = {
    RelationType.LEFT_OF: Direction.LEFT,
    RelationType.RIGHT_OF: Direction.RIGHT,
    RelationType.ABOVE: Direction.ABOVE,
    RelationType.BELOW: Direction.BELOW,
    RelationType.IN_FRONT_OF: Direction.FRONT,
    RelationType.BEHIND: Direction.BEHIND,
    RelationType.INSIDE: Direction.INSIDE,
}

#: Thai numeral glyphs, indexed by value 0-9.
THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"

#: Thai number words for counts a scene can plausibly hold.
THAI_NUMBER_WORDS: dict[int, str] = {
    0: "ศูนย์",
    1: "หนึ่ง",
    2: "สอง",
    3: "สาม",
    4: "สี่",
    5: "ห้า",
    6: "หก",
    7: "เจ็ด",
    8: "แปด",
    9: "เก้า",
    10: "สิบ",
    11: "สิบเอ็ด",
    12: "สิบสอง",
    13: "สิบสาม",
    14: "สิบสี่",
    15: "สิบห้า",
    16: "สิบหก",
    17: "สิบเจ็ด",
    18: "สิบแปด",
    19: "สิบเก้า",
    20: "ยี่สิบ",
}

#: Counters for labels that appear often in spatial scenes. Unknown labels fall
#: back to the generic "ชิ้น".
CLASSIFIER_TH: dict[str, str] = {
    "person": "คน",
    "man": "คน",
    "woman": "คน",
    "child": "คน",
    "car": "คัน",
    "truck": "คัน",
    "motorcycle": "คัน",
    "bicycle": "คัน",
    "bus": "คัน",
    "boat": "ลำ",
    "tree": "ต้น",
    "plant": "ต้น",
    "flower": "ดอก",
    "fruit": "ผล",
    "bottle": "ขวด",
    "cup": "ใบ",
    "bowl": "ใบ",
    "plate": "ใบ",
    "bag": "ใบ",
    "chair": "ตัว",
    "table": "ตัว",
    "bench": "ตัว",
    "book": "เล่ม",
    "sign": "ป้าย",
    "building": "หลัง",
    "house": "หลัง",
    "stall": "แผง",
}

#: Counter used for a label with no entry in `CLASSIFIER_TH`.
DEFAULT_CLASSIFIER_TH = "ชิ้น"


def direction_aliases() -> dict[str, Direction]:
    """Return a flat lookup from every accepted Thai direction surface form to its value."""
    return {alias: direction for direction, aliases in DIRECTION_ALIASES_TH.items() for alias in aliases}


def boolean_aliases() -> dict[str, bool]:
    """Return a flat lookup from every accepted Thai boolean surface form to its value."""
    return {alias: value for value, aliases in BOOLEAN_ALIASES_TH.items() for alias in aliases}


def classifier_for(label: str) -> str:
    """Return the Thai counter for `label`, falling back to the generic one."""
    return CLASSIFIER_TH.get(label, DEFAULT_CLASSIFIER_TH)


def render_count_th(count: int) -> str:
    """Render a count in Thai words for 0-20 and as Arabic digits beyond."""
    word = THAI_NUMBER_WORDS.get(count)
    return word if word is not None else str(count)
