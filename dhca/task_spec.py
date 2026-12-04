"""Layer 0 -> Layer 1 contract: the TaskSpec.

The top layer (VLM) never commands motion. It only produces a TaskSpec, which is
validated and clamped here before it can influence anything below:

    priority        colour -> value (1..3) used as the RL state's part value
    exclude         stations the robot must not use (e.g. under maintenance)
    max_parts       stop after this many deliveries (None = no limit)
    time_budget_s   shift length override (clamped)
    rationale       free text, logged only

Effects on Stage 1 are purely through the state and the action mask, so the
learned policy and every safety layer stay in charge of execution.
"""
import json
import re
from dataclasses import asdict, dataclass, field

from . import mobile_config as M

COLOURS = {3: "red", 2: "yellow", 1: "blue"}          # scene colour of each default value
STATIONS = ("A", "B")
DEFAULT_PRIORITY = {"red": 3, "yellow": 2, "blue": 1}


@dataclass
class TaskSpec:
    priority: dict = field(default_factory=lambda: dict(DEFAULT_PRIORITY))
    exclude: list = field(default_factory=list)
    max_parts: int | None = None
    time_budget_s: float = M.TIME_BUDGET
    rationale: str = ""
    source: str = "default"          # vlm / rules / default
    valid: bool = True
    issues: list = field(default_factory=list)

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False)


def validate(raw: dict, source: str) -> TaskSpec:
    """Clamp an untrusted planner output into a safe TaskSpec."""
    spec = TaskSpec(source=source)
    issues = []
    pr = raw.get("priority", {})
    if isinstance(pr, dict):
        for c in DEFAULT_PRIORITY:
            v = pr.get(c)
            if v is None:
                continue
            try:
                spec.priority[c] = int(min(3, max(1, round(float(v)))))
            except (TypeError, ValueError):
                issues.append(f"bad priority for {c}: {v!r}")
    ex = raw.get("exclude", [])
    if isinstance(ex, str):
        ex = [ex]
    for s in ex if isinstance(ex, list) else []:
        s = str(s).strip().upper()[-1:]
        if s in STATIONS and s not in spec.exclude:
            spec.exclude.append(s)
        elif s:
            issues.append(f"unknown station {s!r} ignored")
    if len(spec.exclude) == len(STATIONS):
        issues.append("all infeed stations excluded -> nothing to do")
    mp = raw.get("max_parts")
    if mp not in (None, "", "null"):
        try:
            spec.max_parts = int(min(4, max(1, int(mp))))
        except (TypeError, ValueError):
            issues.append(f"bad max_parts {mp!r}")
    tb = raw.get("time_budget_s")
    if tb not in (None, "", "null"):
        try:
            spec.time_budget_s = float(min(M.TIME_BUDGET * 1.5, max(60.0, float(tb))))
        except (TypeError, ValueError):
            issues.append(f"bad time_budget_s {tb!r}")
    spec.rationale = str(raw.get("rationale", ""))[:300]
    spec.issues = issues
    return spec


def extract_json(text: str) -> dict:
    """First {...} block of a model answer."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in planner output")
    return json.loads(m.group(0))


# ----------------------------------------------------------------------------- evidence
COLOUR_WORDS = {"red": ["red", "빨간", "빨강", "적색"], "yellow": ["yellow", "노란", "노랑", "황색"],
                "blue": ["blue", "파란", "파랑", "청색"]}
BLOCK_WORDS = ["점검", "고장", "제외", "막", "쓰지 마", "가지 마", "금지", "maintenance", "blocked",
               "avoid", "skip", "do not", "don't", "broken", "closed"]
CLEAR_WORDS = ["끝났", "끝남", "완료", "재개", "정상", "풀렸", "done", "finished", "over", "back",
               "resumed", "cleared", "reopened"]
_NUM = {"1": 1, "2": 2, "3": 3, "4": 4, "한": 1, "두": 2, "세": 3, "네": 4, "하나": 1, "둘": 2,
        "셋": 3, "넷": 4, "one": 1, "two": 2, "three": 3, "four": 4}


def clauses(text: str):
    return [c.strip() for c in re.split(r"[,.;!?\n]|그리고|\band\b|\bbut\b|하고", text) if c.strip()]


def colours_mentioned(text: str):
    """Colours in order of first mention."""
    t = text.lower()
    hits = [(min(t.find(w) for w in ws if w in t), c) for c, ws in COLOUR_WORDS.items()
            if any(w in t for w in ws)]
    return [c for _, c in sorted(hits)]


def first_priority(top: str):
    """`top` gets 3, the others keep the default order."""
    others = [c for c in DEFAULT_PRIORITY if c != top]
    return {top: 3, others[0]: 2, others[1]: 1}


def _mentions(clause: str, station: str):
    return re.search(rf"(?<![A-Za-z]){station}(?![A-Za-z])", clause, re.I) is not None


def text_exclusions(text: str):
    """Stations a clause blocks, unless the same clause says the block is over."""
    out = []
    for cl in clauses(text):
        low = cl.lower()
        for s in STATIONS:
            if _mentions(cl, s) and any(k in low for k in BLOCK_WORDS) \
                    and not any(k in low for k in CLEAR_WORDS) and s not in out:
                out.append(s)
    return out


def cleared_stations(text: str):
    return [s for s in STATIONS for cl in clauses(text)
            if _mentions(cl, s) and any(k in cl.lower() for k in CLEAR_WORDS)]


def parse_count(text: str):
    """'2개', '두 개', 'three parts', '하나만' -> int, else None."""
    t = text.lower()
    m = re.search(r"\b(\d|one|two|three|four)\s*(parts?|items?|pieces?)\b", t) or \
        re.search(r"(\d|한|두|세|네)\s*개", t) or re.search(r"(하나|둘|셋|넷)\s*만", t)
    return _NUM[m.group(1)] if m else None


# ----------------------------------------------------------------------------- rules
class RulePlanner:
    """Deterministic fallback: keyword parsing of the instruction (no vision)."""

    COLOUR_WORDS = COLOUR_WORDS

    def plan(self, instruction: str, image=None) -> TaskSpec:
        t = instruction.lower()
        raw = {"priority": dict(DEFAULT_PRIORITY), "exclude": text_exclusions(instruction)}
        cols = colours_mentioned(instruction)
        if cols and any(k in t for k in ["first", "먼저", "우선", "부터"]):
            raw["priority"] = first_priority(cols[0])
        raw["max_parts"] = parse_count(instruction)
        spec = validate(raw, "rules")
        spec.rationale = "keyword rules"
        return spec


# ----------------------------------------------------------------------------- apply
def apply_spec(spec: TaskSpec, parts: list) -> list:
    """Re-label part values by colour priority. `parts` are dicts from randomize_mobile."""
    out = []
    for p in parts:
        colour = COLOURS[p["value"]]
        q = dict(p)
        q["colour"] = colour
        q["value"] = spec.priority.get(colour, p["value"])
        q["excluded"] = p["station"] in spec.exclude
        out.append(q)
    return out
