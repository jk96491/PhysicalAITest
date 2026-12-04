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


# ----------------------------------------------------------------------------- rules
class RulePlanner:
    """Deterministic fallback: keyword parsing of the instruction (no vision)."""

    COLOUR_WORDS = {"red": ["red", "빨간", "빨강", "적색"], "yellow": ["yellow", "노란", "노랑", "황색"],
                    "blue": ["blue", "파란", "파랑", "청색"]}

    def plan(self, instruction: str, image=None) -> TaskSpec:
        t = instruction.lower()
        raw = {"priority": dict(DEFAULT_PRIORITY), "exclude": []}
        first = None
        for c, words in self.COLOUR_WORDS.items():
            if any(w in t for w in words):
                pos = min(t.find(w) for w in words if w in t)
                if first is None or pos < first[1]:
                    first = (c, pos)
        if first and any(k in t for k in ["first", "먼저", "우선", "부터"]):
            others = [c for c in DEFAULT_PRIORITY if c != first[0]]
            raw["priority"] = {first[0]: 3, others[0]: 2, others[1]: 1}
        for s in STATIONS:
            if re.search(rf"\b{s.lower()}\b|{s}\s*(스테이션|station|라인)", instruction, re.I) and \
                    any(k in t for k in ["점검", "고장", "제외", "막", "maintenance", "blocked", "avoid", "skip"]):
                raw["exclude"].append(s)
        m = re.search(r"(\d)\s*(개|parts?)", t)
        if m:
            raw["max_parts"] = int(m.group(1))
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
