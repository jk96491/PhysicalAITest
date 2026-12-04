"""Layer 0 - local VLM task planner (Qwen2.5-VL, runs on this PC).

Input : operator instruction (Korean or English) + a facility-camera image of
        the cell (stations, parts, maintenance barriers)
Output: a TaskSpec (validated, clamped) - never motion commands.

Device: CUDA when enough free VRAM, otherwise CPU (slow but fine: one call per
shift). If the model is missing or its answer is invalid, the RulePlanner is
used and the fallback is recorded in the spec.
"""
import re
import time

from .task_spec import (DEFAULT_PRIORITY, RulePlanner, TaskSpec, cleared_stations, colours_mentioned,
                        extract_json, first_priority, parse_count, text_exclusions, validate)

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

SYSTEM = (
    "You are the task planner of a factory mobile robot. You do NOT control motion. "
    "The image is the facility camera, top view, with zone labels STATION A, STATION B and PACKING. "
    "Step 1 - observe: which labelled station has a red-white striped maintenance barrier with "
    "orange traffic cones next to it? Step 2 - read the operator instruction.\n"
    "Output ONLY this JSON object:\n"
    '{"barrier_at": [station letters with a barrier, or empty], '
    '"priority": {"red": 1-3, "yellow": 1-3, "blue": 1-3}, '
    '"exclude": [stations the instruction asks to avoid], '
    '"max_parts": null unless the instruction gives a number, "rationale": "one short sentence"}\n'
    "priority 3 = most important; keep the default red 3, yellow 2, blue 1 unless the instruction "
    "changes it. Do not invent limits that the instruction does not state."
)

INTENT = (
    "You convert a factory operator instruction into JSON for a robot task planner. "
    "Parts are red, yellow or blue. Default priority: red 3, yellow 2, blue 1 (3 = most important). "
    "If the instruction says a colour first, give it 3 and keep the others in default order. "
    "Stations are A and B. Output ONLY: "
    '{"priority": {"red": n, "yellow": n, "blue": n}, "exclude": [stations to avoid], '
    '"max_parts": null or number given in the instruction, "rationale": "short"}'
)

BARRIER_Q = ("This is a crop of a factory camera around one workstation. Is there a red-and-white "
             "striped maintenance barrier or orange traffic cones in this image? Answer yes or no.")

# P(yes) on rendered crops: barrier 0.44-0.65, no barrier 0.17-0.20 (seeds 0-5, both stations)
BARRIER_THRESHOLD = 0.32

NUMBER_WORDS = ("1", "2", "3", "4", "한 ", "두 ", "세 ", "네 ", "하나", "둘", "셋", "넷",
                "one", "two", "three", "four")


class VLMPlanner:
    def __init__(self, model_id=MODEL_ID, device=None, min_free_gb=9.0, log=print):
        self.model_id, self.log = model_id, log
        self.device = device
        self.min_free_gb = min_free_gb
        self.model = self.processor = None
        self.fallback = RulePlanner()
        self.last_raw = ""
        self.last_latency = 0.0

    def _pick_device(self):
        import torch
        if self.device:
            return self.device
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            if free / 2**30 >= self.min_free_gb:
                return "cuda"
            self.log(f"VLM: only {free / 2**30:.1f} GB VRAM free -> using CPU")
        return "cpu"

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        dev = self._pick_device()
        dtype = torch.bfloat16          # 7.5 GB; float32 on CPU would need ~15 GB of RAM
        t0 = time.time()
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, dtype=dtype, device_map=dev, low_cpu_mem_usage=True)
        # small image budget keeps CPU inference tolerable
        self.processor = AutoProcessor.from_pretrained(self.model_id, min_pixels=256 * 28 * 28,
                                                       max_pixels=512 * 28 * 28)
        self.device = dev
        self.log(f"VLM: {self.model_id} loaded on {dev} in {time.time() - t0:.0f}s")

    def plan(self, instruction: str, image=None, crops=None) -> TaskSpec:
        """crops: {station: PIL image} for the visual check (preferred over the full view).

        Language and vision are separate queries; every field the VLM returns must be
        backed by evidence (station letters / numbers present in the instruction).
        Whatever fails falls back to rules, but the other half is kept.
        """
        try:
            self.load()
        except Exception as e:  # noqa: BLE001
            self.log(f"VLM unavailable ({e}); using rule fallback")
            spec = self.fallback.plan(instruction, image)
            spec.issues.append(f"vlm unavailable: {e}")
            return spec
        # --- vision: per-station yes/no
        seen, vision_ok = [], True
        self.barrier_p = {}
        try:
            for st, crop in (crops or {}).items():
                p = self._yes_prob(BARRIER_Q, crop)
                self.barrier_p[st] = round(p, 3)
                if p >= BARRIER_THRESHOLD:
                    seen.append(st)
        except Exception as e:  # noqa: BLE001
            vision_ok = False
            self.log(f"VLM vision check failed ({e})")
        self.seen_barriers = seen
        # --- language: intent with evidence checks
        source = "vlm"
        try:
            raw = extract_json(self._ask(instruction, None, system=INTENT)) if instruction.strip() else {}
            text = instruction.upper()
            vlm_ex = [str(x).strip().upper()[-1:] for x in (raw.get("exclude") or [])]
            vlm_ex = [x for x in vlm_ex if re.search(rf"(?<![A-Z]){x}(?![A-Z])", text)]
            # evidence: union with blocking clauses, minus stations the operator says are clear again
            cleared = cleared_stations(instruction)
            raw["exclude"] = [x for x in dict.fromkeys(vlm_ex + text_exclusions(instruction))
                              if x not in cleared]
            # priority: only a colour the instruction names can be promoted; the rest keep the default order
            cols = colours_mentioned(instruction)
            pr = raw.get("priority") if isinstance(raw.get("priority"), dict) else {}
            if cols:
                def score(c):
                    try:
                        return float(pr.get(c, 0))
                    except (TypeError, ValueError):
                        return 0.0
                top = max(cols, key=lambda c: (score(c), -cols.index(c)))
                raw["priority"] = first_priority(top)
            else:
                raw["priority"] = dict(DEFAULT_PRIORITY)
            # count: deterministic parse wins; a VLM number needs a number word in the text
            n = parse_count(instruction)
            if n is not None:
                raw["max_parts"] = n
            elif not any(w in instruction.lower() for w in NUMBER_WORDS):
                raw["max_parts"] = None
        except Exception as e:  # noqa: BLE001
            self.log(f"VLM intent parsing failed ({e}); rules for the language part")
            r = self.fallback.plan(instruction)
            raw = {"priority": r.priority, "exclude": r.exclude, "max_parts": r.max_parts,
                   "rationale": "rules (language) + vlm (vision)"}
            source = "vlm+rules"
        raw["exclude"] = list(raw.get("exclude") or []) + seen
        spec = validate(raw, source if vision_ok else source + "(no vision)")
        if seen:
            spec.rationale = (spec.rationale + f" | barrier seen at {seen}").strip(" |")
        if len(spec.exclude) >= 2:
            spec.issues.append("every infeed station excluded: operator must confirm")
        return spec

    def _yes_prob(self, question, image):
        """P(yes) / (P(yes) + P(no)) of the first answer token (more stable than greedy text)."""
        import torch
        tok = self.processor.tokenizer
        yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
        no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
        msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with torch.no_grad():
            lg = self.model(**inputs).logits[0, -1].float()
        self.last_latency = time.time() - t0
        return torch.sigmoid(torch.logsumexp(lg[yes], 0) - torch.logsumexp(lg[no], 0)).item()

    def _ask(self, text_in, image, system=SYSTEM, max_new_tokens=160):
        import torch
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": text_in if system is None
                        else f"Operator instruction: {text_in}"})
        messages = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) \
            + [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image] if image is not None else None,
                                return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        self.last_latency = time.time() - t0
        ans = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True)[0]
        self.last_raw = ans
        self.log(f"VLM answer ({self.last_latency:.0f}s): {ans.strip()[:200]}")
        return ans


def default_spec():
    return TaskSpec(priority=dict(DEFAULT_PRIORITY))
