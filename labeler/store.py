"""Label state for one clip: objects (tracks), their prompts, and per-frame masks (COCO RLE).

Every class is either a *thing* class (countable: each object is an instance with its own track id) or a
*stuff* class (amorphous regions such as regolith or shadow, with no instances). Internally both are SAM 2
objects with their own prompts, because one object can't take several disjoint regions well. On export,
stuff regions of the same class (and tag) are merged into one mask per frame with no track id.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from .clip import Clip
from .prompts import Prompt, SeedObject

UNKNOWN = "unknown"  # open-set bucket: distinct but unnamed features, told apart by `tag`
THING, STUFF = "thing", "stuff"
SCHEMA_VERSION = 2  # v2: category_kinds (thing / stuff); v1 files load with every class a thing

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
           (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180)]


def encode(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def decode(rle: dict) -> np.ndarray:
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}).astype(bool)


@dataclass
class LabelObject:
    id: int
    category: str
    tag: str = ""          # free text; for `unknown` this names the open-set feature ("bright ejecta", ...)
    note: str = ""
    frame_range: list[int] | None = None  # [first, last] clip frames it is tracked over (None = whole clip)
    # thing / stuff is a property of the class: see LabelStore.kind_of


class LabelStore:
    def __init__(self, clip: Clip, categories: list[str]):
        self.clip = clip
        self.categories = list(categories) + ([UNKNOWN] if UNKNOWN not in categories else [])
        self.kinds: dict[str, str] = {}                  # category -> THING / STUFF (missing = THING)
        self.objects: dict[int, LabelObject] = {}
        self.prompts: list[Prompt] = []
        self.masks: dict[int, dict[int, dict]] = {}     # frame -> obj_id -> RLE
        self._edit_gen = 0                               # bumped by every edit (dirty = True)
        self._saved_gen = 0                              # edit generation the files on disk hold
        self._save_lock = threading.Lock()
        self.pngs_stale = False                          # JSON saved without refreshing masks/ + semantic/ PNGs
        self.last_saved: float | None = None             # time.time() of the last successful save
        self.recovered_from_backup: list[str] = []
        self.version = 0                                 # bumped on every mask change (heatmap cache key)
        self._areas: tuple[int, dict[int, np.ndarray]] | None = None
        self.load()

    # ---- dirty tracking: a generation counter, so an edit made while a save is running stays unsaved ----
    @property
    def dirty(self) -> bool:
        return self._edit_gen != self._saved_gen

    @dirty.setter
    def dirty(self, value: bool):
        if value:
            self._edit_gen += 1
        else:
            self._saved_gen = self._edit_gen

    # ---- classes ----
    def add_category(self, name, kind: str | None = None) -> str:
        """Register a user-typed class name (whitespace collapsed), optionally as a thing or stuff class.
        New classes are appended, so the COCO category ids already written for this clip don't change.
        A class's kind can only change while no object uses it."""
        name = " ".join(str(name or "").split())
        if not name:
            raise ValueError("class name is empty")
        if name not in self.categories:
            self.categories.append(name)
            self.dirty = True
        if kind is not None and kind != self.kind_of(name):
            if kind not in (THING, STUFF):
                raise ValueError(f"kind must be {THING!r} or {STUFF!r}, not {kind!r}")
            if any(o.category == name for o in self.objects.values()):
                raise ValueError(f"'{name}' is already a {self.kind_of(name)} class here; "
                                 f"pick or type another class for {kind}")
            self.kinds[name] = kind
            self.dirty = True
        return name

    def kind_of(self, category: str) -> str:
        return self.kinds.get(category, THING)

    def is_stuff(self, oid: int) -> bool:
        return self.kind_of(self.objects[oid].category) == STUFF

    # ---- objects ----
    def new_object(self, category: str, tag: str = "", kind: str = THING) -> LabelObject:
        """A new thing instance, or a new region of a stuff class (`kind`)."""
        category = self.add_category(category, kind)
        oid = max(self.objects, default=0) + 1
        self.objects[oid] = LabelObject(oid, category, tag)
        self.dirty = True
        return self.objects[oid]

    def set_category(self, oid: int, name) -> str:
        """Move an object to another class of the same kind (a thing can't become stuff or vice versa)."""
        o = self.objects[oid]
        kind = self.kind_of(o.category)
        name = self.add_category(name)
        if self.kind_of(name) != kind:
            if any(p.category == name for p in self.objects.values() if p.id != oid):
                raise ValueError(f"'{name}' is a {self.kind_of(name)} class; this object is {kind}")
            self.kinds[name] = kind  # unused class: adopt this object's kind
        o.category = name
        self.dirty = True
        return name

    def delete_object(self, oid: int):
        self.objects.pop(oid, None)
        self.prompts = [p for p in self.prompts if p.obj_id != oid]
        for fm in self.masks.values():
            fm.pop(oid, None)
        self.dirty = True
        self.version += 1

    def color(self, oid: int) -> tuple[int, int, int]:
        o = self.objects.get(oid)
        if o is not None and self.kind_of(o.category) == STUFF:  # all regions of a stuff class share a colour
            i = self.categories.index(o.category) if o.category in self.categories else 0
            return PALETTE[-1 - i % len(PALETTE)]
        return PALETTE[(oid - 1) % len(PALETTE)]

    def add_seeds(self, seeds: list[SeedObject]) -> list[int]:
        """Create one object per seed with its prompts, frame range and any ready-made masks."""
        ids = []
        for s in seeds:
            o = self.new_object(s.category, s.tag, s.kind)
            for p in s.prompts:
                p.obj_id = o.id
                self.prompts.append(p)
            if s.frame_range:
                self.set_frame_range(o.id, *s.frame_range)
            for f, rle in s.masks.items():
                self.masks.setdefault(int(f), {})[o.id] = rle
            if s.masks:
                self.version += 1
            ids.append(o.id)
        return ids

    # ---- prompts ----
    def add_prompt(self, p: Prompt):
        if p.kind == "box":  # SAM 2 takes one box per object per frame, and it must come first
            self.prompts = [q for q in self.prompts if not (q.frame == p.frame and q.obj_id == p.obj_id and q.kind == "box")]
        self.prompts.append(p)
        self.dirty = True

    def prompts_on(self, frame: int, oid: int | None = None) -> list[Prompt]:
        return [p for p in self.prompts if p.frame == frame and (oid is None or p.obj_id == oid)]

    def undo_prompt(self, frame: int, oid: int) -> bool:
        for i in range(len(self.prompts) - 1, -1, -1):
            if self.prompts[i].frame == frame and self.prompts[i].obj_id == oid:
                del self.prompts[i]
                self.dirty = True
                return True
        return False

    def clear_prompts(self, frame: int, oid: int):
        self.prompts = [p for p in self.prompts if not (p.frame == frame and p.obj_id == oid)]
        self.dirty = True

    def prompted_frames(self, oid: int | None = None) -> list[int]:
        return sorted({p.frame for p in self.prompts if p.obj_id in self.objects and (oid is None or p.obj_id == oid)})

    # ---- frame ranges (where an object is visible / tracked) ----
    def frame_range(self, oid: int) -> tuple[int, int]:
        """The object's tracked range [lo, hi] as set (whole clip if unset). Propagation widens it to
        cover the object's prompts; see `effective_range`."""
        r = self.objects[oid].frame_range
        n = len(self.clip)
        return (0, n - 1) if not r else (max(0, int(r[0])), min(n - 1, int(r[1])))

    def effective_range(self, oid: int) -> tuple[int, int]:
        lo, hi = self.frame_range(oid)
        pf = self.prompted_frames(oid)
        return (min([lo] + pf), max([hi] + pf))

    def set_frame_range(self, oid: int, lo: int | None = None, hi: int | None = None):
        """Set one or both ends (others kept); ends are swapped if crossed. The whole clip clears it."""
        cur_lo, cur_hi = self.frame_range(oid)
        lo, hi = cur_lo if lo is None else int(lo), cur_hi if hi is None else int(hi)
        n = len(self.clip)
        lo, hi = sorted((max(0, min(n - 1, lo)), max(0, min(n - 1, hi))))
        self.objects[oid].frame_range = None if (lo, hi) == (0, n - 1) else [lo, hi]
        self.dirty = True

    def clear_outside_range(self, oid: int) -> int:
        """Drop the object's masks outside its effective range. Returns how many were dropped."""
        lo, hi = self.effective_range(oid)
        dropped = 0
        for f, fm in self.masks.items():
            if not lo <= f <= hi and fm.pop(oid, None) is not None:
                dropped += 1
        if dropped:
            self.dirty = True
            self.version += 1
        return dropped

    # ---- masks ----
    def set_masks(self, frame: int, masks: dict[int, np.ndarray], replace: bool = True):
        fm = {} if replace else dict(self.masks.get(frame, {}))
        for oid, m in masks.items():
            if oid in self.objects and m.any():
                fm[oid] = encode(m)
            else:
                fm.pop(oid, None)
        self.masks[frame] = fm
        self.dirty = True
        self.version += 1

    def get_masks(self, frame: int) -> dict[int, np.ndarray]:
        return {oid: decode(r) for oid, r in self.masks.get(frame, {}).items() if oid in self.objects}

    def find_objects(self, category: str, tag: str) -> list[int]:
        return [o.id for o in self.objects.values() if o.category == category and o.tag == tag]

    def coverage(self, oid: int) -> int:
        return sum(1 for fm in self.masks.values() if oid in fm)

    def areas(self) -> dict[int, np.ndarray]:
        """{obj_id: per-frame mask area in pixels (0 = no mask)}, from the RLEs (no decoding); cached."""
        if self._areas is None or self._areas[0] != self.version:
            n = len(self.clip)
            out = {oid: np.zeros(n, np.float32) for oid in self.objects}
            for f, fm in list(self.masks.items()):  # list(): propagation may add frames meanwhile
                for oid, rle in list(fm.items()):
                    if oid in out and 0 <= f < n:
                        out[oid][f] = float(mask_utils.area(_bytes_rle(rle)))
            self._areas = (self.version, out)
        return self._areas[1]

    # ---- persistence ----
    @property
    def labels_path(self) -> Path:
        return self.clip.root / "labels.json"

    @property
    def coco_path(self) -> Path:
        return self.clip.root / "annotations.json"

    def _read_json(self, path: Path) -> dict | None:
        """Parse `path`, falling back to its .bak (the previous save) if it is missing or unreadable."""
        for cand in (path, path.with_name(path.name + ".bak")):
            if not cand.is_file():
                continue
            try:
                d = json.loads(cand.read_text())
            except (OSError, ValueError) as e:
                warnings.warn(f"could not read {cand}: {e}")
                continue
            if cand != path:
                self.recovered_from_backup.append(path.name)
                warnings.warn(f"{path.name} unreadable, loaded the previous save from {cand.name}")
            return d
        return None

    def load(self):
        d = self._read_json(self.labels_path)
        if d is not None:
            saved = list(d.get("categories", []))  # saved order wins so category ids stay stable
            self.categories = saved + [c for c in self.categories if c not in saved]
            self.kinds = {c: k for c, k in d.get("category_kinds", {}).items() if k != THING}
            self.objects = {int(o["id"]): LabelObject(**o) for o in d["objects"]}
            self.prompts = [Prompt.from_dict(p) for p in d["prompts"]]
        coco = self._read_json(self.coco_path)
        if coco is not None:
            for a in coco["annotations"]:
                self.masks.setdefault(a["image_id"], {})[a["track_id"]] = a["segmentation"]
        self.dirty = False
        self.version += 1

    def save(self, model_id: str = "", write_index_pngs: bool = True) -> Path:
        """Write labels.json + annotations.json (+ the masks/ and semantic/ PNGs). Safe to call from a worker thread
        while the UI or propagation keeps editing: it works on a snapshot (dict / list copies are atomic under the
        GIL), each file is written to a temp file and renamed over the old one (a crash mid-save never leaves a
        half-written file), and the previous save is kept as <file>.bak."""
        with self._save_lock:
            gen = self._edit_gen
            masks = {f: dict(fm) for f, fm in list(self.masks.items())}
            objects = dict(self.objects)
            categories = list(self.categories)
            kinds = dict(self.kinds)
            prompts = list(self.prompts)
            kind_of = lambda c: kinds.get(c, THING)

            labels = {"schema_version": SCHEMA_VERSION, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "model": model_id, "categories": categories,
                      "category_kinds": {c: kind_of(c) for c in categories},
                      "objects": [asdict(o) for o in objects.values()],
                      "prompts": [p.to_dict() for p in prompts]}

            cat_id = {c: i + 1 for i, c in enumerate(categories)}
            h, w = self.clip.size_hw
            images = [{"id": f["clip_idx"], "file_name": f"frames/{f['clip_idx']:06d}.jpg", "height": h, "width": w,
                       "bag_idx": f["bag_idx"], "stamp_ns": f["stamp_ns"], "log_time_ns": f["log_time_ns"],
                       "frame_id": f["frame_id"]} for f in self.clip.frames]
            anns = []

            def add_ann(frame, rle, track_id, o):
                anns.append({"id": len(anns) + 1, "image_id": frame, "track_id": track_id,
                             "category_id": cat_id[o.category], "isthing": int(track_id is not None), "tag": o.tag,
                             "segmentation": rle, "area": float(mask_utils.area(_bytes_rle(rle))),
                             "bbox": [float(v) for v in mask_utils.toBbox(_bytes_rle(rle))], "iscrowd": 0})

            for frame in sorted(masks):
                stuff: dict[tuple[str, str], list[int]] = {}
                for oid, rle in sorted(masks[frame].items()):
                    o = objects.get(oid)
                    if o is None or o.category not in cat_id:
                        continue
                    if kind_of(o.category) == STUFF:
                        stuff.setdefault((o.category, o.tag), []).append(oid)
                    else:
                        add_ann(frame, rle, oid, o)
                for oids in stuff.values():  # one merged, instance-free annotation per stuff class + tag
                    rles = [_bytes_rle(masks[frame][oid]) for oid in oids]
                    merged = rles[0] if len(rles) == 1 else mask_utils.merge(rles, intersect=False)
                    merged = {"size": list(merged["size"]), "counts": merged["counts"].decode("ascii")}
                    add_ann(frame, merged, None, objects[oids[0]])
            coco = {"info": {"bag": self.clip.meta["bag"], "topic": self.clip.meta["topic"], "model": model_id,
                             "open_set_category": UNKNOWN, "image_rotation_deg": self.clip.rotation_deg},
                    "categories": [{"id": i, "name": c, "isthing": int(kind_of(c) == THING)} for c, i in cat_id.items()],
                    "images": images, "annotations": anns}

            # annotations first: if we die in between, labels.json (objects / prompts) is the older of the two,
            # which a reload or re-propagation recovers from
            _atomic_write(self.coco_path, json.dumps(coco))
            _atomic_write(self.labels_path, json.dumps(labels, indent=1))

            if write_index_pngs:
                (self.clip.root / "masks").mkdir(exist_ok=True)
                (self.clip.root / "semantic").mkdir(exist_ok=True)
                for f in range(len(self.clip)):
                    idx = np.zeros((h, w), np.uint16)   # instance ids, things only
                    sem = np.zeros((h, w), np.uint16)   # category ids, stuff under things
                    fm = {oid: decode(r) for oid, r in masks.get(f, {}).items() if oid in objects}
                    for oid, m in sorted(fm.items(), key=lambda kv: (kind_of(objects[kv[0]].category) != STUFF, kv[0])):
                        sem[m] = cat_id[objects[oid].category]
                        if kind_of(objects[oid].category) != STUFF:   # higher id wins overlaps
                            idx[m] = oid
                    cv2.imwrite(str(self.clip.root / "masks" / f"{f:06d}.png"), idx)
                    cv2.imwrite(str(self.clip.root / "semantic" / f"{f:06d}.png"), sem)
                self.pngs_stale = False
            else:
                self.pngs_stale = True
            self._saved_gen = max(self._saved_gen, gen)  # edits made during this save stay dirty
            self.last_saved = time.time()
        return self.coco_path

    def autosave(self, model_id: str = "") -> bool:
        """Quick checkpoint (JSON only, no PNGs) if anything changed since the last save. Returns whether it saved."""
        if not self.dirty:
            return False
        self.save(model_id, write_index_pngs=False)
        return True

    @property
    def needs_full_save(self) -> bool:
        return self.dirty or self.pngs_stale


def _atomic_write(path: Path, text: str):
    """Write via a temp file + fsync + rename, keeping the previous version as <name>.bak."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if path.is_file():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    os.replace(tmp, path)


def _bytes_rle(rle: dict) -> dict:
    return {"size": rle["size"], "counts": rle["counts"].encode("ascii")}
