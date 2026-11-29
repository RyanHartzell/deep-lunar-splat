"""Prompts that seed SAM 2, and the sources that produce them.

A prompt is tied to (clip frame, object id). Every source returns the same `Prompt` records, so
manually clicked prompts and machine-generated ones (e.g. ground-truth rock / crater tops projected
into the image) go through the same SAM 2 path and are saved the same way in labels.json.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

import cv2
import numpy as np

from .clip import Clip


@dataclass
class Prompt:
    frame: int                                  # clip index
    obj_id: int
    kind: Literal["point", "box"]
    xy: list[float]                             # point: [x, y]; box: [x0, y0, x1, y1] (image pixels)
    positive: bool = True                       # points only
    source: str = "manual"                      # which PromptSource produced it

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Prompt":
        return cls(**d)


@dataclass
class SeedObject:
    """An object a source wants created, with its prompts. `category` must be a configured class."""
    category: str
    prompts: list[Prompt]
    tag: str = ""
    meta: dict = field(default_factory=dict)
    kind: str = "thing"                         # "thing" (an instance) or "stuff" (a region of the class)


class PromptSource(Protocol):
    name: str

    def seed(self, clip: Clip) -> list[SeedObject]:
        """Objects + prompts for this clip. Prompt.obj_id is ignored; the label store assigns ids."""
        ...


def project_points(points_cam: np.ndarray, K: np.ndarray, D: np.ndarray | None,
                   size_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Project Nx3 points in the camera *optical* frame (z forward) to pixels.

    Returns (Nx2 pixel coords, N bool visible), where visible = in front of the camera and inside
    the image. Use this once points are expressed in the camera frame.
    """
    pts = np.asarray(points_cam, np.float64).reshape(-1, 3)
    uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), np.asarray(K, np.float64).reshape(3, 3),
                              None if D is None else np.asarray(D, np.float64))
    uv = uv.reshape(-1, 2)
    h, w = size_hw
    vis = (pts[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv, vis


def rotate_uv_180(uv: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Map Nx2 pixel coords between the raw camera image and the 180-degree-rotated clip frames
    (the map is its own inverse). Apply to `project_points` output when clip.rotation_deg == 180,
    since clip.meta["camera_info"] describes the raw, unrotated image."""
    h, w = size_hw
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    return np.stack([(w - 1) - uv[:, 0], (h - 1) - uv[:, 1]], axis=1)


class ProjectedGTPromptSource:
    """STUB: seed SAM 2 with ground-truth rock / crater tops projected into each clip frame.

    Intended pipeline (not implemented yet):
      1. Read GT feature positions (rock tops / crater centres + class) from the GT bag directory.
         Needs: the GT message type and the frame its points are expressed in.
      2. For each clip frame (or every Nth), look up T_camera<-gt_frame at `frame["stamp_ns"]`,
         using the camera frame in `frame["frame_id"]`. Sources: /tf + /tf_static from the bag;
         if /tf_static is missing, build the static chain from the robot URDF.
      3. `project_points(...)` with clip.meta["camera_info"] K/D (raw image), then `rotate_uv_180`
         if clip.rotation_deg == 180. Keep visible points and drop occluded or far ones (range gate).
      4. One SeedObject per GT feature: a positive point at the projected top, on the frame where
         the feature is closest / most central. SAM 2 then propagates through the clip.
         Craters may need a box or several points rather than a single centre point.
    """

    name = "projected_gt"

    def __init__(self, gt_bag_dir, urdf_path=None, gt_topic: str | None = None):
        self.gt_bag_dir, self.urdf_path, self.gt_topic = gt_bag_dir, urdf_path, gt_topic

    def seed(self, clip: Clip) -> list[SeedObject]:
        raise NotImplementedError(
            "ProjectedGTPromptSource is a stub. Needs: GT message type and frame, TF source "
            "(/tf_static in bag or URDF), and camera_info in the clip. See the class docstring.")


PROMPT_SOURCES: dict[str, type] = {"projected_gt": ProjectedGTPromptSource}
