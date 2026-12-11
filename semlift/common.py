"""Small shared helpers (paths, json, palette, scene staging). Heavier helpers: gsutil.py (3DGS), video.py (cards, ffmpeg)."""
import os
import numpy as np

PAL = np.array([[1, .1, .1], [1, .8, 0], [.1, .9, .2], [0, .7, 1], [.8, .2, 1],
                [1, .5, 0], [0, 1, .8], [1, .2, .7], [.6, 1, 0], [.5, .5, 1]])
C0 = 0.28209479177387814            # SH degree-0 constant


def xp(p):
    return os.path.abspath(os.path.expanduser(str(p)))


def pal(i):
    """Colour of instance id i."""
    return PAL[(int(i) - 1) % len(PAL)]


def read_json(p):
    import json
    with open(p) as f:
        return json.load(f)


def write_json(p, obj):
    import json
    os.makedirs(os.path.dirname(xp(p)) or ".", exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)


def n_registered(sparse_dir):
    """Number of registered images of a COLMAP binary model (first uint64 of images.bin)."""
    import struct
    with open(os.path.join(sparse_dir, "images.bin"), "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def stage_scene(run, scene, depth=None):
    """<run>/scene = symlinks (images, sparse, [depths]) onto the shared scene. Idempotent; the model's cfg_args point here, so a
    machine that only pulled the model + scene can rebuild it."""
    stage = os.path.join(xp(run), "scene"); os.makedirs(stage, exist_ok=True)
    links = {"images": xp(scene) + "/images", "sparse": xp(scene) + "/sparse"}
    if depth:
        links["depths"] = xp(depth)
    for n, t in links.items():
        l = os.path.join(stage, n)
        if os.path.islink(l) or os.path.exists(l):
            os.unlink(l)
        os.symlink(t, l)
    return stage
