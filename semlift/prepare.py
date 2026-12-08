"""Stage `prepare`: labeler clip dir -> prep/{images,masks,semantic} (+ camera.json when intrinsics are known).

--camera known : the clip carries camera_info (K, D of the RAW sensor). Frames/masks are undistorted to a PINHOLE camera.
                 If clip.json says image_rotation_deg=180 the frames are already rotated but K/D are not, so
                 cx,cy are mirrored and the tangential terms p1,p2 change sign.
--camera self  : no intrinsics (e.g. GoPro video). Frames are copied as they are; `build_scene` undistorts after SfM.
"""
import argparse, pathlib, shutil
import cv2
import numpy as np
from semlift.common import read_json, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--camera", choices=["known", "self"], required=True)
    a = ap.parse_args(); src = pathlib.Path(a.clip); out = pathlib.Path(a.out)
    for sub in ("images", "masks", "semantic"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    frames = sorted((src / "frames").glob("*.jpg"))
    assert frames, f"no frames in {src}/frames"
    if a.camera == "self":
        for p in frames:
            shutil.copy2(p, out / "images" / p.name)
            for sub in ("masks", "semantic"):
                if (src / sub / (p.stem + ".png")).exists():
                    shutil.copy2(src / sub / (p.stem + ".png"), out / sub / (p.stem + ".png"))
        print(f"copied {len(frames)} frames (intrinsics unknown)"); return
    clip = read_json(src / "clip.json"); ci = clip["camera_info"]
    K = np.array(ci["K"]).reshape(3, 3); D = np.array(ci["D"]); W, H = ci["width"], ci["height"]
    K2, D2 = K.copy(), D.copy()
    if int(clip.get("image_rotation_deg", 0)) == 180:
        K2[0, 2] = W - 1 - K[0, 2]; K2[1, 2] = H - 1 - K[1, 2]; D2[2] *= -1; D2[3] *= -1
    Knew, _ = cv2.getOptimalNewCameraMatrix(K2, D2, (W, H), 0, (W, H))      # alpha=0: no black borders
    m1, m2 = cv2.initUndistortRectifyMap(K2, D2, None, Knew, (W, H), cv2.CV_32FC1)
    for p in frames:
        cv2.imwrite(str(out / "images" / p.name), cv2.remap(cv2.imread(str(p)), m1, m2, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 98])
        for sub in ("masks", "semantic"):
            mp = src / sub / (p.stem + ".png")
            if mp.exists():
                cv2.imwrite(str(out / sub / mp.name), cv2.remap(cv2.imread(str(mp), -1), m1, m2, cv2.INTER_NEAREST))   # ids: never interpolate
    write_json(out / "camera.json", {"model": "PINHOLE", "w": W, "h": H, "fx": Knew[0, 0], "fy": Knew[1, 1], "cx": Knew[0, 2], "cy": Knew[1, 2]})
    print("undistorted", len(frames), "frames; Knew =", Knew.tolist())


if __name__ == "__main__":
    main()
