"""Stage `scale`: metric scale (metres per COLMAP unit, `mpu`) from the ArUco tags, via rose-crpnvs `check_scale.py`.
Writes <out> = check_scale's JSON (n_markers, mpu, scale_error_pct, scale_spread_pct, ...)."""
import argparse, os, subprocess, sys
from semlift.common import xp, read_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True); ap.add_argument("--crpnvs", required=True, help="rose-crpnvs checkout")
    ap.add_argument("--out", required=True); ap.add_argument("--label", default="scene")
    ap.add_argument("--marker_size", type=float, default=0.10); ap.add_argument("--min_views", type=int, default=2)
    a = ap.parse_args(); os.makedirs(os.path.dirname(xp(a.out)), exist_ok=True)
    subprocess.run([sys.executable, f"{xp(a.crpnvs)}/postprocess/check_scale.py", "--colmap", f"{a.scene}/sparse/0", "--images", f"{a.scene}/images",
                    "--label", a.label, "--min-views", str(a.min_views), "--marker-size", str(a.marker_size), "--out", a.out], check=True)
    r = read_json(a.out); assert r.get("mpu"), "check_scale produced no mpu (no usable markers?)"
    print(f"mpu = {r['mpu']:.4f} m/unit from {r['n_markers']} tag(s)")


if __name__ == "__main__":
    main()
