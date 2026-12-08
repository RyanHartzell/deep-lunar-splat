"""Cards and ffmpeg writer for the video stages."""
import os, subprocess
import numpy as np
from semlift.common import xp

BG = (14, 17, 23); FG = (235, 238, 242); MUT = (140, 150, 165); ACC = (255, 150, 40)


def font(size, bold=False):
    from PIL import ImageFont
    for p in (["/usr/share/fonts/truetype/lato/Lato-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
              ["/usr/share/fonts/truetype/lato/Lato-Medium.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Video:
    def __init__(self, path, W=1920, H=1080, fps=30):
        os.makedirs(os.path.dirname(xp(path)), exist_ok=True)
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", path],
                                  stdin=subprocess.PIPE)

    def put(self, im, n=1):
        b = np.asarray(im).tobytes()
        for _ in range(n):
            self.p.stdin.write(b)

    def close(self):
        self.p.stdin.close(); self.p.wait()
