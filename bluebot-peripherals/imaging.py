"""Agent-sized copies and detail crops of full-resolution Take_Image captures.

Coordinate systems for a region (left, top, right, bottom); origin is the
top-left corner, x to the right, y down, right/bottom exclusive:

  fraction     0.0-1.0 of the image width and height. Identical in the overview
               and the original, because the overview keeps the aspect ratio.
  overview_px  pixels in the overview copy returned by Take_Image (its size is
               reported as sent_width x sent_height). Converted per axis:
               x_original = x_overview * original_width / sent_width, same for y.
  original_px  pixels in the saved full-resolution JPEG.

Example: a label at overview pixels (800, 300)-(1000, 420) in a 1600x1201
overview of a 4656x3496 capture is original pixels (2328, 873)-(2910, 1223).
"""
import re
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
from paths import CAPTURES  # noqa: E402
DERIVED = CAPTURES / "derived"
OVERVIEW_EDGE = 1600
MAX_EDGE = 2400
ID_PATTERN = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{12}$")


def resolve(image):
    """Map a capture ID or a path to a JPEG inside captures/."""
    text = str(image).strip()
    if ID_PATTERN.match(text):
        path = CAPTURES / f"{text}.jpg"
    else:
        path = Path(text)
        if not path.is_absolute():
            path = ROOT / path
    path = path.resolve()
    if path.parent != CAPTURES.resolve() or path.suffix.lower() != ".jpg":
        raise ValueError("Give a Take_Image capture ID or a .jpg path directly inside captures/.")
    if not path.is_file():
        raise FileNotFoundError(f"No capture at {path}.")
    return path


def scaled_size(width, height, long_edge):
    scale = min(1.0, long_edge / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _render(path, box, long_edge, out_path, quality):
    """Crop `box` (original pixels) from `path`, shrink to `long_edge`, save JPEG."""
    left, top, right, bottom = box
    crop_w, crop_h = right - left, bottom - top
    out_w, out_h = scaled_size(crop_w, crop_h, long_edge)
    with Image.open(path) as photo:
        full_w, full_h = photo.size
        # Let libjpeg decode at 1/2, 1/4 or 1/8 scale when that still covers the output.
        k = out_w / crop_w
        photo.draft("RGB", (max(1, int(full_w * k + 0.999)), max(1, int(full_h * k + 0.999))))
        sx, sy = photo.size[0] / full_w, photo.size[1] / full_h
        region = photo.convert("RGB").crop((round(left * sx), round(top * sy), round(right * sx), round(bottom * sy)))
        if region.size != (out_w, out_h):
            region = region.resize((out_w, out_h), Image.LANCZOS)
        DERIVED.mkdir(parents=True, exist_ok=True)
        temp = out_path.with_name("." + out_path.name)
        region.save(temp, format="JPEG", quality=quality, optimize=True)
        temp.replace(out_path)
    return out_w, out_h


def overview(path, long_edge=OVERVIEW_EDGE):
    """High-quality copy of a capture for the agent, about `long_edge` px on the long side."""
    path = resolve(path)
    with Image.open(path) as photo:
        width, height = photo.size
    out = DERIVED / f"{path.stem}-overview-{long_edge}.jpg"
    sent_w, sent_h = _render(path, (0, 0, width, height), long_edge, out, 90)
    return {"capture_id": path.stem, "image_path": str(path), "width": width, "height": height,
            "sent_path": str(out), "sent_width": sent_w, "sent_height": sent_h}


def detail(image, left=0.0, top=0.0, right=1.0, bottom=1.0, units="fraction", max_edge=OVERVIEW_EDGE,
           overview_width=None, overview_height=None):
    """Crop a region of a saved capture at up to `max_edge` px. See the module docstring for units."""
    path = resolve(image)
    if not 64 <= int(max_edge) <= MAX_EDGE:
        raise ValueError(f"max_edge must be 64-{MAX_EDGE} pixels.")
    with Image.open(path) as photo:
        width, height = photo.size
    if units == "fraction":
        fx, fy = width, height
    elif units == "original_px":
        fx = fy = 1
    elif units == "overview_px":
        ow, oh = scaled_size(width, height, OVERVIEW_EDGE)
        ow, oh = overview_width or ow, overview_height or oh
        fx, fy = width / ow, height / oh
    else:
        raise ValueError("units must be fraction, overview_px or original_px.")
    box = (round(left * fx), round(top * fy), round(right * fx), round(bottom * fy))
    box = (max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3]))
    if box[2] - box[0] < 8 or box[3] - box[1] < 8:
        raise ValueError(f"Region is empty or under 8 px after clipping to the {width}x{height} original: {box}.")
    out = DERIVED / f"{path.stem}-detail-{time.strftime('%H%M%S')}-{box[0]}-{box[1]}-{box[2]}-{box[3]}.jpg"
    sent_w, sent_h = _render(path, box, int(max_edge), out, 92)
    return {"capture_id": path.stem, "image_path": str(path), "width": width, "height": height,
            "region_original_px": list(box),
            "region_fraction": [round(box[0] / width, 4), round(box[1] / height, 4),
                                round(box[2] / width, 4), round(box[3] / height, 4)],
            "sent_path": str(out), "sent_width": sent_w, "sent_height": sent_h,
            "detail_scale": round(sent_w / (box[2] - box[0]), 4)}
