"""Run the project-local Claude MCP server over standard input/output."""
import json
import os

os.environ.setdefault("BLUEBOT_EVENT_SOURCE", f"Claude chat via MCP (pid {os.getpid()})")

from mcp.server.fastmcp import FastMCP, Image  # noqa: E402

import imaging  # noqa: E402
import sensors  # noqa: E402

app = FastMCP("bluebot-sensors")
app.tool()(sensors.Record_Task)
app.tool()(sensors.Record_Lidar)
app.tool()(sensors.Get_Direction_from_IMU)


def _jpeg(path):
    with open(path, "rb") as handle:
        return Image(data=handle.read(), format="jpeg")


@app.tool(structured_output=False)
def Take_Image() -> list:
    """Capture an IMX519 still and return a preview plus the full JPEG path on the Pi.

    Returns the original JPEG path, a high-quality copy about 1600 px on the long edge,
    and JSON with capture_id and the pixel sizes of the original and of the copy sent.
    For more detail of the same capture use Get_Image_Detail with its capture_id.
    """
    shot = sensors.Take_Image()
    path = shot["image_path"]
    try:
        sent = imaging.overview(path)
    except Exception as exc:  # the photo itself is saved; report the copy failure
        return [path, json.dumps({**shot, "copy_error": str(exc)})]
    info = {"capture_id": sent["capture_id"], "image_path": path,
            "original_width": sent["width"], "original_height": sent["height"],
            "sent_width": sent["sent_width"], "sent_height": sent["sent_height"],
            "sent_path": sent["sent_path"]}
    return [path, _jpeg(sent["sent_path"]), json.dumps(info)]


@app.tool(structured_output=False)
def Get_Image_Detail(image: str, left: float = 0.0, top: float = 0.0, right: float = 1.0, bottom: float = 1.0,
                     units: str = "fraction", max_edge: int = 1600) -> list:
    """Closer view of a saved Take_Image capture, cropped from the full-resolution original.

    image: capture_id from Take_Image, or its JPEG path. No new photo is taken.
    Region (left, top, right, bottom), origin top-left, x right, y down:
      units="fraction"    0-1 of width/height (same in the overview and the original)
      units="overview_px" pixels in the ~1600 px copy Take_Image returned
      units="original_px" pixels in the full-resolution JPEG
    The default region is the whole image. max_edge (64-2400) caps the long edge sent;
    small regions are sent at native resolution and never upscaled.
    """
    result = sensors.Get_Image_Detail(image, left, top, right, bottom, units, max_edge)
    return [json.dumps(result), _jpeg(result["sent_path"])]


if __name__ == "__main__":
    app.run(transport="stdio")
