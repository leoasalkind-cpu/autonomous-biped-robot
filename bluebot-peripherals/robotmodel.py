"""Read the Blue-Bot MuJoCo model (MJCF) into JSON for the browser's 3D view.

Supports the subset this model uses plus the common primitives: bodies with pos
and quat, geoms of type box, sphere, capsule, cylinder and plane (size form, with
pos and quat), hinge/slide/ball joints and free joints. Anything else (meshes,
includes, default classes, fromto, euler angles, ...) is reported as an error
rather than drawn incorrectly. All poses are the model's reference pose (qpos0).
"""
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "robot_model" / "blue_bot_pose_hold_test.xml"
GEOMS = {"box", "sphere", "capsule", "cylinder", "plane"}
UNSUPPORTED_TAGS = {"include", "mesh", "texture", "hfield", "skin", "default", "composite", "flexcomp", "frame"}
UNSUPPORTED_ATTRS = {"class", "childclass", "euler", "axisangle", "xyaxes", "zaxis", "fromto", "mesh", "material",
                     "file"}


def floats(text, default):
    return [float(v) for v in text.split()] if text else list(default)


def parse(path=MODEL):
    data = path.read_bytes()
    root = ET.fromstring(data)
    problems = []
    for el in root.iter():
        if el.tag in UNSUPPORTED_TAGS:
            problems.append(f"<{el.tag}> is not supported by the dashboard renderer")
        for key in UNSUPPORTED_ATTRS & set(el.attrib):
            problems.append(f"<{el.tag} name={el.get('name')!r}> uses {key}=, not supported by the dashboard renderer")
    compiler = root.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        problems.append("compiler angle must be radian (joint ranges are read as radians)")
    if problems:
        raise ValueError("; ".join(sorted(set(problems))))

    joints = []

    def geom(el):
        kind = el.get("type", "sphere")
        if kind not in GEOMS:
            raise ValueError(f"geom {el.get('name')!r} has unsupported type {kind}")
        return {"name": el.get("name"), "type": kind, "size": floats(el.get("size"), [0, 0, 0]),
                "pos": floats(el.get("pos"), [0, 0, 0]), "quat": floats(el.get("quat"), [1, 0, 0, 0]),
                "rgba": floats(el.get("rgba"), [0.5, 0.5, 0.5, 1])}

    def body(el, parent):
        out = {"name": el.get("name"), "pos": floats(el.get("pos"), [0, 0, 0]),
               "quat": floats(el.get("quat"), [1, 0, 0, 0]), "geoms": [], "joints": [], "children": []}
        for child in el:
            if child.tag == "geom":
                out["geoms"].append(geom(child))
            elif child.tag in ("joint", "freejoint"):
                kind = "free" if child.tag == "freejoint" else child.get("type", "hinge")
                joint = {"name": child.get("name"), "type": kind, "body": out["name"], "parent_body": parent,
                         "pos": floats(child.get("pos"), [0, 0, 0]), "axis": floats(child.get("axis"), [0, 0, 1]),
                         "range": floats(child.get("range"), []) or None}
                out["joints"].append(joint)
                joints.append(joint)
            elif child.tag == "body":
                out["children"].append(body(child, out["name"]))
        return out

    world = root.find("worldbody")
    scene = {"world_geoms": [geom(g) for g in world.findall("geom")],
             "bodies": [body(b, None) for b in world.findall("body")],
             "lights": [{"pos": floats(l.get("pos"), [0, 0, 1]), "dir": floats(l.get("dir"), [0, 0, -1]),
                         "directional": l.get("directional") == "true"} for l in world.findall("light")]}
    head = root.find("visual/headlight")
    hinge = [j for j in joints if j["type"] == "hinge"]
    return {"model": root.get("model"), "file": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(data).hexdigest()[:16],
            "headlight": {k: floats(head.get(k), [0.1, 0.1, 0.1]) for k in ("ambient", "diffuse")} if head is not None else None,
            "joints": joints, "hinge_count": len(hinge), "actuators": [a.get("joint") for a in root.iter("position")],
            **scene}


_cache = {}


def load():
    """Parsed model, re-read when the file changes. Errors are returned, not raised."""
    try:
        stamp = MODEL.stat().st_mtime
    except OSError as exc:
        return {"error": f"Model not found: {exc}"}
    if _cache.get("stamp") != stamp:
        try:
            _cache.update(stamp=stamp, model=parse())
        except Exception as exc:
            _cache.update(stamp=stamp, model={"error": f"{MODEL.relative_to(ROOT)}: {exc}"})
    return _cache["model"]
