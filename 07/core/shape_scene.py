"""Target shape specs and XML generation for grasp evaluation."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import config as cfg
from project_paths import DEFAULT_XML


PLAT_TOP = cfg.PLAT_TOP
SOFT_GRIP_MARGIN = 0.0006
SOFT_GRIP_GAP = 0.0001
SOFT_GRIP_SOLREF = "0.006 1"
SOFT_GRIP_SOLIMP = "0.94 0.995 0.0005"

SHAPES = {
    "box": {"type": "box", "size": "0.012 0.012 0.0125", "half_z": 0.0125},
    "wide_box": {"type": "box", "size": "0.020 0.014 0.010", "half_z": 0.010},
    "tall_box": {"type": "box", "size": "0.010 0.010 0.025", "half_z": 0.025},
    "cylinder": {"type": "cylinder", "size": "0.014 0.018", "half_z": 0.018},
    "sphere": {"type": "sphere", "size": "0.016", "half_z": 0.016},
    "spindle": {"type": "ellipsoid", "size": "0.010 0.010 0.030", "half_z": 0.030, "mass": "0.014"},
    "capsule": {"type": "capsule", "size": "0.009 0.024", "half_z": 0.033, "mass": "0.014"},
    "flat_ellipsoid": {"type": "ellipsoid", "size": "0.025 0.014 0.008", "half_z": 0.008, "mass": "0.014"},
    "l_block": {
        "half_z": 0.020,
        "parts": [
            {"name": "target", "type": "box", "size": "0.010 0.010 0.020", "pos": "0 0 0", "mass": "0.008"},
            {"name": "target_arm", "type": "box", "size": "0.024 0.010 0.010", "pos": "0.014 0 0.010", "mass": "0.006"},
        ],
    },
}


def _target_part_specs(spec: dict[str, object]) -> list[dict[str, object]]:
    if "parts" in spec:
        return [dict(part) for part in spec["parts"]]  # type: ignore[index]
    return [
        {
            "name": "target",
            "type": spec["type"],
            "size": spec["size"],
            "mass": spec.get("mass", "0.015"),
        }
    ]


def make_shape_xml(
    shape_name: str,
    spec: dict[str, object],
    out_dir: Path,
    soft_grip_contact: bool = False,
    base_xml: Path = DEFAULT_XML,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(base_xml)
    root = tree.getroot()
    include = root.find("include")
    if include is not None:
        include.set("file", "so101_new_calib.xml")
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("worldbody not found")

    platform_geom = worldbody.find("./geom[@name='platform']")
    if platform_geom is not None:
        platform_geom.set("friction", cfg.PLATFORM_FRICTION)

    for body in list(worldbody.findall("body")):
        if body.get("name") in {"obst_a", "obst_b", "obst_c"}:
            worldbody.remove(body)

    target_body = worldbody.find("./body[@name='target_body']")
    if target_body is None:
        raise RuntimeError("target_body not found")
    target_body.set("pos", f"0.30 0.0 {PLAT_TOP + float(spec['half_z']):.6f}")

    for geom in list(target_body.findall("geom")):
        name = geom.get("name", "")
        if name.startswith("target_"):
            target_body.remove(geom)

    target_geom = target_body.find("./geom[@name='target']")
    if target_geom is None:
        raise RuntimeError("target geom not found")
    base_attrs = dict(target_geom.attrib)
    parts = _target_part_specs(spec)
    target_names = []
    for index, part in enumerate(parts):
        geom = target_geom if index == 0 else ET.SubElement(target_body, "geom", base_attrs)
        name = str(part.get("name", "target" if index == 0 else f"target_part_{index}"))
        target_names.append(name)
        geom.set("name", name)
        geom.set("type", str(part["type"]))
        geom.set("size", str(part["size"]))
        geom.set("mass", str(part.get("mass", spec.get("mass", "0.015"))))
        geom.set("friction", str(part.get("friction", "20.0 0.5 0.01")))
        geom.set("condim", str(part.get("condim", "6")))
        if "pos" in part:
            geom.set("pos", str(part["pos"]))
        else:
            geom.attrib.pop("pos", None)
        if "quat" in part:
            geom.set("quat", str(part["quat"]))
        else:
            geom.attrib.pop("quat", None)

    if soft_grip_contact:
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for old_pair in list(contact.findall("pair")):
            if old_pair.get("geom1") in target_names and old_pair.get("geom2") in {"fixed_pad_col", "moving_pad_col"}:
                contact.remove(old_pair)
        for target_name in target_names:
            for pad_name in ("fixed_pad_col", "moving_pad_col"):
                ET.SubElement(
                    contact,
                    "pair",
                    {
                        "geom1": target_name,
                        "geom2": pad_name,
                        "condim": "6",
                        "margin": f"{SOFT_GRIP_MARGIN:.6f}",
                        "gap": f"{SOFT_GRIP_GAP:.6f}",
                        "solref": SOFT_GRIP_SOLREF,
                        "solimp": SOFT_GRIP_SOLIMP,
                    },
                )

    xml_path = out_dir / f"generated_{shape_name}.xml"
    tree.write(xml_path, encoding="unicode")
    return xml_path
