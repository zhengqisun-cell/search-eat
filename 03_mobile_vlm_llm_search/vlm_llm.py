"""Live VLM perception + LLM reasoning -- drop-in replacements for the stubs in
world_search.py. Off by default; enable with env flags + a valid OPENAI_API_KEY:

    $env:WS_USE_LLM = "1"   # rank blind spots with an LLM
    $env:WS_USE_VLM = "1"   # read obstacle colours from the camera with a VLM

The robot's behaviour is identical to the stubs -- only perception/reasoning are
swapped for models, so it generalises beyond the hard-coded colour rule.
"""

import base64
import io
import json
import os

import numpy as np


def _client():
    from openai import OpenAI
    return OpenAI()


def rank_obstacles_llm(command, obstacles, memory, model_name=None):
    """LLM reasoning: given the command + memory + mapped obstacles, return the
    obstacles ordered by how likely the target hides behind each (best first)."""
    model_name = model_name or os.environ.get("WS_LLM_MODEL", "gpt-4o-mini")
    items = [{"id": i, "object": o.get("object", o.get("colour", "?"))}
             for i, o in enumerate(obstacles)]
    prompt = (
        "You direct a robot searching for a target it cannot yet see; it will "
        "look in the blind spot behind whichever obstacle you choose first.\n"
        f"Command: {command}\n"
        f"Memory (commonsense): {memory}\n"
        f"Obstacles mapped so far: {items}\n"
        "Rank the obstacle ids by how likely the target is hidden behind each, "
        'most likely first. Return STRICT JSON {"order": [ids most-likely-first]}.'
    )
    resp = _client().chat.completions.create(
        model=model_name, messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}, temperature=0)
    order = json.loads(resp.choices[0].message.content).get("order", [])
    ranked, seen = [], set()
    for i in order:
        if isinstance(i, int) and 0 <= i < len(obstacles) and i not in seen:
            ranked.append(obstacles[i])
            seen.add(i)
    for i, o in enumerate(obstacles):       # append anything the LLM omitted
        if i not in seen:
            ranked.append(o)
    return ranked


def _png_b64(img):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def perceive_obstacles_vlm(model, data, renderer, blobs, robot_xy, model_name=None):
    """VLM perception from the robot's FIRST-PERSON view (not a god's-eye image).

    The occupancy map already gives each obstacle's position; for each one we
    render what the robot sees looking straight at it (eye at the robot, aimed at
    the blob), and ask the VLM the colour of the box ahead. The robot is behind
    the camera and the target is occluded by the obstacle, so neither leaks in.
    """
    import mujoco
    model_name = model_name or os.environ.get("WS_VLM_MODEL", "gpt-4o-mini")
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[2] = 1                      # obstacles/walls only
    client = _client()
    prompt = (
        "First-person view from a robot looking straight ahead at a single box. "
        "Report that box's colour as ONE of [red, orange, yellow, green, cyan, "
        'blue, purple, brown]. Return STRICT JSON {"colour": "..."}.'
    )
    out = []
    for b in blobs:
        bx, by = b["centroid"]
        dx, dy = bx - robot_xy[0], by - robot_xy[1]          # robot -> blob
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [bx, by, 0.3]
        cam.distance = max(float(np.hypot(dx, dy)), 0.6)      # eye sits at the robot
        cam.azimuth = float(np.degrees(np.arctan2(dy, dx)))
        cam.elevation = -6.0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        b64 = _png_b64(renderer.render())
        resp = client.chat.completions.create(
            model=model_name, messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/png;base64,{b64}"}}]}],
            response_format={"type": "json_object"}, temperature=0)
        b = dict(b)
        b["colour"] = str(json.loads(resp.choices[0].message.content)
                          .get("colour", "?")).lower()
        b["rgb"] = np.array([0.5, 0.5, 0.5])
        out.append(b)
    return out
