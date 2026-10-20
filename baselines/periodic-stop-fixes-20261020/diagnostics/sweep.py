"""Run replay_grasp.py over perturbations, 2 at a time. Usage: sweep.py <pkg_dir> <case> <json-list-of-dicts>"""
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

pkg, case, variants = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
runtime = sys.argv[4] if len(sys.argv) > 4 else f"{pkg}/runtime"
here = Path(__file__).resolve().parent
color = case.split("/")[1]


def run(v):
    out = subprocess.run([sys.executable, "-I", str(here / "replay_grasp.py"), runtime,
                          f"{pkg}/validation/original/cases.json",
                          f"{pkg}/validation/completed/target-control/{color}/result.json", case, json.dumps(v)],
                         capture_output=True, text=True, timeout=1200).stdout
    res = re.search(r"RESULT: (.*)", out)
    force = re.search(r'"maximum_contact_force": ([0-9.e-]+)', out)
    end = re.search(r"^END (.*)$", out, re.M)
    return f"{json.dumps(v)} => {res.group(1) if res else out[-300:]} | maxF {force.group(1) if force else '-'} | {end.group(1) if end else ''}"


with ThreadPoolExecutor(2) as pool:
    for line in pool.map(run, variants):
        print(line, flush=True)
