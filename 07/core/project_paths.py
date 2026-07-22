"""Shared paths for the GraspSight-07 scripts."""

from __future__ import annotations

import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR / "model"
RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_XML = MODEL_DIR / "grasp_scene.xml"
DEFAULT_THINKGRASP_ROOT = Path(os.environ.get("THINKGRASP_ROOT", "/home/zhengqi-sun/桌面/ThinkGrasp-git"))
