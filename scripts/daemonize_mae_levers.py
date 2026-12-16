#!/usr/bin/env python3
"""Detach run_mae_levers.sh so Cursor/agent process teardown cannot kill it."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_mae_levers.sh"
LOG = Path.home() / ".cache" / "eeg_mae" / "runs" / "mae_levers_daemon.out"
PIDFILE = Path.home() / ".cache" / "eeg_mae" / "runs" / "mae_levers.pid"

LOG.parent.mkdir(parents=True, exist_ok=True)

if os.fork() > 0:
    sys.exit(0)
os.setsid()
if os.fork() > 0:
    sys.exit(0)

os.chdir(ROOT)
os.environ["CAFFEINATED"] = "1"
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTHONPATH", "src")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

with LOG.open("a") as log:
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
PIDFILE.write_text(str(os.getpid()))
os.execvp("caffeinate", ["caffeinate", "-i", "bash", str(SCRIPT)])
