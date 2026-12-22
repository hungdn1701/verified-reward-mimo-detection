"""CLI contract for the immutable JWCN R1 paper-asset renderer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "render_jwcn_r1_paper_assets.py"


def test_help_exposes_read_only_default_and_explicit_write_gate():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--write-assets" in result.stdout
    assert "read-only" in result.stdout
    assert "complete" in result.stdout
