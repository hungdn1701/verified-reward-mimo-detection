#!/usr/bin/env python3
"""Compare regenerated tables and figures with the versions used in the paper."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference_outputs"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    failed = False
    for reference in sorted([*REFERENCE.glob("*.tex"), *REFERENCE.glob("*.pdf")]):
        folder = "generated" if reference.suffix == ".tex" else "figures"
        candidate = ROOT / "paper" / folder / reference.name
        if not candidate.is_file():
            state, failed = "MISSING", True
        elif digest(candidate) == digest(reference):
            state = "identical"
        elif reference.suffix == ".pdf":
            state = "different bytes (inspect visually; depends on matplotlib and fonts)"
        else:
            state, failed = "DIFFERENT", True
        print(f"{reference.name}: {state}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
