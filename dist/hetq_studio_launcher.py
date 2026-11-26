#!/usr/bin/env python3
"""
HetQ Compiler Studio — Self-Bootstrapping Portable Python Web UI Launcher.

Run directly on Windows, macOS, or Linux:
    python hetq_studio_launcher.py

Automatically checks and installs any missing Python dependencies (`qiskit`,
`rustworkx`, `numpy`, `scipy`, `networkx`, `matplotlib`, `pyyaml`) and launches
the HetQ Compiler Studio Web UI in your browser.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    ("qiskit", "qiskit>=1.0.0"),
    ("rustworkx", "rustworkx>=0.14.0"),
    ("numpy", "numpy>=1.24.0"),
    ("scipy", "scipy>=1.10.0"),
    ("networkx", "networkx>=3.0"),
    ("matplotlib", "matplotlib>=3.7.0"),
    ("yaml", "pyyaml>=6.0"),
]


def ensure_dependencies() -> None:
    missing = [
        spec for mod_name, spec in REQUIRED_PACKAGES
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"[HetQ] Installing missing dependencies: {', '.join(missing)} ...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *missing]
        )


def main() -> int:
    ensure_dependencies()
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "hetq" / "__init__.py").exists():
            sys.path.insert(0, str(candidate))
            break
    from hetq.cli import main as hetq_main

    argv = sys.argv[1:] if len(sys.argv) > 1 else ["studio"]
    return hetq_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
