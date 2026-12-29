#!/usr/bin/env python3
"""One-command deterministic runner for all 6 tracks (A-F) and figure generation."""
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ORDER = [
    "track_a_provenance.py",
    "track_b_descriptor_atlas.py",
    "track_c_inherited_vs_acquired.py",
    "track_d_cultural_archaeology.py",
    "track_e_forensics.py",
    "track_f_capacity.py",
    "generate_figures.py",
    "export_catalogs.py",
    "phase2_deep_probes.py",
    "generate_phase2_figure.py",
]


def main():
    for name in ORDER:
        path = SCRIPTS / name
        print(f"\n{'='*72}\nRUNNING {name}\n{'='*72}")
        subprocess.run([sys.executable, str(path)], check=True)
    print("\nALL TRACKS (A-F) AND FIGURES COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
