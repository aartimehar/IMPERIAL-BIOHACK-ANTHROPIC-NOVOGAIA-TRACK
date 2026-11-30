"""`python -m biohack`: list the pipeline's stages, or run them all.

    uv run python -m biohack        # show the commands, in order
    uv run python -m biohack all    # run every stage, start to finish

Each stage is also a command of its own; see README.md.
"""

from __future__ import annotations

import subprocess
import sys

# (module to run, its arguments, what it does)
STAGES = [
    ("biohack.extract.cli", [], "images -> submission_files/spectra.mgf"),
    ("biohack.identify.cli", [], "spectra -> submission_files/structures.csv"),
    ("biohack.bind.cli", ["run"], "molecules -> submission_files/targets.csv and poses/"),
]


def main() -> int:
    if sys.argv[1:] == ["all"]:
        for module, arguments, purpose in STAGES:
            print(f"== {purpose}", flush=True)
            status = subprocess.call([sys.executable, "-m", module, *arguments])
            if status != 0:
                return status
        return 0

    print("The pipeline has three stages. Run them in this order:\n")
    for module, arguments, purpose in STAGES:
        command = " ".join(["biohack-" + module.split(".")[1], *arguments])
        print(f"  uv run {command:<18} {purpose}")
    print("\nOr run all three:  uv run python -m biohack all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
