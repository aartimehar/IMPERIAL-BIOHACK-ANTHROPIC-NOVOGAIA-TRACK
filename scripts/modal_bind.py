"""Run step 6 (`biohack-bind`) on Modal: prepare, then redock, then run.

    uv run --with modal modal run scripts/modal_bind.py                  # all three stages
    uv run --with modal modal run scripts/modal_bind.py --stages run     # one stage only
    uv run --with modal modal run scripts/modal_bind.py --test 50        # smoke test on 50 candidates

What is uploaded, into your own private Modal workspace only: `src/`,
`data/proteins/`, `data/candidates/` (for --test) and
`submission_files/structures.csv`. The remote job runs the same local code as
`uv run biohack-bind`; it makes no internet lookups and calls no model.

The docking cache lives in the Modal volume `biohack-bind-cache`, so an
interrupted `run` resumes where it stopped. Results come back to
`submission_files/targets.csv` and `submission_files/poses/` (or to
`outputs/modal_test/` with --test). When finished, delete the volume:

    uv run --with modal modal volume delete biohack-bind-cache
"""

from __future__ import annotations

from pathlib import Path

import modal

CPUS = 32
WORK = "/root/work"
CACHE = "/cache"
IGNORE = ["**/__pycache__", "**/*.pyc"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject("pyproject.toml")
    .env({"PYTHONPATH": f"{WORK}/src"})
    .add_local_dir("src", f"{WORK}/src", ignore=IGNORE)
    .add_local_dir("data/proteins", f"{WORK}/data/proteins")
    .add_local_dir("data/candidates", f"{WORK}/data/candidates")
    .add_local_file("submission_files/structures.csv", f"{WORK}/submission_files/structures.csv")
)

app = modal.App("biohack-bind")
cache = modal.Volume.from_name("biohack-bind-cache", create_if_missing=True)


@app.function(image=image, cpu=CPUS, memory=32768, timeout=24 * 60 * 60, volumes={CACHE: cache})
def bind(stage: str, extra: list[str]) -> tuple[int, dict[str, bytes]]:
    """Run one `biohack-bind` stage remotely; return its exit code and output files."""
    import os

    os.chdir(WORK)
    from biohack.bind.cli import main as bind_main

    out = Path("/tmp/out")
    (out / "poses").mkdir(parents=True, exist_ok=True)
    argv = [stage, "--cache", f"{CACHE}/bind", *extra]
    if stage == "run":
        argv += [
            "--jobs", str(CPUS - 1),
            "--out-targets", str(out / "targets.csv"),
            "--poses-dir", str(out / "poses"),
        ]
    try:
        code = bind_main(argv)
    finally:
        cache.commit()  # keep finished molecules so a rerun resumes
    files = {str(p.relative_to(out)).replace("\\", "/"): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    return code, files


@app.local_entrypoint()
def entry(stages: str = "prepare,redock,run", test: int = -1) -> None:
    for stage in [s.strip() for s in stages.split(",") if s.strip()]:
        print(f"\n=== biohack-bind {stage} (on Modal, {CPUS} CPUs) ===", flush=True)
        extra = ["--candidates", str(test)] if stage == "run" and test >= 0 else []
        code, files = bind.remote(stage, extra)
        if code and stage == "redock":
            print(f"redock exited with {code}: check the report above before trusting `run`.")
        elif code:
            raise SystemExit(f"biohack-bind {stage} failed with exit code {code}")
        if stage == "run":
            dest = Path("outputs/modal_test") if test >= 0 else Path("submission_files")
            for name, data in files.items():
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                print(f"wrote {path}")
