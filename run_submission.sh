#!/usr/bin/env bash
# Rebuild every submission file from a clean checkout, in order, and check
# the result. Safe to re-run: each stage overwrites its own output.
#
#     ./run_submission.sh
#
# Takes about 40 minutes in total, most of it stage 1. Nothing uses the
# network. Logs go to outputs/.

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs

step() { printf '\n\033[1m==> %s\033[0m  (%s)\n' "$1" "$(date +%H:%M:%S)"; }

step "Syncing the environment"
uv sync

step "Running the tests"
uv run pytest -q

step "Stage 1/3: images -> submission_files/spectra.mgf  (~30 min)"
uv run biohack-extract 2>&1 | tee outputs/extract.log

step "Stage 2/3: spectra -> submission_files/structures.csv"
uv run biohack-identify 2>&1 | tee outputs/identify.log

step "Stage 3/3: molecules -> submission_files/targets.csv and poses/"
uv run biohack-bind run 2>&1 | tee outputs/bind.log

step "Checking the submission files"
uv run biohack-check

rm -f outputs/_images_for_claude.tar
printf '\n\033[1mDone.\033[0m All four submission files rebuilt.\n'
