#!/usr/bin/env python
"""Run experiments E1-E4 for one dataset, every step in its own process.

Order: E1 (7 models, binary labels) -> E2 tuning (validation only) -> E2 runs -> E2 choice -> E3 (two-stage
and single-stage TabNet with the chosen setup) -> E4 (threshold sweep) -> E1 / P0 choices -> tables and
figures. Every choice is made on validation rows by Framework/p4_report.py.

A finished step leaves a marker file and is skipped when the driver is started again (resume after an
interruption); --force re-runs everything. The code version is written to CODE_SHA; the driver refuses to
start with uncommitted changes to tracked files, or to resume outputs written by another code version,
unless --smoke is given.

Example:
    caffeinate -i .venv/bin/python Framework/p4_run.py --data-dir Framework/data/nsl_none \
        --p0-results Framework/outputs/p0_baseline_v2/results.csv
"""

import argparse
import json
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from All_models import PAPER_MODELS  # noqa: E402
from two_stage import run_steps  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
TABNET_RESAMPLES = ["none", "smote", "kmeans_smote"]


def git(*args):
    return subprocess.run(["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True).stdout.strip()


def check_code_version(out_dir, smoke, force):
    sha = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty and not smoke:
        raise SystemExit(f"Tracked files have uncommitted changes; commit them first:\n{dirty}")
    path = os.path.join(out_dir, "CODE_SHA")
    if os.path.exists(path) and not force:
        with open(path) as f:
            previous = f.read().split()[0]
        if previous != sha and not smoke:
            raise SystemExit(f"{out_dir} was written by {previous}, current code is {sha}; use --force to start over")
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w") as f:
        f.write(sha + ("\n(dirty)\n" if dirty else "\n"))
    return sha


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default=None, help="Default: <data-dir>/outputs/p4 (p4_smoke with --smoke)")
    parser.add_argument("--p0-results", default=None,
                        help="P0 results.csv (default: <data-dir>/outputs/p0_baseline/results.csv if it exists)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--e1-models", nargs="+", default=list(PAPER_MODELS), choices=PAPER_MODELS)
    parser.add_argument("--max-epochs", type=int, default=None, help="TabNet epochs (default 100; 2 with --smoke)")
    parser.add_argument("--max-fpr", type=float, default=0.01)
    parser.add_argument("--smoke", action="store_true", help="Quick end-to-end check: 1 seed, 2 epochs, tiny tuning.")
    parser.add_argument("--force", action="store_true", help="Re-run finished steps.")
    args = parser.parse_args()

    seeds = args.seeds or ([42] if args.smoke else SEEDS)
    epochs = args.max_epochs or (2 if args.smoke else 100)
    out = args.output_dir or os.path.join(args.data_dir, "outputs", "p4_smoke" if args.smoke else "p4")
    p0 = args.p0_results or os.path.join(args.data_dir, "outputs", "p0_baseline", "results.csv")
    if not os.path.exists(p0):
        if args.p0_results or not args.smoke:
            raise SystemExit(f"P0 results not found: {p0} (pass --p0-results)")
        p0 = None
    sha = check_code_version(out, args.smoke, args.force)
    print(f"P4 experiments for {args.data_dir} -> {out} (code {sha[:8]}, seeds {seeds}, TabNet epochs {epochs})")

    py, fw = sys.executable, BASE_DIR
    seed_args = ["--seeds", *map(str, seeds)]
    logs = os.path.join(out, "logs")
    os.makedirs(logs, exist_ok=True)
    report = [py, os.path.join(fw, "p4_report.py"), "--data-dir", args.data_dir, "--p4-dir", out]
    if p0:
        report += ["--p0-results", p0]

    def step(name, cmd):
        marker = os.path.join(logs, f"{name}.done")
        if os.path.exists(marker) and not args.force:
            print(f"[skip] {name} (done)")
            return
        print(f"[run ] {name}")
        failed = run_steps([(name, cmd, os.path.join(logs, f"{name}.log"))])
        if failed:
            name, code, tail = failed
            raise SystemExit(f"Step '{name}' failed with exit code {code}. Last log lines:\n{tail}")
        open(marker, "w").close()

    # E1: Stage 1 candidates on binary labels
    for model in args.e1_models:
        step(f"e1_{model}", [py, os.path.join(fw, "All_models.py"), "--data-dir", args.data_dir, "--model", model,
                             "--binary", "--max-fpr", str(args.max_fpr), *seed_args,
                             "--output-dir", os.path.join(out, "e1"), "--quiet"])

    # E2: tuning on validation, then each TabNet option with its tuned settings, plus the LightGBM baseline
    tune_dir = os.path.join(out, "e2_tune")
    step("e2_tune", [py, os.path.join(fw, "p4_tune.py"), "--data-dir", args.data_dir, "--output-dir", tune_dir,
                     "--max-epochs", str(epochs)] + (["--smoke"] if args.smoke else []) + (["--force"] if args.force else []))
    e2_dir = os.path.join(out, "e2")
    for r in TABNET_RESAMPLES:
        params = os.path.join(tune_dir, f"best_{r}.json")
        if not os.path.exists(params):
            print(f"[skip] e2_tabnet_{r} (no tuned settings)")
            continue
        step(f"e2_tabnet_{r}", [py, os.path.join(fw, "stage2.py"), "--data-dir", args.data_dir, "--model", "tabnet",
                                "--resample", r, "--params", params, *seed_args, "--output-dir", e2_dir,
                                "--max-epochs", str(epochs), "--quiet"])
    step("e2_lgbm", [py, os.path.join(fw, "stage2.py"), "--data-dir", args.data_dir, "--model", "lgbm",
                     "--resample", "none", *seed_args, "--output-dir", e2_dir, "--quiet"])
    step("e2_choice", report[:2] + ["choose-e2"] + report[2:])

    # E3: two-stage with the chosen Stage 2 setup vs single-stage TabNet (same setup) vs the P0 reference
    with open(os.path.join(e2_dir, "choice.json")) as f:
        choice = json.load(f)
    resample, params = choice["resample"], choice["params"]
    step("e3_two_stage", [py, os.path.join(fw, "two_stage.py"), "run", "--data-dir", args.data_dir,
                          "--resample", resample, "--params", params, *seed_args, "--max-fpr", str(args.max_fpr),
                          "--max-epochs", str(epochs), "--output-dir", os.path.join(out, "e3", "two_stage")])
    step("e3_single_tabnet", [py, os.path.join(fw, "stage2.py"), "--data-dir", args.data_dir, "--model", "tabnet",
                              "--resample", resample, "--params", params, "--all-classes", *seed_args,
                              "--output-dir", os.path.join(out, "e3", "single_tabnet"), "--max-epochs", str(epochs),
                              "--quiet"])

    # E4: threshold sweep on the saved E3 probabilities
    step("e4_sweep", [py, os.path.join(fw, "threshold_sweep.py"), "--run-dir", os.path.join(out, "e3", "two_stage"),
                      "--data-dir", args.data_dir, "--output-dir", os.path.join(out, "e4")])

    # Choices, tables, figures
    step("e1_choice", report[:2] + ["choose-e1"] + report[2:])
    if p0:
        step("p0_choice", report[:2] + ["choose-p0"] + report[2:])
    step("tables", report[:2] + ["tables"] + report[2:])
    step("figures", report[:2] + ["figures"] + report[2:])
    print(f"\nDone. Tables: {os.path.join(out, 'report', 'tables.md')}")


if __name__ == "__main__":
    main()
