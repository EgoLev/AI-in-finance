"""Command-line entry point for the pre-registered experiment ladder."""

import os

# Before torch is imported (via aif, after the environment check), so that the main process also
# runs single-threaded kernels.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import re
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import psutil

# The aif modules import numpy, pandas and torch. They are imported inside the functions, after
# check_environment(), so that a broken environment gets the guidance message, not an ImportError.

CHECKED_PACKAGES = ("numpy", "pandas", "torch")
FINAL_CONFIRMATION = "RUN FINAL TEST"  # the one-time final test needs --confirm with exactly this text
RECREATE = ("Recreate the environment from the repository root:\n"
            "  uv venv .venv --python 3.12 --seed --prompt aif   (or: py -3.12 -m venv .venv --prompt aif)\n"
            "  .venv\\Scripts\\python -m pip install -r requirements.txt "
            "--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple")


def _installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def _python_version():
    return tuple(sys.version_info[:3])


def check_environment(requirements=HERE / "requirements.txt", python=None, installed=None):
    """Raise unless Python is 3.12.x and numpy, pandas and torch match the pins in requirements.txt
    (torch compared without a local suffix such as +cpu)."""
    python = tuple(_python_version() if python is None else python)
    installed = installed or _installed
    text = Path(requirements).read_text(encoding="utf-8")
    pins = dict(re.findall(r"^\s*([A-Za-z0-9_.-]+)==([^\s;#]+)", text, re.M))
    problems = [] if python[:2] == (3, 12) else [f"python: expected 3.12.x, installed {'.'.join(map(str, python))}"]
    for name in CHECKED_PACKAGES:
        found = installed(name)
        if name not in pins or found.split("+")[0] != pins[name]:
            problems.append(f"{name}: expected {pins.get(name, 'a pin in requirements.txt')}, installed {found}")
    if problems:
        raise RuntimeError("The environment does not match requirements.txt:\n  " + "\n  ".join(problems)
                           + "\n" + RECREATE)


def _workers(raw, runtime):
    if raw == "auto":
        cpus = psutil.cpu_count(logical=True) or 1
        return max(1, min(cpus - 2, int(psutil.virtual_memory().available / (runtime["gb_per_worker"] * 1024**3))))
    workers = int(raw)
    if workers < 1:
        raise ValueError("--workers must be positive")
    return workers


def _status(p):
    from aif import ladder, tune
    rows = ladder.history()
    decisions = dict(zip(rows.step, rows.decision)) if len(rows) else {}
    print("Step  Fits done/needed  Selected config  Decision")
    for step in p["ladder"]["order"]:
        done, total = tune.fit_budget(step)
        path = ladder.directory(step) / "selection.json"
        selected = ladder.selection(step)["config"].get("config_id", "1/N") if path.exists() else "-"
        print(f"{step:4}  {done:5}/{total:<9} {selected:16} {decisions.get(step, '-')}")
    print("Current champion:", ladder.current_champion()[0] or "none")
    if len(decisions) < len(p["ladder"]["order"]):
        print("Pending fit budgets use the current champion, or the root model before its first decision.")


def _refused(exc, record):
    """A step refused before any tuning: the change cannot affect the champion's model class."""
    from aif import ladder
    print(f"{exc}")
    if record:
        row = ladder.record_not_applicable(exc.step, exc.reason)
        print(f"{exc.step} recorded as not applicable; the champion stays {row['champion_before']}.")
    return 0


def _run_step(args, p, step, workers):
    """A ladder step: search, evaluation and decision (runs under the process lock)."""
    from aif import evaluate, ladder, tune
    if not args.dry_run:
        decided = ladder.history()
        if len(decided) and (decided.step == step).any():
            # A decided step is never re-run or re-evaluated: report the recorded decision, write nothing.
            row = decided.loc[decided.step == step].iloc[0]
            if row["decision"] != "not applicable":
                ladder.selection(step)  # refuses a selection.json that differs from the decided one
            print(f"{step} already decided: {row['decision']} | {ladder.directory(step)}")
            return 0
        ladder.predecessor(step)
        order = p["ladder"]["order"]
        later = [s for s in order[order.index(step) + 1:] if len(decided) and s in decided.step.values]
        if later:  # refuse before any file of an already decided step is touched
            raise ladder.LadderError(f"{step} cannot be re-run after later decisions: {', '.join(later)}")
    out = ladder.directory(step, args.dry_run)
    previous = ladder.selection(step, args.dry_run) if (out / "selection.json").exists() else None
    selected = previous
    if previous is None or ladder.step_config(step)["kind"] in ("learn", "overlay"):
        selected = tune.run_step(step, workers=workers, dry_run=args.dry_run)
    changed = previous != selected
    if (changed and not args.dry_run) or not all((out / name).is_file() for name in evaluate.OUTPUTS):
        evaluate.evaluate_step(step, dry_run=args.dry_run, workers=workers)
    # The step is not decided yet here (a decided step returned above): decide it once.
    decision = "dry run" if args.dry_run else ladder.decide(step)["decision"]
    print(f"{step} {decision} | annual net CE {selected['score']:.6g} | "
          f"{selected['n_configs_step']} configurations | {out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", metavar="Lx|T")
    parser.add_argument("--workers", default="auto", metavar="N|auto")
    parser.add_argument("--protocol", choices=["v1", "v2"], default="v1")
    parser.add_argument("--all", action="store_true", help="v2 miniature whole-ladder dry run only")
    parser.add_argument("--robustness", action="store_true", help="v2 report-only development start-year refits")
    for flag in ("dry-run", "status", "estimate", "final", "resume-final", "rehearse", "print-runtime"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument("--confirm", metavar="TEXT", help='required by --final: --confirm "RUN FINAL TEST"')
    args = parser.parse_args(argv)
    os.environ["AIF_PROTOCOL"] = args.protocol
    os.environ.pop("AIF_DRY_CHAIN", None)
    if args.all:
        if args.protocol != "v2" or not args.dry_run or args.step or args.final or args.estimate:
            parser.error("--all requires --protocol v2 --dry-run, without --step, --final or --estimate")
        os.environ["AIF_DRY_CHAIN"] = "1"
    command = " ".join(["run.py", *(sys.argv[1:] if argv is None else argv)])
    try:
        check_environment()  # importlib.metadata only: nothing here imports torch
    except (RuntimeError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    from aif import final_test, ladder, manifest, runlock, tune
    try:
        tune.check_protocol_guard()
        p = ladder.protocol()
        step = args.step
        if args.final and step not in ("T", "T26"):
            parser.error("--final requires --step T or --step T26")
        if args.all:
            with runlock.hold(ladder.ROOT / ".run/run.lock", command):
                # Separate mini protocol: five outer folds, two draws, one seed, 3/8 updates.
                args.dry_run = False
                for dry_step in p["ladder"]["order"]:
                    try:
                        _run_step(args, p, dry_step, _workers(args.workers, p["runtime"]))
                    except ladder.NoOpStep as exc:
                        _refused(exc, record=True)
            return 0
        if args.robustness:
            if args.protocol != "v2" or any((step, args.final, args.dry_run, args.estimate)):
                parser.error("--robustness requires --protocol v2 without other actions")
            from aif.v2_reporting import champion_report
            with runlock.hold(ladder.ROOT / ".run/run.lock", command):
                manifest.gate()
                champion_report(_workers(args.workers, p["runtime"]))
            return 0
        if args.rehearse and (step != "T" or args.final or args.dry_run):
            parser.error("--rehearse requires --step T and is incompatible with --final and --dry-run")
        if args.resume_final and (step not in ("T", "T26") or not args.final or args.rehearse or args.dry_run):
            parser.error("--resume-final requires --step T --final and is incompatible with --rehearse and --dry-run")
        if args.print_runtime:
            print(json.dumps(p["runtime"]))
            return 0
        if args.status:
            _status(p)
            return 0
        if step not in [*p["ladder"]["order"], "T", *( ["T26"] if args.protocol == "v2" else [])]:
            parser.error("choose a ladder step with --step Lx or --step T")
        if step in ("T", "T26") and (not (args.final or args.rehearse) or args.dry_run):
            parser.error("--step T requires --final or --rehearse and cannot be a dry run")
        if args.confirm is not None and not args.final:
            parser.error("--confirm applies only to --final")
        workers = _workers(args.workers, p["runtime"])
        if args.protocol == "v2" and step in ("T", "T26"):
            from aif import final_v2
            if args.rehearse or args.estimate:
                parser.error("v2 final evaluation supports --final only; ladder estimates use development data")
            with runlock.hold(ladder.ROOT / ".run/run.lock", command):
                rows = final_v2.run(step, confirm=args.confirm, resume=args.resume_final, workers=workers)
            print(json.dumps(rows, indent=2))
            return 0
        if args.estimate:
            estimated = tune.estimate(step, workers, dry_run=args.dry_run, rehearse=args.rehearse,
                                      resume_final=args.resume_final)
            wall = estimated["estimated_wall_seconds"]
            print(f"Fits remaining: {estimated['fits_remaining']} "
                  f"(selection/final: {estimated['selection_fits_remaining']}, "
                  f"report refits: {estimated['evaluation_refits']})\nSeconds per fit: {estimated['seconds_per_fit']:.3f}")
            print(f"Estimated wall time: {wall / 60:.2f} min ({workers} workers)")
            if estimated.get("stand_in"):
                print("Earlier steps are undecided: the estimate assumes every earlier step was kept with its first draw.")
            print(tune.shrinkage_table(p).to_string(index=False))
            return 10 if wall > p["runtime"]["confirm_above_seconds"] else 0
        if args.final and args.confirm != FINAL_CONFIRMATION:
            parser.error(f'the one-time final test needs the explicit argument --confirm "{FINAL_CONFIRMATION}"')
        real = not (args.dry_run or args.rehearse)
        if real:  # fail fast; checked again with the manifest under the lock
            manifest.require_clean()
        # Every invocation that writes results holds .run/run.lock; --status/--estimate/--print-runtime do not.
        with runlock.hold(ladder.ROOT / ".run/run.lock", command):
            if real:
                # Real runs are bound to committed code and to results/manifest.json (written on the first one).
                manifest.gate()
            if step == "T":
                for row in final_test.run_final(final=args.final, rehearse=args.rehearse, workers=workers,
                                                resume=args.resume_final):
                    print(f"{row['policy']}: annual net CE {row['annual_ce']:.6g}")
                return 0
            try:
                return _run_step(args, p, step, workers)
            except ladder.NoOpStep as exc:
                return _refused(exc, record=not args.dry_run)
    except ladder.NoOpStep as exc:
        return _refused(exc, record=False)  # --estimate only reports
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
