"""Train from the terminal, record every run in MLflow and save one model for the API.

python -m mlops_lab.train_custom classification data/vehicle.csv --target "Vehicle"
"""

import argparse
import sys
from pathlib import Path

from . import TASKS
from .data import DataError, load_table, usable_features
from .tracking import URI, log_run
from .training import MODELS, SELECT_BY, Settings, save_bundle, train


def candidates(task, args):
    """The runs to try: every model, or only the one that was asked for."""
    if task == "clustering":
        ks = [args.k] if args.k else [2, 3, 4, 5, 6]
        return [Settings("kmeans", k=k, scale=not args.no_scale) for k in ks]
    out = []
    for model in [args.model] if args.model else MODELS[task]:
        cs = [args.C] if args.C else ([1.0, 10.0, 100.0] if model == "svm" else [1.0])
        out += [Settings(model, C=c, scale=not args.no_scale) for c in cs]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mlops_lab.train_custom")
    p.add_argument("task", choices=TASKS)
    p.add_argument("data")
    p.add_argument("--target", help="column to predict (not used for clustering)")
    p.add_argument("--drop", nargs="*", default=[], help="columns to leave out")
    p.add_argument("--model", help="train only this model")
    p.add_argument("--C", type=float, help="use only this C (svm, logistic, ridge)")
    p.add_argument("--k", type=int, help="use only this number of clusters")
    p.add_argument("--no-scale", action="store_true", help="skip standard scaling")
    p.add_argument("--tracking-uri", default=URI)
    p.add_argument("--model-dir")
    args = p.parse_args(argv)
    if args.task != "clustering" and not args.target:
        p.error("--target is required for regression and classification")
    if args.model and args.model not in MODELS[args.task]:
        p.error(f"--model must be one of {', '.join(MODELS[args.task])}")

    try:
        df = load_table(args.data)
        features = [c for c in usable_features(df, args.target) if c not in args.drop]
        bundles = []
        for s in candidates(args.task, args):
            bundle, _ = train(df, args.task, s, args.target, features, dataset=Path(args.data).name)
            log_run(bundle, args.tracking_uri)
            bundles.append(bundle)
            setting = f"k={s.k}" if args.task == "clustering" else f"C={s.C:g}"
            shown = "  ".join(
                f"{k}={v:.3f}" for k, v in bundle["metrics"].items() if "baseline" not in k
            )
            print(f"{s.model:<14}{setting:<7}{shown}")
    except (DataError, FileNotFoundError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    metric, higher = SELECT_BY[args.task]
    best = (max if higher else min)(bundles, key=lambda b: b["metrics"][metric])
    baseline = {k: v for k, v in best["metrics"].items() if "baseline" in k}
    if baseline:
        print("baseline             " + "  ".join(f"{k[9:]}={v:.3f}" for k, v in baseline.items()))
    path = save_bundle(best, args.model_dir)
    s = best["settings"]
    setting = f"k={s['k']}" if args.task == "clustering" else f"C={s['C']:g}"
    print(
        f"Saved {best['model_name']} ({setting}), best {metric}, to {path.parent.name}/{path.name}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
