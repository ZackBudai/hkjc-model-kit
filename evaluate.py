"""Check a model file and score it the way the platform does (walk-forward), using data/sample.csv.gz.

    python evaluate.py my_model.py                 # your model vs the two examples
    python evaluate.py my_model.py --months 3      # quicker: fewer test months

For each of the last N months in the sample, every model is trained only on earlier races and then
scores that month's races. The score is the winner log-loss of the form-only chances (softmax of
your scores within each race): lower is better. The platform additionally blends your scores with
the live odds, which this sample doesn't contain, so beat the examples here first.
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXAMPLES = {"form_points (example)": HERE / "examples" / "form_points.py",
            "logistic (example)": HERE / "examples" / "logistic.py"}


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "Model"):
        sys.exit(f"{path} doesn't define a class named Model.")
    return module.Model


def chances(scores: pd.Series, race: pd.Series) -> pd.Series:
    e = np.exp(scores - scores.groupby(race).transform("max"))
    return e / e.groupby(race).transform("sum")


def check_contract(Model, data: pd.DataFrame) -> list[str]:
    """The rules from WRITING_A_MODEL.md section 2, on a small slice of the data."""
    problems = []
    dates = sorted(data["date"].unique())
    train = data[data["date"].isin(dates[:60])]
    test = data[data["date"].isin(dates[60:70])].drop(columns=["won", "place"])
    try:
        m = Model()
        m.fit(train.copy())
        a = np.asarray(m.predict(test.copy()), dtype=float).reshape(-1)
        m2 = Model()
        m2.fit(train.copy())
        b = np.asarray(m2.predict(test.copy()), dtype=float).reshape(-1)
    except Exception as e:
        return [f"fit/predict raised {type(e).__name__}: {e}"]
    if len(a) != len(test):
        problems.append(f"predict returned {len(a)} scores for {len(test)} rows")
    elif not np.isfinite(a).all():
        problems.append("predict returned NaN or infinite scores")
    elif np.unique(a).size < 2:
        problems.append("predict gives every runner the same score")
    elif not np.allclose(a, b):
        problems.append("two fresh models trained on the same data gave different scores (fix random seeds)")
    return problems


def walk_forward(Model, data: pd.DataFrame, months: int, keep: list | None = None) -> tuple[float, float, float]:
    """Mean winner log-loss over the last `months` months, top-pick win rate, seconds taken. `keep` collects the
    out-of-sample chances (race_key, horse_no, p_win) for --compare."""
    period = pd.to_datetime(data["date"]).dt.to_period("M")
    test_months = sorted(period.unique())[-months:]
    losses, tops, t0 = [], [], time.time()
    for month in test_months:
        train = data[period < month]
        test = data[period == month]
        m = Model()
        m.fit(train.copy())
        s = pd.Series(np.asarray(m.predict(test.drop(columns=["won", "place"]).copy()), float), index=test.index)
        p = chances(s, test["race_key"])
        if keep is not None:
            keep.append(pd.DataFrame({"race_key": test["race_key"], "horse_no": test["horse_no"], "p_win": p}))
        winners = test["won"] == 1
        losses.append(-np.log(p[winners].clip(1e-9)))
        top = s.groupby(test["race_key"]).idxmax()
        tops.append(test.loc[top, "won"].to_numpy())
    return float(pd.concat(losses).mean()), float(np.concatenate(tops).mean()), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="your model file (omit to score only the examples)")
    ap.add_argument("--months", type=int, default=6, help="test months (default 6)")
    ap.add_argument("--data", default=str(HERE / "data" / "sample.csv.gz"))
    ap.add_argument("--compare", action="store_true",
                    help="also score your model against Model C on the same races via the model test API "
                         "(needs HKJC_API_KEY; see hkjc_bench)")
    args = ap.parse_args()

    data = pd.read_csv(args.data, low_memory=False)
    print(f"Data: {len(data):,} runs in {data['race_key'].nunique():,} races, {data['date'].min()} to "
          f"{data['date'].max()}. Testing on the last {args.months} months.\n")
    models = dict(EXAMPLES)
    if args.model and Path(args.model).resolve() not in {p.resolve() for p in EXAMPLES.values()}:
        models = {f"{Path(args.model).name} (yours)": Path(args.model), **models}

    rows, yours = [], []
    for name, path in models.items():
        Model = load(path)
        problems = check_contract(Model, data)
        if problems:
            print(f"{name}: FAILS the contract:\n  - " + "\n  - ".join(problems))
            continue
        loss, top, secs = walk_forward(Model, data, args.months, keep=yours if name.endswith("(yours)") else None)
        rows.append((name, loss, top, secs))
        print(f"{name:40s} log-loss {loss:.4f}   top pick won {top:5.1%}   {secs:5.1f}s")

    if args.model and len(rows) > 1 and rows[0][0].endswith("(yours)"):
        best_example = min(r[1] for r in rows[1:])
        diff = rows[0][1] - best_example
        verdict = "better than" if diff < 0 else "not yet better than"
        print(f"\nYour model is {verdict} the best example by {abs(diff):.4f} "
              f"(differences of 0.005+ are meaningful). Lower is better.")
        if diff < 0:
            print("Next: upload it on the dashboard (Models tab -> Upload a model), or send the file to an admin.")

    if args.compare:
        if not yours:
            print("\n--compare needs your model file (and it must pass the contract).")
            return
        from hkjc_bench import APIError, Client
        try:
            report = Client().score(pd.concat(yours), basis="form")
            print("\nAgainst the platform's models on the same races (form-only chances, via the model test API):")
            print(report.summary())
        except APIError as e:
            print(f"\n--compare failed: {e}")


if __name__ == "__main__":
    main()
