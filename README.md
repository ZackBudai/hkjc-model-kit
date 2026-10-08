# HKJC model kit

Everything you need to build a horse-racing prediction model for the HKJC predictor, without
access to the main system.

Your model is a single Python file. It looks at every horse in a Hong Kong Jockey Club race and
scores how likely each one is to win. The platform turns those scores into win chances, blends
them with the live betting odds, and tests them on races the model has never seen. If your model
beats the current one, it can be trialled live.

## Quick start

```
pip install -r requirements.txt
python evaluate.py examples/logistic.py      # see how the examples score
cp examples/template.py my_model.py          # start your own
python evaluate.py my_model.py               # check it and compare with the examples
```

## Compare with the platform's best model (model test API)

Score your model against **Model C** (the platform's best model), the current model and the market on exactly the
same races, without anyone's model code changing hands. Create an API key in the dashboard's **Profile** tab, then:

```
pip install .                                   # installs hkjc_bench (only needs pandas)
set HKJC_API_KEY=hkjc_...                       # (export on macOS/Linux)
python evaluate.py my_model.py --compare        # walk-forward test, then the comparison
```

or from Python:

```python
from hkjc_bench import Client
c = Client()                                     # reads HKJC_API_KEY
report = c.score(preds, basis="form")            # preds: race_key, horse_no, p_win for every runner
print(report.summary()); report.by_season()
```

`basis="form"` compares with the models' form-only chances (right for models like these examples, which don't use
the odds); `basis="blended"` with their final chances, which include the odds. The benchmark is every race since
2010, each predicted by a version of the model trained only on earlier races. Your predictions are scored in memory
and not stored. Model C's own predictions (`c.predictions(...)`) are only available if an admin allows it for your key.

## What's here

| Path | What it is |
|---|---|
| [`WRITING_A_MODEL.md`](WRITING_A_MODEL.md) | **Start here.** The task, the exact `Model` contract, a dictionary of every data column, the rules your code runs under, tips, the score to beat, and a checklist. |
| `data/sample.csv.gz` | Real data in exactly the format your model receives: the most recent 1,000 races (Jun 2025 – Oct 2026), about 12,500 runs, with results for testing. |
| `evaluate.py` | Checks your model follows the rules, then runs a walk-forward test (train on earlier months, score the next) and compares it with the examples; `--compare` also scores it against Model C via the API. |
| `hkjc_bench/` | The model test API client (`pip install .`). |
| `examples/template.py` | Minimal starting point. |
| `examples/form_points.py` | Hand-weighted score, no training. |
| `examples/logistic.py` | scikit-learn logistic regression on features relative to each race. |

## The short version of the contract

```python
class Model:
    def fit(self, train):      # pandas DataFrame of past runs, including won/place
        ...

    def predict(self, df):     # same columns without won/place; whole races at a time
        return scores          # one float per row; higher = more likely to win
```

Only numpy, pandas, scipy and scikit-learn are available. There's no network or file access, and
memory and time are limited. See the guide for details.

## Submitting

When `evaluate.py` shows your model beating the examples:
- if you have a dashboard login, upload it on the **Models** tab;
- otherwise, send the `.py` file to an admin.

An admin reviews the code before it's approved.

The data comes from public HKJC race results and is provided for building models for this project
only; please don't redistribute it.
