# Writing a model for the HKJC predictor

This guide is self-contained: you can write a model from it without seeing the rest of the system.
The data sample is in `data/sample.csv.gz`; `evaluate.py` tests your model the way the platform does.

## 1. What you are building

Hong Kong Jockey Club (HKJC) races have 6–14 horses (about 12.5 on average). Your model looks at
every horse in a race and gives each one a **score: higher means more likely to win**. Only the
differences between horses in the same race matter.

The platform does everything else:

1. **Turns scores into win chances within each race** using a softmax:
   `chance_i = exp(score_i) / Σ exp(score_j)` over the horses in that race. So a score behaves
   like a log-strength. Log-odds from a classifier are a good scale.
2. **Blends them with the live betting odds.** It learns two weights on recent races: one for your
   score, one for the market's log-probability. Your model doesn't need to know the odds; it only
   has to add information the market lacks.
3. **Simulates the race** to get place (top-3) chances, prices bets, and paper-trades them in a
   strategy.
4. **Scores your model walk-forward** on past races it never saw (section 6). An admin approves it
   for live use.

You write **one Python file** defining **one class, `Model`**.

## 2. The contract

```python
class Model:
    def fit(self, train):      # train: pandas DataFrame of past runs, with results
        ...

    def predict(self, df):     # df: pandas DataFrame of runs to score, without results
        return scores          # 1-D array-like of floats, one per row of df, same order
```

- A **fresh `Model()`** is created for every training run. Keep anything you need on `self`
  between `fit` and `predict`.
- `predict` gets **whole races**: every runner of each race in `df` is present, so you can compare
  horses within a race (group by `race_key`).
- Return **finite floats**. No NaN or infinity, and not the same value for every horse.
- `fit` may receive races from 2008 to the present (up to ~200,000 runs) in the model check, or
  the last 4 years (~45,000 runs) for live use. Keep `fit` and `predict` fast: well under a few
  minutes on 200,000 rows.
- Be deterministic (fix random seeds), so the same data gives the same scores.

## 3. The data

One row = one horse in one race. `train` has every column below plus the results. `df` (for
`predict`) has the same columns **without** `won` and `place`. Neither ever contains the race's own
betting odds or finishing details.

All features were computed **only from races on earlier days**. Using any column is safe, with no
look-ahead.

### Identifiers and race context

| Column | Meaning |
|---|---|
| `race_key` | Unique race id, e.g. `2026-10-04_ST_01`. Group by this to compare horses within a race. |
| `date` | Race date `YYYY-MM-DD` (string). Training rows are always earlier than prediction rows. |
| `race_no` | Race number on the day (1–11). |
| `horse_no` | Saddle-cloth number within the race (1–14). |
| `venue` | `ST` (Sha Tin) or `HV` (Happy Valley; tighter track, night racing). |
| `surface` | `TURF` or `AWT` (all-weather track, Sha Tin only). |
| `distance` | Race distance in metres (1000–2400). |
| `class` | Race class: 1 (best) to 5; 0 = Group/Griffin races; occasionally missing. |
| `going` | Track condition, e.g. `GOOD`, `GOOD TO FIRM`, `YIELDING`, `SOFT`, `WET SLOW` (AWT). |
| `course` | Rail/course configuration text, e.g. `TURF - "A" Course`. |
| `field_size` | Number of runners in the race. |
| `draw` | Starting gate (barrier); 1 = inside. Matters more at Happy Valley and over short trips. |
| `act_wt` | Weight carried in lb (about 113–135; handicaps give better horses more weight). |
| `horse_wt` | The horse's declared body weight in lb. |
| `rating`, `sex`, `days_since`, `gear` | From race cards. **Usually missing in historical rows** (they're only on cards), so don't rely on them. |
| `horse_id`, `jockey_id`, `trainer_id` | Stable ids, if you want to build your own statistics from `train`. |

### Pre-race features (numbers; computed from earlier race days)

Shrunk rates are pulled towards a prior when there's little history, so new horses aren't extreme.
The prior is about 1/12 for win rates and 3/12 for top-3 rates. "Finish percentile" means
0 = won, 1 = last.

| Column | Meaning (typical range) |
|---|---|
| `h_runs` | log(1 + previous runs) (0–3.1) |
| `h_win_s` / `h_top3_s` | Shrunk career win / top-3 rate (0.01–0.7 / 0.04–0.8) |
| `h_fin` | Shrunk mean finish percentile over the career (lower = better) |
| `h_last3_fin` / `h_last_fin` | Mean of the last 3 / the last finish percentile (0.5 if none) |
| `h_cd_top3_s` | Shrunk top-3 rate at this venue + surface + distance (course-and-distance record) |
| `h_dist_fin` | Shrunk mean finish percentile at distances within 200 m of today's |
| `h_days` | log(1 + days since the last run) |
| `h_first` | 1 if this is the horse's first run in the data, else 0 |
| `h_wt_change` | Body weight change since the last run, lb |
| `class_change` | Today's class number minus last run's (positive = dropping to an easier class) |
| `j_win_s` / `j_vs_win_s` / `j_recent` | Jockey shrunk win rate: overall / at this venue + surface / last 60 rides |
| `t_win_s` / `t_recent` | Trainer shrunk win rate: overall / last 60 runners |
| `jt_win_s` | Shrunk win rate of this jockey–trainer pairing |
| `draw_win_s` | Shrunk win rate of this gate at this venue + surface + distance |
| `draw_rel` | Gate position within the field: 0 = inside, 1 = outside |
| `wt_rel` | Weight carried minus the race average, lb |
| `h_speed_last` / `h_speed_avg` / `h_speed_best` | Seconds per km faster (+) or slower (−) than the course's typical winning time: last run / mean of last 4 / best of last 6 (prior −0.5) |
| `h_margin_avg` | Mean beaten margin in lengths over the last 3 runs (lower = better; prior 5) |
| `h_mkt_last` / `h_mkt_avg3` | The betting market's opinion of the horse in its previous run / last 3 runs: log of its final-odds win probability (normalised within that race). Strong signal; past races' final odds are public. |
| `h_beat_odds` | Last run: (odds rank − finishing position) / 14. Positive = ran better than its odds suggested. |
| `h_beaten_fav` | 1 if it was one of the two favourites last time and finished outside the top 3 |
| `dist_change` | (Today's distance − last run's) / 400 |
| `first_up` / `second_up` | First / second run back after a break of 60+ days |
| `gear_change`, `rating_rel`, `age` | Card-based; **constant in historical rows today**, so a model trained on history learns nothing from them |

### Labels (training rows only)

| Column | Meaning |
|---|---|
| `won` | 1 if the horse won (about 8% of rows), else 0. Dead heats can give a race two winners. |
| `place` | Finishing position (1 = won). Missing for non-finishers. |

Missing values occur (`NaN`). Handle them, for example `fillna(median)`. `data/sample.csv.gz`
has exactly these columns.

## 4. Where it runs (rules)

Your file runs in an isolated sandbox:

- **Python 3.12** with **numpy, pandas (3.x), scipy, scikit-learn**. Nothing else is installed;
  you can't install packages.
- **No network, no files.** You only get the DataFrames passed to `fit` and `predict`. You can't
  read or write anything else.
- **Limits:** about 800 MB of memory and 20 minutes per run. A run is killed if it goes over, so
  avoid copying the full training table many times or building huge matrices.
- **Pure computation only.** No subprocesses, threads beyond what numpy/scikit-learn use
  internally, or `print`-based debugging (output isn't shown).

An admin reads your code before approving it. Clear, commented code gets approved faster.

## 5. Tips that matter

- **Think within the race.** A horse's chance depends on its rivals, so features relative to the
  race help: `x - x.groupby(df["race_key"]).transform("mean")` or within-race ranks.
- **Output log-odds or log-strengths.** For a classifier, return `log(p / (1 - p))`, not `p`.
  The softmax needs differences on a log scale.
- **Regularise.** Only ~8% of rows are winners. Overfitting looks great in training and fails
  walk-forward.
- **Don't fight the market. Complement it.** The live odds are already very good; they're blended
  in for you. Signals the market under-weights (recent speed, draw at Happy Valley, class drops,
  horses that ran better than their odds) are where gains come from.
- **Handle the first runs.** New horses have prior values (`h_first == 1`). Treat them sensibly.
- **Keep it fast and simple first.** A small, well-regularised model usually beats a big one here.

## 6. How it's judged

The model check trains your model only on races before each month and scores that month. It
repeats this for the last two years (~1,700 races). The main measure is the **winner log-loss
after blending with the odds**: the average of −log(predicted chance of the actual winner). Lower
is better, and differences of 0.005 are meaningful.

Reference points (Sep 2024 – Oct 2026, 1,779 races):

| Model | Blended with odds | Form only (no odds) |
|---|---|---|
| Market odds alone | 2.026 | — |
| **Current model** (the bar to beat) | **2.018** | 2.224 |
| Built-in candidates | 2.019–2.020 | 2.204–2.238 |

A model is considered **proven** when the bootstrap "chance it's really better than the current
model" reaches **90%**. It then deserves a live trial as its own strategy. The form-only score is
useful while developing, but the blended score decides.

## 7. Workflow

1. Set up: Python 3.12 with `pip install -r requirements.txt`.
2. Start from `examples/template.py`, `examples/form_points.py` (hand-weighted, no training) or
   `examples/logistic.py` (scikit-learn). Write `my_model.py` following section 2.
3. Test it: `python evaluate.py my_model.py`. This checks the contract (right length, finite,
   not constant, reproducible). It then runs a walk-forward test on the last 6 months of
   `data/sample.csv.gz`, training on earlier months only, and compares your model with the examples.
4. When it beats the examples, submit it:
   - with a dashboard login: **Models** tab → **Upload a model**;
   - otherwise, send the `.py` file to an admin.

   It's checked automatically, then an admin reviews the code and approves or rejects it, with a
   note. Approved models join the weekly model check against the current model, and can be trialled
   live as their own strategy.

`evaluate.py` scores the form-only chances, because the sample has no betting odds. The platform
also blends your scores with the live odds (section 1). Beating the examples here is the first bar;
the platform's model check is the real test.

### Offline check without evaluate.py

The same idea in a few lines, if you'd rather run it yourself:

```python
import importlib.util
import numpy as np
import pandas as pd

data = pd.read_csv("data/sample.csv.gz", low_memory=False)
spec = importlib.util.spec_from_file_location("m", "my_model.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

dates = sorted(data["date"].unique())
cut = dates[int(len(dates) * 0.75)]                      # train on the first 75% of days
train, test = data[data["date"] < cut], data[data["date"] >= cut]
model = mod.Model()
model.fit(train.copy())
scores = np.asarray(model.predict(test.drop(columns=["won", "place"]).copy()), float)
assert len(scores) == len(test) and np.isfinite(scores).all()

s = pd.Series(scores, index=test.index)
p = np.exp(s - s.groupby(test["race_key"]).transform("max"))
p = p / p.groupby(test["race_key"]).transform("sum")
print("form-only winner log-loss:", -np.log(p[test["won"] == 1].clip(1e-9)).mean(), "(lower is better)")
```

## 8. Minimal template

```python
"""One line on what this model does and why it might beat the current one."""
import numpy as np


class Model:
    FEATURES = ["h_win_s", "h_last3_fin", "h_speed_avg", "j_win_s", "h_mkt_avg3"]

    def fit(self, train):
        x = train[self.FEATURES].astype(float)
        self.median = x.median()
        # ... learn something from x and train["won"] ...

    def predict(self, df):
        x = df[self.FEATURES].astype(float).fillna(self.median)
        return x["h_win_s"].to_numpy() * 4 - x["h_last3_fin"].to_numpy() * 2   # replace with your model
```

## 9. Checklist before uploading

- [ ] One file defining `class Model` with `fit(train)` and `predict(df)`.
- [ ] `predict` returns one finite float per row, in the same order as `df`.
- [ ] Uses only numpy, pandas, scipy and scikit-learn; no network or file access.
- [ ] Missing values handled; works for first-time runners.
- [ ] Fast enough for ~200,000 training rows.
- [ ] `python evaluate.py my_model.py` passes the contract and beats the examples.
- [ ] A docstring says what the model does, for the admin reviewing it.
