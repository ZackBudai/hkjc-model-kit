# hkjc-bench

Compare your Hong Kong Jockey Club race model with the [HKJC predictor](https://hashedcookies.com)'s best model
(Model C), the current model and the betting market, on exactly the same races, without anyone's model code
changing hands.

You need an account on the predictor and an API key (dashboard → Profile → Model test API).

```python
from hkjc_bench import Client

c = Client("hkjc_...")                  # or set HKJC_API_KEY
c.status()                              # what the benchmark covers
races = c.races(since="2024-09-01")     # races you can be scored on
report = c.score(preds, basis="form")   # preds: DataFrame of race_key, horse_no, p_win for every runner
print(report.summary())
report.by_season()
```

- **basis="form"** compares with the models' form-only chances (for a model that doesn't use the odds);
  **"blended"** with their final chances, which include the odds.
- Each model also gets a **skill score from 0 to 100**: 0 = giving every runner the same chance (knowing nothing),
  100 = always certain of the winner (which would beat the market in every race). The final betting odds score
  about 19. Compare form-only models with `basis="form"`: for "blended" the platform's models include the final
  odds, so they score about the market's level.
- The benchmark is every race since 2010, each predicted by a version of the model trained only on earlier races;
  scores are log-loss on the winner (lower is better), with the chance your model is really better.
- Your predictions are scored in memory on the server and not stored.
- `c.predictions(race_keys)` returns Model C's own chances only if an admin has allowed it for your key.

Requires Python 3.10+ and pandas.
