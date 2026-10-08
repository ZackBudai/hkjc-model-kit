"""hkjc-bench: compare your model with the HKJC predictor's best model (Model C) on exactly the same races,
without either side sharing model code.

    from hkjc_bench import Client
    c = Client("hkjc_...")                 # or set HKJC_API_KEY; make a key in the dashboard's Profile tab
    c.status()                             # what the benchmark covers
    races = c.races(since="2024-09-01")    # the races you can be scored on
    report = c.score(preds, basis="form")  # preds: DataFrame with race_key, horse_no, p_win
    print(report.summary())

basis="form" compares with the models' form-only chances (right for a model that doesn't use the betting odds,
like the kit's examples); basis="blended" with their final chances, which include the odds. Give chances for
every runner in a race; races with missing runners are skipped. Your predictions are scored in memory on the
server and not stored.
"""
import json
import os
import urllib.error
import urllib.request

import pandas as pd

__version__ = "0.2.0"
DEFAULT_URL = "https://hashedcookies.com/api/v1"


class APIError(RuntimeError):
    pass


class Report(dict):
    """The server's comparison, with helpers."""

    def by_season(self) -> pd.DataFrame:
        return pd.DataFrame(self.get("by_season", []))

    def summary(self) -> str:
        if not self.get("races"):
            return f"No complete benchmark races in the upload (skipped: {self.get('skipped')})."
        ll = self["logloss"]
        better = self["chance_better_than_model_c"]
        verdict = ("better than Model C" if self["vs_model_c"] < 0 and better >= 0.9 else
                   "possibly better than Model C (not proven)" if self["vs_model_c"] < 0 else "not better than Model C")
        sk = self.get("skill") or {}

        def line(k):
            return f"{ll[k]:.4f}" + (f"   skill {sk[k]:6.1f}" if sk.get(k) is not None else "")

        return (f"{self['races']:,} races ({self['basis']} chances). Log-loss on the winner (lower is better) and "
                f"skill (0 = equal chances for every runner, 100 = always certain of the winner):\n"
                f"  yours          {line('yours')}\n  Model C        {line('model_c')}\n"
                f"  current model  {line('current')}\n  market         {line('market')}  (final odds)\n"
                f"Yours vs Model C: {self['vs_model_c']:+.4f} -> {verdict} "
                f"({better:.0%} chance it's really better; treat under 90% as not proven).")


class Client:
    def __init__(self, api_key: str | None = None, url: str | None = None, timeout: float = 300):
        self.key = api_key or os.environ.get("HKJC_API_KEY")
        if not self.key:
            raise APIError("No API key: pass Client(key) or set HKJC_API_KEY (create one in the dashboard's Profile tab).")
        self.url = (url or os.environ.get("HKJC_API_URL") or DEFAULT_URL).rstrip("/")
        self.timeout = timeout

    def _call(self, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                                              "User-Agent": f"hkjc-bench/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error", e.reason)
            except Exception:
                msg = e.reason
            raise APIError(f"{e.code}: {msg}") from None

    def status(self) -> dict:
        return self._call("/status")

    def races(self, since: str | None = None, until: str | None = None) -> pd.DataFrame:
        q = "&".join(f"{k}={v}" for k, v in (("since", since), ("until", until)) if v)
        return pd.DataFrame(self._call("/races" + (f"?{q}" if q else ""))["races"])

    def score(self, predictions: pd.DataFrame, basis: str = "form") -> Report:
        """predictions: race_key, horse_no and p_win (or a score column you pass as p_win) for every runner."""
        cols = {"race_key", "horse_no", "p_win"}
        missing = cols - set(predictions.columns)
        if missing:
            raise ValueError(f"predictions need columns {sorted(cols)}; missing {sorted(missing)}")
        rows = predictions[list(cols)].astype({"race_key": str}).to_dict("records")
        return Report(self._call("/score", {"basis": basis, "predictions": rows}))

    def predictions(self, race_keys: list[str]) -> pd.DataFrame:
        """Model C's out-of-sample win chances (only for keys an admin has allowed; at most 200 races a call)."""
        out = []
        for i in range(0, len(race_keys), 200):
            out += self._call("/predictions?race_keys=" + ",".join(race_keys[i:i + 200]))["predictions"]
        return pd.DataFrame(out)
