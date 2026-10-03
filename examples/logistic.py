"""Example 2: logistic regression (scikit-learn) on features made relative to each race.

Win probability depends on how a horse compares with the others in the same race, so each feature
is also expressed as its difference from the race average before fitting.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["h_win_s", "h_top3_s", "h_last3_fin", "h_speed_avg", "h_speed_best", "j_win_s", "t_recent",
            "draw_win_s", "wt_rel", "h_mkt_last", "h_mkt_avg3", "h_beat_odds", "first_up", "rating_rel"]


def _matrix(df):
    x = df[FEATURES].astype(float)
    x = x.fillna(x.median()).fillna(0)
    rel = x - x.groupby(df["race_key"]).transform("mean")
    return np.hstack([x.to_numpy(), rel.to_numpy()])


class Model:
    def fit(self, train):
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
        self.clf.fit(_matrix(train), train["won"])

    def predict(self, df):
        p = np.clip(self.clf.predict_proba(_matrix(df))[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))   # log-odds: a good score scale for the softmax
