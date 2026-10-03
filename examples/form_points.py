"""Example 1: a hand-weighted form score. No training, only pandas/numpy.

Higher score = more likely to win. The platform turns scores into win chances within each race,
so only the differences between runners in the same race matter.
"""
import numpy as np


class Model:
    WEIGHTS = {
        "h_win_s": 4.0,        # shrunk career win rate
        "h_last3_fin": -2.0,   # recent finishing percentile (0 = won, 1 = last), lower is better
        "j_win_s": 3.0,        # jockey win rate
        "h_speed_avg": 0.3,    # recent speed vs course standard
        "h_mkt_avg3": 0.5,     # the market's opinion of the horse in its last 3 runs
    }

    def fit(self, train):
        pass                   # nothing to learn

    def predict(self, df):
        score = np.zeros(len(df))
        for col, w in self.WEIGHTS.items():
            score += w * df[col].fillna(df[col].median()).to_numpy(float)
        return score
