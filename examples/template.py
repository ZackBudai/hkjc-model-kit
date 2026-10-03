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
