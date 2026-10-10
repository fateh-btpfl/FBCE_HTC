"""Load the shipped CatBoost model and predict the local heat transfer coefficient.

The model predicts log(Nu); this exponentiates and converts back to h.

    from fbce_htc import predict
    out = predict(df)            # df holds the columns listed in features.REQUIRED
    out.h                        # W m-2 K-1
    out.Nu                       # dimensionless
"""
import json
import os

import numpy as np
import pandas as pd

from .features import build_features, nusselt_to_h

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model", "catboost_htc.cbm")
CARD = os.path.join(HERE, "..", "model", "model_card.json")


class Predictor:
    """The trained model, loaded once and reused."""

    def __init__(self, path=MODEL):
        from catboost import CatBoostRegressor
        self.model = CatBoostRegressor()
        self.model.load_model(path)
        with open(CARD) as fh:
            self.card = json.load(fh)

    def __call__(self, d, check_range=True):
        X = build_features(d)
        Nu = np.exp(self.model.predict(X.to_numpy(float)))
        d = pd.DataFrame(d)
        out = pd.DataFrame(index=d.index)
        out["Nu"] = Nu
        out["h"] = nusselt_to_h(Nu, d.Dh.to_numpy(float), d.k_f.to_numpy(float))
        if check_range:
            out["in_range"] = self.in_range(d)
        return out

    def in_range(self, d):
        """True where every input lies inside the envelope the model was fitted on.

        A False does not mean the prediction is wrong, only that it is an
        extrapolation and the quoted accuracy does not apply to it. Gravity is the
        one to watch: the study behind this model found that a model trained in Earth
        gravity alone does not transfer to orbit, and the converse is also outside
        what was tested.
        """
        d = pd.DataFrame(d)
        a = self.card["applicability"]
        ok = np.ones(len(d), bool)
        for col, key, scale in [("G", "G_kg_m2_s", 1.0), ("q_w", "q_w_W_m2", 1.0),
                                ("xe", "xe", 1.0), ("P", "P_kPa", 1.0),
                                ("Dh", "Dh_mm", 1e3)]:
            lo, hi = a[key]
            v = d[col].to_numpy(float) * scale
            ok &= (v >= lo * 0.999) & (v <= hi * 1.001)
        ok &= np.isin(np.round(d.g.to_numpy(float), 6),
                      np.round(a["gravity_m_s2"], 6))
        return ok


_CACHED = None


def predict(d, check_range=True):
    """Convenience wrapper that keeps one Predictor alive across calls."""
    global _CACHED
    if _CACHED is None:
        _CACHED = Predictor()
    return _CACHED(d, check_range=check_range)
