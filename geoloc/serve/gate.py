"""The shipped confidence gate: a scikit-learn model saved with joblib plus a JSON sidecar, and the answer rule.

    gate = ServeGate.load("models/gate.joblib")
    P, E, p_pos, answer = gate.decide(signals_frame, scoring, decide_cfg)

The pickle is only valid for the scikit-learn version that wrote it: the sidecar records it and load() refuses a different
major.minor (the image pins the version; scripts/fit_serve_gate.py fits with that version).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.confidence.features import feature_frame
from geoloc.decide.decide import decide
from geoloc.verify import budget


class ServeGate:
    def __init__(self, model, groups: list[str], meta: dict):
        self.model, self.groups, self.meta = model, list(groups), meta

    @staticmethod
    def load(path) -> "ServeGate":
        import joblib
        import sklearn
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        have, want = sklearn.__version__.split(".")[:2], str(meta["scikit_learn"]).split(".")[:2]
        if have != want:
            raise RuntimeError(f"{path.name} was fitted with scikit-learn {meta['scikit_learn']}, this image has {sklearn.__version__}: "
                               "refit it with scripts/fit_serve_gate.py in the image's environment")
        d = joblib.load(path)
        return ServeGate(d["model"], meta["groups"], meta)

    def probabilities(self, signals: pd.DataFrame) -> np.ndarray:
        """(N, n_bands) error-band probabilities for rows of coarse + verify signals (+ sigma_m)."""
        with budget.stage("gate_feat"):                   # stages: parts of the serve "gate" stage (no-ops outside the serve path)
            X = feature_frame(signals, self.groups).reindex(columns=self.model.features)
        with budget.stage("gate_pred"):
            return self.model.predict_proba(X)

    def decide(self, signals: pd.DataFrame, scoring: dict, dcfg: dict):
        """(P, expected_score, p_positive, answer) arrays; answer iff E[points] > decide.min_expected_score."""
        P = self.probabilities(signals)
        with budget.stage("gate_rule"):
            d = decide(P, None, dcfg, scoring)
        return P, d.expected_score.to_numpy(float), d.p_positive.to_numpy(float), d.answer.to_numpy(bool)
