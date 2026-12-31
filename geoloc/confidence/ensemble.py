"""Average of several ConfidenceModel fits (different row orders): predict_proba = mean of the members'. Drop-in for ServeGate (needs .features)."""
import numpy as np


class EnsembleConfidence:
    def __init__(self, models):
        self.models = list(models)
        self.features = list(self.models[0].features)
        assert all(m.features == self.features for m in self.models)
        self.n_bands = self.models[0].n_bands

    def predict_proba(self, X):
        X = X.reindex(columns=self.features)
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)
