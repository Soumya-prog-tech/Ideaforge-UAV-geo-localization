"""Confidence estimation (online step 5).

Assembles coarse, verification and context signals into a feature table (features.py) and
predicts calibrated P(error band) per image with a gradient-boosted model or a logistic
fallback (model.py). Training uses leave-one-region-out folds so the probabilities are honest.
Per-group (EO/IR x altitude band) calibration is not built yet: UAV-VisLoc is EO only.
"""
