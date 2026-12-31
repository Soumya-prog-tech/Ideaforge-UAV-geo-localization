"""Fit a LOCAL stand-in for the shipped gate (the real gate.joblib is not available here).
Same recipe as scripts/fit_serve_gate.py (ConfidenceModel gbm + isotonic, sigma bands, coarse_v0 + verify_v0, same drops, seed 0),
but trained on the ideaforge high-altitude bench run (253766), which shares no frame with d1. Marked purpose=smoke_only."""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path.home() / 'interiit15.0-pranesh'))
import numpy as np, pandas as pd, yaml, joblib, sklearn
from geoloc.confidence.features import feature_frame, error_bands
from geoloc.confidence.model import ConfidenceModel
run, out = Path(sys.argv[1]), Path(sys.argv[2])
df = pd.read_parquet(run / 'per_image.parquet')
sig = df[[c for c in df.columns if c.startswith('sig_')]].rename(columns=lambda c: c[4:])
sig['sigma_m'] = df.sigma_m.values
cfg = yaml.safe_load(open(Path.home() / 'interiit15.0-pranesh/nano_t8k/code/config.yaml'))
dflt = yaml.safe_load(open(Path.home() / 'interiit15.0-pranesh/configs/default.yaml'))
groups, drop = ['coarse_v0', 'verify_v0'], ['v_time_chosen_s', 'allowed_km2', 'valid_cells']
ok = df.has_position.to_numpy(bool)
X = feature_frame(sig, groups)
X = X.drop(columns=[c for c in drop if c in X])[ok]
y = error_bands(df.err_sigma[ok].to_numpy(float), cfg['scoring'])
ccfg = {**dflt['confidence'], 'features': groups}
model = ConfidenceModel(ccfg, cfg['scoring'], seed=0).fit(X, y)
out.parent.mkdir(parents=True, exist_ok=True); joblib.dump({'model': model}, out)
meta = {'groups': groups, 'dropped': drop, 'features': model.features, 'frames': int(ok.sum()), 'seed': 0, 'model': ccfg['model'],
        'calibration': ccfg.get('calibration'), 'bands': int(model.n_bands), 'scikit_learn': sklearn.__version__, 'numpy': np.__version__,
        'trained_on': 'ideaforge_high_altitude (bench run 253766, no d1 frames)', 'purpose': 'smoke_only',
        'joblib_sha256': hashlib.sha256(out.read_bytes()).hexdigest()}
out.with_suffix('.json').write_text(json.dumps(meta, indent=1))
nan = X.isna().mean().round(2); print('frames', int(ok.sum()), 'band counts', np.bincount(y).tolist())
print('features', model.features); print('all-NaN features:', list(nan[nan == 1].index))
