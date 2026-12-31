# `geoloc/decide`: answer or decline (step 6)

## Purpose

Turn step 5's probabilities into the output: answer only when answering is expected to earn
points. Design: [docs/pipeline.md](../../docs/pipeline.md#step-6--decide-and-write-output).

## Rule

```
E = Σ_b points_b · P(band b)  =  8 P(<100) + 4 P(100–250) + 2 P(250–500) − 4 P(beyond)
answer  ⇔  E > decide.min_expected_score   (default 0)
```

The weights come from config `scoring`, so the official table is a config change. With the sigma scoring (thermal)
the sum is `10 P(≤1σ) + 6 P(1–2σ) + 3 P(2–4σ) + 0 P(4–8σ) − 20 P(>8σ)`. In a thermal gate run there is no deployed rule:
the benchmark applies `E > 0` to the out-of-fold probabilities ([docs/GATE.md](../../docs/GATE.md)). With only
"right" and "badly wrong" outcomes, E > 0 means P(right) > 1/3.

**Availability floors** (`scoring.min_answer_rate`, `{group: rate}`): if a group answers less
than its floor, its unanswered images with the highest E are answered until the floor is met.
Groups are `decide.group_by` columns joined by `_` (default: the altitude band; `EO_low`-style
once IR exists).

**Logging:** every image gets a reason (`E=-1.40 <= +0.00: no match`, or the floor that made it
answer), so each `no_match` is a recorded per-image decision, as the rules require.

**Confidence column** of the output: P(positive) = 1 − P(beyond), the probability that the
answer earns points.

## In rudra_v1 (serve) and the safety keys

In rudra_v1 the base gate's E is computed here, but the answer rule is the V7 gate (`decide.va_gate`, `geoloc/serve/va.py`,
`geoloc/confidence/va_gate.py`): it replaces E > 0 by E_va = (1 − q) m − 20 q > 0. `decide.min_candidates_checked: 1` adds "no answer when no
candidate was checked". `decide.gate2` and `decide.high_alt_min_conf` are off; the serve code refuses them together with `va_gate`.

`experiments/rudra_v1_safe.yaml` adds two safety keys (both off unless set):
- `decide.require_verified: true`: no answer when no candidate verified. Without a verified candidate the position is only the coarse
  top-1 centre, good to about one cell (8–64 m): inside 8σ at 3000 m, but a likely −20 at 100 m.
- `decide.va_gate.on_load_error: base_gate`: if `gate_v7.joblib` is missing or does not load (for example another scikit-learn), start-up
  logs `VA GATE NOT LOADED, FALLING BACK TO THE BASE GATE` and the base gate (E > 0) decides, with the same overrides. The default `fail`
  stops start-up, so every frame is `no_match`; it stays the default so that a bench run never changes gate without failing.
Both overrides run after whichever gate decided (`geoloc/serve/gate2.py: checked_overrides`).

## Files

| File | What it does |
|---|---|
| `decide.py` | `expected_score(P, scoring)`, `p_positive(P)`, `decide(P, groups, dcfg, scoring)` → per-image decision table, `predictions_frame(names, lat, lon, decisions)` → output rows (`geoloc.io.output` format). |

## Running it

```bash
uv run python scripts/decide.py --confidence-run outputs/confidence/<run> \
    --verify-run outputs/verify/dev_every3_superpoint_lightglue
uv run python scripts/evaluate.py --pred outputs/decide/<run>/predictions.csv --split dev --names-from-pred
```

`decide.py` uses the confidence run's **out-of-fold** probabilities, so the points it reports
are honest. Its report compares the rule with answering everything, never answering, a
threshold sweep and the oracle.
