"""
make_synthetic_data.py - Generate a format-compatible SYNTHETIC dataset.

The real plant data is confidential and cannot be released. This script
fabricates a dataset with the SAME shape and the SAME biochemical structure so
that the full training/evaluation/plotting pipeline can be executed end to end
by reviewers.

Design:
  * 1,571 aggregated time steps, 12 input features (matching the paper).
  * Input window T = 48 (past 24 h at 30-min resolution).
  * Four targets [NH3N, Nitrate, TN, COD]; the three nitrogen species satisfy
    the conservation relation  TN = NH3N + Nitrate + small_residual  so that an
    UNCONSTRAINED model, fitting each indicator independently under noise,
    produces predictions that violate the relation, while a physics-constrained
    model is pushed to satisfy it.
  * Chronological split into 1,050 / 187 / 189 train/val/test windows, with
    boundary windows discarded to prevent leakage.

NOTE: The synthetic numbers are NOT the numbers reported in the paper. This
generator only reproduces the qualitative mechanism (baselines violate the
relation; the physics constraint reduces violations). See README.
"""

import os
import numpy as np

SEED = 20240601
T = 48          # input window length
D = 12          # input features
N_STEPS = 1571  # aggregated time steps
N_TRAIN, N_VAL, N_TEST = 1050, 187, 189
GAP = T - 1     # boundary windows discarded between splits


def _ar1_series(n, rho=0.92, scale=1.0, rng=None):
    """A simple AR(1) latent driver."""
    x = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.normal(0, scale)
    return x


def main():
    rng = np.random.default_rng(SEED)

    # ---- latent drivers and 12 input features ----
    drivers = np.stack([_ar1_series(N_STEPS, rho=r, rng=rng)
                        for r in (0.95, 0.9, 0.85, 0.8)], axis=1)  # [N,4]
    # 12 input features are noisy linear mixtures of the drivers.
    mix = rng.normal(0, 1, size=(4, D))
    feats = drivers @ mix + rng.normal(0, 0.3, size=(N_STEPS, D))
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)  # standardize inputs

    # ---- per-step true targets (built from the drivers) ----
    # The nitrogen channels carry a modest, only partially input-predictable
    # signal, so a model that fits each channel independently leaves sizable,
    # uncorrelated residuals. Because TN = NH3N + Nitrate + small_residual, those
    # independent residuals make the predicted sum drift from the predicted TN,
    # so an UNCONSTRAINED model violates the conservation relation while the
    # physics constraint pulls the three predictions back onto the relation.
    nh3n = 0.6 * drivers[:, 0] + 0.2 * drivers[:, 1] + rng.normal(0, 0.5, N_STEPS)
    nitrate = 0.6 * drivers[:, 1] + 0.2 * drivers[:, 2] + rng.normal(0, 0.5, N_STEPS)
    # TN equals the nitrogen sum plus a residual that is itself partly
    # input-predictable (driver 3). A model fitting TN directly will learn this
    # extra component, whereas the predicted NH3N + Nitrate sum cannot reproduce
    # it -> the unconstrained model exhibits a SYSTEMATIC conservation violation.
    # The physics constraint forces the three predictions back onto the relation.
    residual = 0.8 * drivers[:, 3] + rng.normal(0, 0.10, N_STEPS)
    tn = nh3n + nitrate + residual
    cod = 0.7 * drivers[:, 2] + 0.4 * drivers[:, 0] + rng.normal(0, 0.4, N_STEPS)

    targets = np.stack([nh3n, nitrate, tn, cod], axis=1).astype(np.float64)  # [N,4]

    # Rescale so the conservation check operates on a ~unit scale, matching the
    # standardized real-data pipeline (where sigma_TN ~= 1 and tau=0.5 is a
    # meaningful threshold). The three nitrogen channels are divided by a SINGLE
    # shared constant (TN's std) WITHOUT mean-centering, which preserves the
    # additive relation TN = NH3N + Nitrate + residual exactly. COD is unrelated
    # to the constraint and is standardized on its own.
    s = targets[:, 2].std()
    targets[:, 0] /= s
    targets[:, 1] /= s
    targets[:, 2] /= s
    targets[:, 3] = (targets[:, 3] - targets[:, 3].mean()) / (targets[:, 3].std() + 1e-8)

    # ---- build sliding windows; target = indicators at the window's last step ----
    X_all, y_all = [], []
    for end in range(T - 1, N_STEPS):
        X_all.append(feats[end - T + 1:end + 1])
        y_all.append(targets[end])
    X_all = np.asarray(X_all, dtype=np.float32)   # [W, T, D]
    y_all = np.asarray(y_all, dtype=np.float32)   # [W, 4]

    # ---- chronological split with boundary gaps ----
    i0 = 0
    tr = slice(i0, i0 + N_TRAIN)
    va_start = i0 + N_TRAIN + GAP
    va = slice(va_start, va_start + N_VAL)
    te_start = va_start + N_VAL + GAP
    te = slice(te_start, te_start + N_TEST)
    assert te.stop <= X_all.shape[0], f"not enough windows: need {te.stop}, have {X_all.shape[0]}"

    out = dict(
        X_train=X_all[tr], y_train=y_all[tr],
        X_val=X_all[va], y_val=y_all[va],
        X_test=X_all[te], y_test=y_all[te],
    )

    os.makedirs('data', exist_ok=True)
    np.savez('data/sequences.npz', **out)
    print("Synthetic dataset written to data/sequences.npz")
    for k, v in out.items():
        print(f"  {k:<9} {v.shape}")
    # Quick sanity check: how often does the TRUE relation hold tightly?
    sig = out['y_train'][:, 2].std()
    dev = np.abs(out['y_test'][:, 0] + out['y_test'][:, 1] - out['y_test'][:, 2]) / sig
    print(f"  sigma_TN(train) = {sig:.4f} | true-label PVR(tau=0.5) = {(dev > 0.5).mean():.2%}")


if __name__ == '__main__':
    main()
