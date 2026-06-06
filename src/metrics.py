"""
metrics.py - Evaluation metrics.

Reports the two families of metrics used in the paper:
  - Prediction accuracy : RMSE and MAE, per indicator.
  - Physical consistency : Physical Violation Rate (PVR).

PVR(tau) is the fraction of samples whose sigma_TN-normalized conservation
deviation exceeds tau (Eq. 7 in the paper):

    PVR(tau) = mean( 1[ |y_NH3N + y_Nitrate - y_TN| / sigma_TN > tau ] )

IMPORTANT (reproducibility): PVR is computed PER SEED and then aggregated as
mean +/- std over seeds, using the SAME protocol as RMSE/MAE. Averaging
predictions across seeds before computing PVR would cancel violations of
opposite sign across seeds and is NOT used here.
"""

import numpy as np

INDICATOR_NAMES = ['NH3N', 'Nitrate', 'TN', 'COD']
DEFAULT_TAUS = (0.3, 0.5, 0.7, 1.0)


def compute_pvr_single(preds, sigma_tn, taus=DEFAULT_TAUS):
    """PVR at multiple thresholds for a SINGLE seed.

    Args:
        preds:    array of shape [N, 4] for one seed.
        sigma_tn: standard deviation of total nitrogen (training set).
        taus:     thresholds at which to report PVR.

    Returns:
        dict mapping tau -> violation fraction (float).
    """
    rel = np.abs(preds[:, 0] + preds[:, 1] - preds[:, 2]) / sigma_tn
    return {tau: float((rel > tau).mean()) for tau in taus}


def compute_metrics(all_preds, all_trues, sigma_tn, model_name="", taus=DEFAULT_TAUS):
    """Aggregate RMSE / MAE (per indicator) and per-seed PVR over seeds.

    Args:
        all_preds: array [num_seeds, N, 4].
        all_trues: array [num_seeds, N, 4].
        sigma_tn:  standard deviation of total nitrogen (training set).
        model_name: label for printing.

    Returns:
        (results, pvr_dict) where:
          results[name] = {rmse_mean, rmse_std, mae_mean, mae_std}
          pvr_dict[f'pvr_tau_{tau}'] = {'mean': ..., 'std': ...}
    """
    num_seeds = all_preds.shape[0]
    print(f"\n[{model_name}]  ({num_seeds} seeds)")
    print(f"  {'Indicator':<12} {'RMSE':<20} {'MAE':<20}")
    print("  " + "-" * 52)

    results = {}
    for i, name in enumerate(INDICATOR_NAMES):
        run_rmses = [np.sqrt(np.mean((all_preds[r, :, i] - all_trues[r, :, i]) ** 2))
                     for r in range(num_seeds)]
        run_maes = [np.mean(np.abs(all_preds[r, :, i] - all_trues[r, :, i]))
                    for r in range(num_seeds)]
        results[name] = {
            'rmse_mean': float(np.mean(run_rmses)), 'rmse_std': float(np.std(run_rmses)),
            'mae_mean': float(np.mean(run_maes)), 'mae_std': float(np.std(run_maes)),
        }
        print(f"  {name:<12} {results[name]['rmse_mean']:.4f}+/-{results[name]['rmse_std']:.4f}    "
              f"{results[name]['mae_mean']:.4f}+/-{results[name]['mae_std']:.4f}")

    # Per-seed PVR, then aggregate (mean +/- std). Matches RMSE protocol and Eq. 7.
    per_seed = [compute_pvr_single(all_preds[r], sigma_tn, taus) for r in range(num_seeds)]
    pvr_dict = {}
    print("  PVR (per-seed, normalized by sigma_TN), mean +/- std:")
    for tau in taus:
        vals = np.array([d[tau] for d in per_seed])
        pvr_dict[f'pvr_tau_{tau}'] = {'mean': float(vals.mean()), 'std': float(vals.std())}
        print(f"    tau={tau}: {vals.mean():.2%} +/- {vals.std():.2%}")

    return results, pvr_dict
