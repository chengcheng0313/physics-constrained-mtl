"""
make_figures.py - Generate the result figures from results/*.pkl.

  fig_lambda_dual       : dual-panel lambda sensitivity (a) PC-MMoE and
                          (b) PC-iTransformer: average RMSE and per-seed PVR
                          vs lambda (paper Fig. 3).
  fig2_stability_boxplot: distribution of overall test RMSE across seeds
                          (paper Fig. 4).

All numbers are computed directly from the saved predictions (per-seed PVR,
normalized by sigma_TN), so the figures are always consistent with the tables
produced by run_experiments.py. Each figure is saved as PDF (vector) and PNG.

Run AFTER run_experiments.py (needs results/, including the PC-MMoE and
PC-iTransformer lambda sweeps).
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
rcParams['font.size'] = 11
rcParams['axes.linewidth'] = 0.8
rcParams['axes.grid'] = True
rcParams['grid.alpha'] = 0.3
rcParams['grid.linewidth'] = 0.5

COLOR_RMSE = '#2c5f8a'
COLOR_PVR = '#b5482f'

OUTDIR = 'paper/figures'
LAMBDA_SWEEP = [0.01, 0.05, 0.1, 0.5, 1.0]
TAU = 0.5

# Methods shown in the stability boxplot (tag -> display label).
STABILITY_METHODS = [
    ('lstm', 'LSTM'),
    ('mmoe', 'MMoE'),
    ('mmoe_l2', 'MMoE+L2'),
    ('mmoe_pcgrad', 'MMoE+PCGrad'),
    ('itrans', 'iTransformer'),
    ('pc_itrans', 'PC-iTrans.'),
    ('pc_mmoe_lambda_0.1', 'PC-MMoE'),
]


def _load(tag):
    with open(f'results/{tag}.pkl', 'rb') as f:
        payload = pickle.load(f)
    sigma_tn = payload['sigma_tn']
    inner = payload[tag]
    return inner['all_preds'], inner['all_trues'], sigma_tn


def _per_seed_avg_rmse(all_preds, all_trues):
    """Overall RMSE per seed = mean over 4 indicators of that seed's RMSE."""
    S = all_preds.shape[0]
    out = []
    for r in range(S):
        rmses = [np.sqrt(np.mean((all_preds[r, :, i] - all_trues[r, :, i]) ** 2))
                 for i in range(4)]
        out.append(float(np.mean(rmses)))
    return np.array(out)


def _per_seed_pvr(all_preds, sigma_tn, tau=TAU):
    S = all_preds.shape[0]
    out = []
    for r in range(S):
        rel = np.abs(all_preds[r, :, 0] + all_preds[r, :, 1] - all_preds[r, :, 2]) / sigma_tn
        out.append(float((rel > tau).mean()))
    return np.array(out)


def save_fig(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ('pdf', 'png'):
        path = os.path.join(OUTDIR, f'{name}.{ext}')
        fig.savefig(path, bbox_inches='tight', dpi=300)
        print(f"  saved: {path}")


def _lambda_curve(prefix):
    """Return (avg_rmse_list, pvr_pct_list) over LAMBDA_SWEEP for a tag prefix."""
    avg_rmse, pvr = [], []
    for lam in LAMBDA_SWEEP:
        ap, at, sig = _load(f'{prefix}_lambda_{lam}')
        avg_rmse.append(float(_per_seed_avg_rmse(ap, at).mean()))
        pvr.append(float(_per_seed_pvr(ap, sig).mean() * 100))
    return avg_rmse, pvr


def _draw_lambda_panel(ax1, avg_rmse, pvr, title):
    x = np.arange(len(LAMBDA_SWEEP))
    l1 = ax1.plot(x, avg_rmse, 'o-', color=COLOR_RMSE, linewidth=1.8,
                  markersize=6, label='Avg. RMSE')
    ax1.set_xlabel(r'Physics constraint weight $\lambda$')
    ax1.set_ylabel('Average RMSE', color=COLOR_RMSE)
    ax1.tick_params(axis='y', labelcolor=COLOR_RMSE)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(l) for l in LAMBDA_SWEEP])
    ax1.set_title(title)
    pad = max(0.01, 0.05 * (max(avg_rmse) - min(avg_rmse) + 1e-6))
    ax1.set_ylim(min(avg_rmse) - 3 * pad, max(avg_rmse) + 3 * pad)

    ax2 = ax1.twinx()
    ax2.grid(False)
    l2 = ax2.plot(x, pvr, 's--', color=COLOR_PVR, linewidth=1.8,
                  markersize=6, label=r'PVR ($\tau$=0.5)')
    ax2.set_ylabel('Physical Violation Rate (%)', color=COLOR_PVR)
    ax2.tick_params(axis='y', labelcolor=COLOR_PVR)
    ax2.set_ylim(-0.5, max(pvr) + 3)

    for xi, yi in zip(x, avg_rmse):
        off = (0, -12) if yi == min(avg_rmse) else (-2, 9)
        ax1.annotate(f'{yi:.3f}', (xi, yi), textcoords='offset points',
                     xytext=off, ha='center', fontsize=8,
                     color=COLOR_RMSE, fontweight='bold')
    for xi, yi in zip(x, pvr):
        ax2.annotate(f'{yi:.1f}%', (xi, yi), textcoords='offset points',
                     xytext=(12, 4), ha='center', fontsize=8,
                     color=COLOR_PVR, fontweight='bold')

    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc='upper center', fontsize=9)


def plot_lambda_sensitivity():
    print("\nFig 3: lambda sensitivity (dual panel) ...")
    mmoe_rmse, mmoe_pvr = _lambda_curve('pc_mmoe')
    itrans_rmse, itrans_pvr = _lambda_curve('pc_itrans')

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.0, 3.6))
    _draw_lambda_panel(axL, mmoe_rmse, mmoe_pvr, '(a) PC-MMoE')
    _draw_lambda_panel(axR, itrans_rmse, itrans_pvr, '(b) PC-iTransformer')
    fig.tight_layout()
    save_fig(fig, 'fig_lambda_dual')
    plt.close(fig)


def plot_stability_boxplot():
    print("\nFig 2: stability boxplot ...")
    labels, data = [], []
    for tag, label in STABILITY_METHODS:
        ap, at, _ = _load(tag)
        labels.append(label)
        data.append(_per_seed_avg_rmse(ap, at))

    colors = ['#a8b8c8'] * 5 + ['#5a9178', '#5a9178']
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    common = dict(patch_artist=True, widths=0.6, showmeans=True,
                  meanprops=dict(marker='D', markerfacecolor='white',
                                 markeredgecolor='black', markersize=4),
                  medianprops=dict(color='black', linewidth=1.2),
                  flierprops=dict(marker='o', markersize=3, alpha=0.5))
    # 'tick_labels' replaced 'labels' in Matplotlib 3.9; fall back for older versions.
    try:
        bp = ax.boxplot(data, tick_labels=labels, **common)
    except TypeError:
        bp = ax.boxplot(data, labels=labels, **common)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor('0.3')
        patch.set_linewidth(0.8)

    ax.set_ylabel('Overall Test RMSE (5 seeds)')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    save_fig(fig, 'fig2_stability_boxplot')
    plt.close(fig)


if __name__ == '__main__':
    print("=" * 60)
    print("Generating figures from results/ (PDF + PNG)")
    print("=" * 60)
    plot_lambda_sensitivity()
    plot_stability_boxplot()
    print("\nDone. Figures are in paper/figures/.")
