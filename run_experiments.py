"""
run_experiments.py - Unified entry point for all experiments.

Runs the seven methods compared in the paper, the 2x2 ablation, and the
lambda sweeps on both backbones, all under the same data loading, 5-seed
protocol, and per-seed evaluation.

Methods (--method):
    lstm            : single-task LSTM (one per indicator)
    mmoe            : standard MMoE
    mmoe_l2         : MMoE with L2 weight decay
    mmoe_pcgrad     : MMoE with PCGrad gradient surgery
    itrans          : iTransformer
    pc_itrans       : iTransformer + physics constraint (lambda = 0.5)
    pc_mmoe         : MMoE + physics constraint, full lambda sweep (Fig. 3a)
    pc_itrans_sweep : iTransformer + physics constraint, full lambda sweep (Fig. 3b)
    lstm_phy        : single-task LSTM + physics constraint (ablation)
    all             : run everything

Usage:
    python make_synthetic_data.py                 # create data/sequences.npz first
    python run_experiments.py --method all
    python run_experiments.py --method mmoe --seeds 5 --epochs 300

Results are saved as one pickle per configuration under results/.
"""

import os
import sys
import argparse
import pickle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from models import MMoE, LSTMSingleTask, iTransformer          # noqa: E402
from losses import PhysicsLoss                                  # noqa: E402
from engine import train_and_eval, train_and_eval_pcgrad       # noqa: E402
from metrics import compute_metrics                            # noqa: E402
from data_utils import load_data                               # noqa: E402

# Physics-constraint weight sweep on both backbones (used by Fig. 3).
LAMBDA_SWEEP = [0.01, 0.05, 0.1, 0.5, 1.0]
LAMBDA_MMOE = 0.1     # selected for the MMoE backbone
LAMBDA_ITRANS = 0.5   # selected for the iTransformer backbone
EPSILON = 0.5         # hinge tolerance (standardized scale)
MMOE_LR = 1e-3
ITRANS_LR = 1e-4


def save_result(tag, all_preds, all_trues, results, pvr, sigma_tn, extra=None):
    os.makedirs('results', exist_ok=True)
    payload = {tag: {'all_preds': all_preds, 'all_trues': all_trues,
                     'results': results, 'pvr': pvr}, 'sigma_tn': sigma_tn}
    if extra:
        payload[tag].update(extra)
    with open(f'results/{tag}.pkl', 'wb') as f:
        pickle.dump(payload, f)
    print(f"  saved -> results/{tag}.pkl")


def run_lstm(loaders, meta, n_runs, epochs):
    crit = PhysicsLoss(lambda_phy=0.0, epsilon=EPSILON)
    p, t = train_and_eval(LSTMSingleTask, {'input_dim': meta['input_dim']},
                          loaders, crit, lr=MMOE_LR, n_runs=n_runs, epochs=epochs)
    r, v = compute_metrics(p, t, meta['sigma_tn'], "LSTM")
    save_result('lstm', p, t, r, v, meta['sigma_tn'])


def run_mmoe(loaders, meta, n_runs, epochs, weight_decay=0.0, tag='mmoe'):
    crit = PhysicsLoss(lambda_phy=0.0, epsilon=EPSILON)
    p, t = train_and_eval(MMoE, {'input_dim': meta['input_dim']},
                          loaders, crit, lr=MMOE_LR, n_runs=n_runs, epochs=epochs,
                          weight_decay=weight_decay)
    label = 'MMoE+L2' if weight_decay > 0 else 'MMoE'
    r, v = compute_metrics(p, t, meta['sigma_tn'], label)
    save_result(tag, p, t, r, v, meta['sigma_tn'])


def run_pcgrad(loaders, meta, n_runs, epochs):
    p, t = train_and_eval_pcgrad(MMoE, {'input_dim': meta['input_dim']},
                                 loaders, lr=MMOE_LR, n_runs=n_runs, epochs=epochs)
    r, v = compute_metrics(p, t, meta['sigma_tn'], "MMoE+PCGrad")
    save_result('mmoe_pcgrad', p, t, r, v, meta['sigma_tn'])


def run_itrans(loaders, meta, n_runs, epochs, lambda_phy=0.0, tag='itrans'):
    crit = PhysicsLoss(lambda_phy=lambda_phy, epsilon=EPSILON)
    p, t = train_and_eval(iTransformer,
                          {'input_dim': meta['input_dim'], 'seq_len': 48},
                          loaders, crit, lr=ITRANS_LR, n_runs=n_runs, epochs=epochs)
    label = 'PC-iTransformer' if lambda_phy > 0 else 'iTransformer'
    r, v = compute_metrics(p, t, meta['sigma_tn'], label)
    save_result(tag, p, t, r, v, meta['sigma_tn'], extra={'lambda': lambda_phy})


def run_pc_mmoe_sweep(loaders, meta, n_runs, epochs):
    for lam in LAMBDA_SWEEP:
        print(f"\n=== PC-MMoE (lambda={lam}) ===")
        crit = PhysicsLoss(lambda_phy=lam, epsilon=EPSILON)
        p, t = train_and_eval(MMoE, {'input_dim': meta['input_dim']},
                              loaders, crit, lr=MMOE_LR, n_runs=n_runs, epochs=epochs)
        r, v = compute_metrics(p, t, meta['sigma_tn'], f"PC-MMoE lambda={lam}")
        save_result(f'pc_mmoe_lambda_{lam}', p, t, r, v, meta['sigma_tn'],
                    extra={'lambda': lam})


def run_pc_itrans_sweep(loaders, meta, n_runs, epochs):
    for lam in LAMBDA_SWEEP:
        print(f"\n=== PC-iTransformer (lambda={lam}) ===")
        crit = PhysicsLoss(lambda_phy=lam, epsilon=EPSILON)
        p, t = train_and_eval(iTransformer,
                              {'input_dim': meta['input_dim'], 'seq_len': 48},
                              loaders, crit, lr=ITRANS_LR, n_runs=n_runs, epochs=epochs)
        r, v = compute_metrics(p, t, meta['sigma_tn'], f"PC-iTransformer lambda={lam}")
        save_result(f'pc_itrans_lambda_{lam}', p, t, r, v, meta['sigma_tn'],
                    extra={'lambda': lam})


def run_lstm_phy(loaders, meta, n_runs, epochs):
    crit = PhysicsLoss(lambda_phy=LAMBDA_MMOE, epsilon=EPSILON)
    p, t = train_and_eval(LSTMSingleTask, {'input_dim': meta['input_dim']},
                          loaders, crit, lr=MMOE_LR, n_runs=n_runs, epochs=epochs)
    r, v = compute_metrics(p, t, meta['sigma_tn'], "LSTM+Phy")
    save_result('lstm_phy', p, t, r, v, meta['sigma_tn'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', default='all',
                        choices=['lstm', 'mmoe', 'mmoe_l2', 'mmoe_pcgrad',
                                 'itrans', 'pc_itrans', 'pc_mmoe', 'pc_itrans_sweep',
                                 'lstm_phy', 'all'])
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=300)
    args = parser.parse_args()

    loaders, meta = load_data()
    print(f"Loaded data: input_dim={meta['input_dim']}, sigma_TN={meta['sigma_tn']:.4f}")
    ns, ep = args.seeds, args.epochs
    m = args.method

    if m in ('lstm', 'all'):
        run_lstm(loaders, meta, ns, ep)
    if m in ('mmoe', 'all'):
        run_mmoe(loaders, meta, ns, ep, weight_decay=0.0, tag='mmoe')
    if m in ('mmoe_l2', 'all'):
        run_mmoe(loaders, meta, ns, ep, weight_decay=1e-3, tag='mmoe_l2')
    if m in ('mmoe_pcgrad', 'all'):
        run_pcgrad(loaders, meta, ns, ep)
    if m in ('itrans', 'all'):
        run_itrans(loaders, meta, ns, ep, lambda_phy=0.0, tag='itrans')
    if m in ('pc_itrans', 'all'):
        run_itrans(loaders, meta, ns, ep, lambda_phy=LAMBDA_ITRANS, tag='pc_itrans')
    if m in ('pc_mmoe', 'all'):
        run_pc_mmoe_sweep(loaders, meta, ns, ep)
    if m in ('pc_itrans_sweep', 'all'):
        run_pc_itrans_sweep(loaders, meta, ns, ep)
    if m in ('lstm_phy', 'all'):
        run_lstm_phy(loaders, meta, ns, ep)

    print("\nDone. Results are in results/.")


if __name__ == '__main__':
    main()
