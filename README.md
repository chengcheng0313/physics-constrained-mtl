# Architecture-Agnostic Physics Constraints for Multi-Task Effluent Water Quality Prediction

This repository accompanies the paper *"Architecture-Agnostic Physics
Constraints for Multi-Task Effluent Water Quality Prediction in Wastewater
Treatment Plants"* (IEEE ICDM 2026, Applied Track).

It provides a backbone-agnostic physics constraint that injects a biochemical
conservation prior (ammonia + nitrate ≈ total nitrogen) as a soft penalty on a
model's output space, together with a unified pipeline that evaluates seven
methods on prediction accuracy and physical consistency.

> **Data availability.** The real plant data used in the paper is covered by a
> confidentiality agreement and cannot be released. To make this repository
> fully runnable, we ship a **synthetic data generator** (`make_synthetic_data.py`)
> that reproduces the *shape* and the *biochemical structure* of the real data.
> **The numbers produced from synthetic data are NOT the numbers reported in the
> paper** — they only reproduce the qualitative mechanism (unconstrained models
> violate the conservation relation; the physics constraint substantially
> reduces violations, and eliminates them on the attention backbone).

## Quick start

```bash
# 1) Install dependencies (Python 3.9+; a CPU is sufficient)
pip install -r requirements.txt

# 2) Generate the synthetic dataset  ->  data/sequences.npz
python make_synthetic_data.py

# 3) Run all experiments (5 seeds)   ->  results/*.pkl
python run_experiments.py --method all

# 4) Generate the figures            ->  paper/figures/*.pdf|*.png
python make_figures.py
```

On Linux/macOS you can run all four steps with `bash run_all.sh`
(use `bash run_all.sh --quick` for a fast 1-seed smoke test).

## What each command produces

`run_experiments.py --method all` trains, with 5 random seeds each:
the single-task **LSTM**, **MMoE**, **MMoE+L2**, **MMoE+PCGrad**,
**iTransformer**, **PC-iTransformer** (λ = 0.5), the **PC-MMoE** and
**PC-iTransformer** λ-sweeps over {0.01, 0.05, 0.1, 0.5, 1.0}, and the
**LSTM+Phy** ablation. Each configuration prints per-indicator RMSE/MAE and
the **per-seed** Physical Violation Rate (PVR, mean ± std) and is saved to
`results/<tag>.pkl`.

`make_figures.py` reads `results/` and writes:
- `paper/figures/fig_lambda_dual.{pdf,png}` — dual-panel λ sensitivity:
  (a) PC-MMoE and (b) PC-iTransformer, average RMSE and per-seed PVR vs λ
  (paper Fig. 3).
- `paper/figures/fig2_stability_boxplot.{pdf,png}` — distribution of overall
  test RMSE across the 5 seeds for each method (paper Fig. 4).

To reproduce a single method, e.g. the standard MMoE baseline:

```bash
python run_experiments.py --method mmoe --seeds 5 --epochs 300
```

## Expected behavior on synthetic data

Because the synthetic total nitrogen contains an input-correlated component
that the predicted (ammonia + nitrate) sum cannot reproduce, an unconstrained
MMoE violates the conservation relation on a substantial fraction of samples,
while PC-MMoE reduces this as λ increases, and PC-iTransformer drives it close
to zero. Exact values depend on the random seed and hardware, and **differ from
the paper's real-data tables by design.**

## Key metric: per-seed PVR (paper Eq. 7)

`PVR(τ) = mean( 1[ |ŷ_NH3N + ŷ_Nitrate − ŷ_TN| / σ_TN > τ ] )`,
where `σ_TN` is the standard deviation of total nitrogen on the **training**
set. PVR is computed **per seed** and then aggregated as mean ± std (the same
protocol as RMSE/MAE); we report `τ = 0.5` in the main results. The hinge
tolerance `ε = 0.5` inside the physics loss is a separate quantity from `τ`.

## Repository structure

```
.
|- src/
|  |- data_utils.py        # load data/sequences.npz; train-set sigma_TN
|  |- models.py            # MMoE, LSTMSingleTask, iTransformer
|  |- losses.py            # PhysicsLoss (tolerance-based hinge)
|  |- metrics.py           # per-seed PVR (Eq. 7), RMSE, MAE
|  `- engine.py            # training loops (standard + PCGrad)
|- make_synthetic_data.py   # build a format-compatible synthetic dataset
|- run_experiments.py       # unified entry point for all experiments
|- make_figures.py          # build the two result figures from results/
|- run_all.sh               # one-command reproduction (Linux/macOS)
|- requirements.txt
|- LICENSE
`- README.md
```

## Hyper-parameters (defaults)

| | value |
|---|---|
| Input window T | 48 (past 24 h at 30-min resolution) |
| Input features d | 12 |
| MMoE encoder | single-layer LSTM, hidden 64 |
| MMoE experts | 4, hidden width 64 |
| iTransformer | d_model 128, 4 heads, 2 layers |
| Optimizer | Adam, batch size 64 |
| Learning rate | 1e-3 (MMoE family), 1e-4 (iTransformer family) |
| Epochs / patience | 300 / 20 (early stopping on val loss) |
| Hinge tolerance ε | 0.5 |
| λ (PC-MMoE / PC-iTransformer) | 0.1 / 0.5 |
| Seeds | 5 |

## License

Released under the MIT License (see `LICENSE`).
