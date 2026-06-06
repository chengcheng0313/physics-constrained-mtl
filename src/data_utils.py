"""
data_utils.py - Data loading utilities.

Expects a preprocessed NumPy archive at `data/sequences.npz` containing
chronologically split tensors:

    X_train [N_tr, T, d], y_train [N_tr, 4]
    X_val   [N_va, T, d], y_val   [N_va, 4]
    X_test  [N_te, T, d], y_test  [N_te, 4]

where T is the input window length (48 = past 24 h at 30-min resolution),
d is the number of input features (12), and the 4 targets are
[NH3N, Nitrate, TN, COD].

The real plant data cannot be released due to a confidentiality agreement.
Run `python make_synthetic_data.py` to generate a format-compatible synthetic
archive so that the full pipeline can be executed end to end.
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

DATA_PATH = 'data/sequences.npz'

# Index of total nitrogen (TN) in the 4-dim target vector [NH3N, Nitrate, TN, COD].
TN_INDEX = 2


def load_data(data_path=DATA_PATH, batch_size=64):
    """Load the dataset and build train/val/test DataLoaders.

    Returns:
        loaders : dict with 'train', 'val', 'test' DataLoaders.
        meta    : dict with 'input_dim' and 'sigma_tn'.

    `sigma_tn` is the standard deviation of total nitrogen computed on the
    TRAINING set only. It is used to normalize the conservation deviation in
    the PVR metric (see src/metrics.py and Eq. 7 in the paper).
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"{data_path} not found. The real data is confidential; run "
            f"`python make_synthetic_data.py` to create a synthetic archive "
            f"for testing the pipeline."
        )

    data = np.load(data_path, allow_pickle=True)
    X_train = data['X_train'].astype(np.float32)
    y_train = data['y_train'].astype(np.float32)
    X_val = data['X_val'].astype(np.float32)
    y_val = data['y_val'].astype(np.float32)
    X_test = data['X_test'].astype(np.float32)
    y_test = data['y_test'].astype(np.float32)

    sigma_tn = float(y_train[:, TN_INDEX].std())
    input_dim = X_train.shape[2]

    loaders = {
        'train': DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                            batch_size=batch_size, shuffle=True),
        'val': DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                          batch_size=batch_size),
        'test': DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
                           batch_size=batch_size),
    }
    meta = {'input_dim': input_dim, 'sigma_tn': sigma_tn}
    return loaders, meta
