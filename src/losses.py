"""
losses.py - Physics-constraint loss.

The physics constraint encodes the approximate biochemical conservation
relation among the three nitrogen indicators:

    y_NH3N + y_Nitrate ~= y_TN

It is realized as a tolerance-based hinge penalty that only penalizes
violations exceeding a tolerance epsilon. The total objective combines the
standard MSE prediction loss with the physics penalty weighted by lambda.

Target ordering is fixed as [NH3N, Nitrate, TN, COD].
"""

import torch
import torch.nn as nn


class PhysicsLoss(nn.Module):
    """Total loss = MSE + lambda * hinge_violation.

    hinge_violation = mean( max(0, |y_NH3N + y_Nitrate - y_TN| - epsilon) )

    Args:
        lambda_phy: weight of the physics penalty (0.0 disables it).
        epsilon:    tolerance below which deviations are not penalized.

    Note: epsilon is the hinge tolerance applied on the (standardized)
    prediction scale. It is conceptually distinct from the threshold tau used
    in the PVR metric, which is normalized by sigma_TN (see src/metrics.py).

    forward() returns (total_loss, mse_value, physics_value) so the two
    components can be logged separately.
    """

    def __init__(self, lambda_phy=0.0, epsilon=0.5):
        super().__init__()
        self.lambda_phy = lambda_phy
        self.epsilon = epsilon
        self.mse = nn.MSELoss()

    def forward(self, y_pred, y_true):
        mse_loss = self.mse(y_pred, y_true)
        nh3n, nitrate, tn = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]
        violation = torch.abs(nh3n + nitrate - tn)
        physics_loss = torch.mean(torch.clamp(violation - self.epsilon, min=0))
        total = mse_loss + self.lambda_phy * physics_loss
        return total, mse_loss.item(), physics_loss.item()
