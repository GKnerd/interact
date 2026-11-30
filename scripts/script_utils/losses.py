"""
Training losses of pretrain_intent_forecaster.py beyond the MPJPE of the package (ablation run 4).
"""
from interact.utils.loss_funcs import mpjpe_loss


def velocity_loss(pred, truth):
    """
    Mean joint velocity error in m per frame, as in siMLPe: frame-to-frame differences within the
    forecast, compared like MPJPE. The step from the last history frame to the first forecast frame
    is left out; its error equals the position error of the first frame, which MPJPE counts.

    :param pred, truth: (B, T, J * 3).
    """
    return mpjpe_loss(pred[:, 1:] - pred[:, :-1], truth[:, 1:] - truth[:, :-1])
