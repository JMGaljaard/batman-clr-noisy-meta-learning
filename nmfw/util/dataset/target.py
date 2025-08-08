from typing import Union, Tuple

import torch


def unfold_target(target: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]):
    """
    Helper function to unroll a nested label/target for a few-shot learning instance, in case label noise
    was added during dataloading.
    Args:
        target ():

    Returns:

    """
    if isinstance(target, tuple):
        support_Y, support_Y_gt = target
        return support_Y, support_Y_gt
    if isinstance(target, torch.Tensor) and len(target.shape) > 1:
        return target[0], target[1]
    return target, None
