from __future__ import annotations
import logging
from typing import Optional, Tuple, Callable, Any

import torch

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nmfw.util.experiment import Config


def accuracy(predictions: torch.Tensor,
             targets: torch.Tensor,
             gt_targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Function to calculate accuracy of prediction, along side dimension 1 (default dimension).
    Args:
        predictions ():
        targets ():

    Returns:

    """
    predictions = predictions.argmax(dim=1).view(targets.shape)
    acc, gt_acc = (predictions == targets).sum().detach().float() / targets.size(0), torch.tensor(-1.0)
    if gt_targets is not None:
        gt_acc = (predictions == gt_targets).sum().detach().float() / targets.size(0)
    return acc, gt_acc


def contrastive_accuracy(config: Config, n_views = 2) -> Callable[[Any,...], torch.Tensor]:
    """Curried function to compute the accuracy of a contrastive learning model on a few-shot learning task.

    Args:
        sim_mat (Tensor): Tensor of shape (N x N) containing the similarity matrix of N samples.
        targets (Tensor): Tensor of shape (N) containing the predicted labels for each sample.
        gt_targets (Tensor): Tensor of shape (N) containing the true labels for each sample.
        views (int): Number of views per sample in the few-shot task.
        ways (int): Number of classes in the few-shot task.
        shots (int): Number of samples per class in the few-shot task.

    Returns:
        Tensor: Tensor of shape (1) containing the accuracy of the model on the few-shot task.
    """

    partial_inner_batch = config.training_config.hyper_param_config.inner_loop_steps
    # if partial_inner_batch:
    #     logging.warning("No support is yet provided with Reptile style learning in the innerloop")

    ways = config.training_config.experiment_config.ways
    def curried_accuracy(embeddings, targets, gt_targets) -> Tuple[torch.Tensor, torch.Tensor]:
        # Compute similarity matrix.
        sim_mat = torch.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=-1)
        should_be_close = len(sim_mat) // ( ways)
        views = 2
        # Get indices mapped to lower echelon, the samples are assumed to be sorted.
        indices = torch.argsort(sim_mat - 9e5 * torch.eye(len(sim_mat), device=sim_mat.device), dim=-1, descending=True) % ways

        closest_labels_index = indices[:, :should_be_close]
        target_repeat = len(embeddings) // len(targets)
        acc = targets[closest_labels_index] == targets.unsqueeze(1).repeat(target_repeat, should_be_close)
        acc_gt = gt_targets[closest_labels_index] == targets.unsqueeze(1).repeat(target_repeat, should_be_close)
        return acc.detach().sum() / torch.numel(acc), acc_gt.detach().sum() / torch.numel(acc)
    return curried_accuracy