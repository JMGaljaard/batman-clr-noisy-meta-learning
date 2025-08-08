from __future__ import annotations

import torch
import typing
from learn2learn.algorithms.base_learner import BaseLearner
# noinspection PyProtectedMember
from torch.nn.modules.loss import _Loss
from typing import Tuple, Callable, Union, Optional, Dict, OrderedDict

from nmfw.algorithm.base import infer_query, BaseAlgorithm
from nmfw.learner import OptimizerLearner
from nmfw.learner.contrastive import ContrastiveLoss, contrastive_forward, SupervisedContrastiveLoss
from nmfw.learner.sampler import get_batched_manifold_sampler
from nmfw.util.dataset import unfold_target
from nmfw.util.dataset.splits import  pre_process_task
from nmfw.util.experiment import  AdaptationStatistics
from nmfw.util.module import AverageModule

if typing.TYPE_CHECKING:
    from nmfw.util.experiment.config import Config, HyperParameterConfig
class Lambda(torch.nn.Module):
    """Apply a user-defined lambda as a transform. This transform does not support torchscript.

    Args:
        lambd (function): Lambda/function to be used for transform.
    """

    def __init__(self, lambd):
        if not callable(lambd):
            raise TypeError(f"Argument lambd should be callable, got {repr(type(lambd).__name__)}")
        self.lambd = lambd

    def __call__(self, img):
        return self.lambd(img)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"

def get_zero_layer(in_dim, out_dim, lr, device='cuda'):
    layer = torch.nn.Linear(in_dim, out_dim, device=device)
    layer.weight.data.fill_(0.00)
    layer.bias.data.fill_(0.00)
    optim = torch.optim.SGD(layer.parameters(), lr=lr)
    return layer, optim

def supervised_adaptation(features,
                          labels,
                          optimizer,
                          steps,

                          zero):
    # Unpack training task for task specific model.

    ce_loss = torch.nn.CrossEntropyLoss()
    # prediction = learner.forward(support_X)
    for _ in range(steps):  # sampler(task, loss_fn, steps=steps)):
        optimizer.zero_grad() # set_to_none=True here can modestly improve performance

        output = zero(features)
        loss = ce_loss(output, labels)
        loss.backward()
        optimizer.step()


    # print(loss)

    return zero, None


def calculate_likely_negatives(features, support_Y):
    # Keep track fo assignment
    accum = torch.zeros(125, 125, device=features.device, requires_grad=False)
    # Batched manifodl sampler to the requq
    sampler = get_batched_manifold_sampler(None, sample_views=5, sample_shots=1, sample_ways=None, views=5,
                                       shots=5, ways=5, steps=1, contrastive=True)
    labels = torch.arange(5, device=features.device).repeat(5)
    indices = torch.arange(125, device=features.device)
    for i in range(3):  # Attempts
        for assignment in next(sampler(None, None, steps=5))[0]:
            zero, inner_optim = get_zero_layer(in_dim=128, out_dim=5, lr=0.05)
            zero = torch.nn.Sequential(zero, Lambda(lambda X: torch.softmax(X / 0.1, -1)))
            zero, new_feat = supervised_adaptation(features[assignment.flatten()], labels, inner_optim, steps=3, zero=zero)
            assign = zero(features).detach()
            assigned = assign.argmin(-1)
            for i in range(5):
                negative_index = (assigned == i).nonzero(as_tuple=True)[0]
                ass = assignment[0][i] % 25
                for view in range(5):
                    view_index = indices == (ass + (view * 25))
                    accum[view_index, negative_index] += 1
                    accum[negative_index, view_index] += 1
    return (accum).argmax(-1)

class IntrospectiveBaseAlgorithm(BaseAlgorithm):

    def task_adaptation(self,
                        learner: Union[BaseLearner, OptimizerLearner],
                        optimizer: Optional[torch.optim.Optimizer],
                        loss_fn: _Loss,
                        task: Tuple[torch.Tensor, ...],
                        regularizer_loss: Optional[Callable] = None,
                        transductive: bool = True,
                        model_avg: Optional[AverageModule] = None,
                        training: bool = True,
                        meta_batch_id: int = -1) \
            -> Tuple[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]], AdaptationStatistics]:
        """
        Method to perform learning loop on a task specific-model \phi_i, within a meta-batch h. Effectively the inner-
        loop process for a learner within a meta-batch during meta-learning.

        Args:
            learner (BaseLearner, FirstOrderLearner): Task specific model, to be trained on the provided task Tuple.
            optimizer (torch.optim.Optimizer): (Optional) optimizer that can be used to learn first-order
            approximation algorithms.
            loss_fn (torch.nn._Loss): Loss function to be used to calculate the loss w.r.t the predictions of the
            inner-learner.
            task: (Tuple[torch.Tensor, ...]) Task tuple consisting of the Support set (D_qX, D_qY), and Query set
            (D_qX, D_qY)
            regularizer_loss (torch.nn.Module): Loss function to use to regularize the task adaptation (inner loop)
                process. See for example the regularization loss for iMAML.
            transductive (bool): By default the experiments are transductive, i.e. whether information of other samples
                may be utilized during prediction of others. E.g. for computing batch norm statistic this can be
                beneficial.
            model_avg ():
            training (bool): Whether a 'training' approach or 'testing' approach needs to be taken, i.e. whether the
                meta-gradient needs to be calculated.
            meta_batch_id (int): Index at which to (re-)start training.

        Returns: (Final) accuracy on support set, (Final) ground thruth accuracy on support set (when performing noisy
        experiments), Accuracy on query set, Groundtruth accuracy on query set, (Final) loss on support set, inner_optim

        """
        # Unpack training task for task specific model.
        (support_X, support_Y, query_X, query_Y) = processed_task = pre_process_task(task, loss_fn)
        support_Y, support_Y_gt = unfold_target(support_Y)
        query_Y, query_Y_gt = unfold_target(query_Y)

        adap_stats = AdaptationStatistics()
        taken = None
        anchor_mask = torch.eye(25, device='cuda', dtype=bool).repeat(5, 5)
        anchor_mask.fill_diagonal_(False)
        dst_func = torch.cosine_similarity
        triplet_loss = torch.nn.TripletMarginWithDistanceLoss(distance_function=dst_func)
        # Train on support set.
        for step, (indices_samples, indices_labels) in enumerate(
                self.get_task_indices(processed_task, loss_fn, train=training)):
            # TODO: Decide on how to implement reptile like update
            # with torch.cuda.amp.autocast():
            prediction, loss, gt_loss, _, indices_labels = contrastive_forward(learner, support_X, support_Y,
                                                                               support_Y_gt, loss_fn,
                                                                               indices_samples, indices_labels)
            if taken is None and meta_batch_id > 5000:
                local_pred = learner(support_X).detach()
                taken = calculate_likely_negatives(local_pred, support_Y)
                mean_similarity = torch.cosine_similarity(local_pred.unsqueeze(0), local_pred.unsqueeze(1), dim=-1)
                hardest_positive = torch.min(mean_similarity + ~anchor_mask * 2, dim=-1).indices

                pos, anchor, neg = torch.arange(125, device=prediction.device), hardest_positive, taken
                unique_indices, inverse = torch.cat([pos, anchor, neg]).unique(return_inverse=True)

            if meta_batch_id > 5000: # TODO: Not hardcode
                pos_anchor_neg = learner(support_X[unique_indices])[inverse]
                pos, anchor, neg = pos_anchor_neg[:125], pos_anchor_neg[250:375], pos_anchor_neg[125:250]
                loss += triplet_loss(pos, neg, anchor) # pos and neg are swapped intentionally, as we use similarity function

            adap_stats.adaptation_losses.append(loss.detach().cpu())
            if gt_loss is not None:  # Only iff there is noisy labels provided for set
                adap_stats.adaptation_losses_gt.append(gt_loss.detach().cpu())
            # Reconstruct indexing and original labels.
            acc, gt_acc = self.acc_fn(prediction, support_Y[indices_labels],
                                      support_Y_gt[indices_labels] if support_Y_gt is not None else None)
            adap_stats.adaptation_accuracies.append(acc.detach())
            if gt_acc is not None:  # Only iff there is noisy labels provided for set
                adap_stats.adaptation_accuracies_gt.append(gt_acc.detach())


            learner.adapt(loss, optimizer)

        # Evaluate on query set
        if isinstance(loss_fn, ContrastiveLoss):
            if not isinstance(loss_fn, SupervisedContrastiveLoss):
                indices_samples, indices_labels = next(self.query_sampler(task, loss_fn, steps=1))
            else:
                indices_labels = slice(len(query_Y))
                indices_samples = slice(len(query_X))
            query_prediction, validation_loss, _, _, indices_labels = contrastive_forward(learner, query_X, query_Y,
                                                                                          query_Y_gt, loss_fn,
                                                                                          indices_samples,
                                                                                          indices_labels)
        else:
            # Evaluate on query set.
            query_prediction = infer_query(learner, query_X, transductive)
            validation_loss = loss_fn(query_prediction, query_Y)
            indices_labels = slice(len(query_Y))

        # validation_loss = scaler.scale(validation_loss)
        # scaler.update()
        validation_accuracy, validation_accuracy_gt = self.acc_fn(query_prediction, query_Y[indices_labels],
                                                                  query_Y_gt[indices_labels])
        return validation_loss, (validation_accuracy, validation_accuracy_gt), adap_stats
