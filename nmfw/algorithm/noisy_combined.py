from __future__ import annotations

import torch
import typing
from learn2learn.algorithms.base_learner import BaseLearner
# noinspection PyProtectedMember
from torch.nn.modules.loss import _Loss
from torch.utils.data import DataLoader
from typing import Tuple, Callable, Union, Optional

from nmfw.dataset.noisy.contrastive_transforms import ContrastiveTransform
from nmfw.learner.sampler import get_batched_manifold_sampler
from nmfw.algorithm.base import infer_query, BaseAlgorithm
from nmfw.learner import FirstOrderLearner
from nmfw.learner.contrastive import contrastive_forward, GeneralDCL
from nmfw.util.dataset import unfold_target
from nmfw.util.dataset.splits import pre_process_task
from nmfw.util.experiment import AdaptationStatistics
from nmfw.util.module import AverageModule

from typing import Type
if typing.TYPE_CHECKING:
    from nmfw.util.experiment.config import Config

class ContrastiveCombined(BaseAlgorithm):

    def __init__(self, learner: BaseLearner, optimizer: torch.optim.Optimizer, loss_fn: _Loss, config: Config,
                 train_loader: DataLoader, test_loader: DataLoader = None, val_loader: DataLoader = None,
                 subsampler: Optional[Callable] = None, transform: Type[ContrastiveTransform] = None,
                 features: Callable = None):
        """

        Args:
            learner:
            optimizer:
            loss_fn:
            config:
            train_loader:
            test_loader:
            val_loader:
            subsampler:
            transform (Type[ContrastiveTransform]): Contrastive transform for task, that creates augmented views.
            features: Wrapper method to partially apply a model, s.t. we can get embeddings of samples,
        """
        super().__init__(learner, optimizer, loss_fn, config, train_loader, test_loader, val_loader, subsampler)
        self.transform = transform(views=5)
        self.features = features
        self.batman_sampler = get_batched_manifold_sampler(
                config, sample_views=2, sample_shots=1, sample_ways=1,
                views=self.transform.views,
                shots=self._config.training_config.experiment_config.test_samples,
                ways=self._config.training_config.experiment_config.ways, steps=1, contrastive=True)
        self.contrastive_loss = GeneralDCL(
                uncorrelated=True,
                ways=5,
                shots=5,
                query=5,
                augmentations=2,
                query_augmentations=2)

    def task_adaptation(self,
                        learner: Union[BaseLearner, FirstOrderLearner],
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
        support_X_aug = self.transform(support_X)
        # Collate augmented samples into neat batch
        support_X_aug = support_X_aug.reshape(-1, *support_X_aug.size()[2:])
        adap_stats = AdaptationStatistics()
        # Train on support set.
        for step, (indices_samples, indices_labels) in enumerate(
                self.get_task_indices(processed_task, loss_fn, train=training)):
            batman_samples, batman_labels = next( self.batman_sampler(task))
            # Step 1: contrastive loss
            _, loss, _, _, _ = contrastive_forward(
                    self.features(learner), support_X_aug, support_Y, support_Y_gt, self.contrastive_loss,
                    batman_samples,
                    batman_labels)
            # Step 2: supervised loss
            prediction = learner.forward(support_X[indices_samples])
            loss = 0.7 * loss +  loss_fn(prediction, support_Y[indices_labels])


            # Step 3: Adapt with loss
            learner.adapt(loss, optimizer)

            adap_stats.adaptation_losses.append(loss.detach().cpu())
            adap_stats.adaptation_accuracies.append(torch.tensor(0.0))

        # Evaluate on query set.
        query_prediction = infer_query(learner, query_X, transductive)
        validation_loss = loss_fn(query_prediction, query_Y)
        indices_labels = slice(len(query_Y))

        validation_accuracy, validation_accuracy_gt = self.acc_fn(query_prediction, query_Y[indices_labels],
                                                                  query_Y_gt[indices_labels])
        return validation_loss, (validation_accuracy, validation_accuracy_gt), adap_stats
