from pathlib import Path
from typing import Tuple, Callable, Union, Optional, Dict, OrderedDict, List

import torch
from learn2learn.algorithms.base_learner import BaseLearner
from tensorboardX import SummaryWriter
# noinspection PyProtectedMember
from torch.nn.modules.loss import _Loss

from nmfw.algorithm import AbstractBaseAlgorithm
from nmfw.algorithm.base import infer_query
from nmfw.learner import OptimizerLearner
from nmfw.models import ConvNet
from nmfw.util.dataset import get_split, unfold_target
from nmfw.util.experiment import MetaBatchStatistic, AdaptationStatistics, Config, get_learner, get_outer_optimizer, \
    get_inner_optimizer
from nmfw.util.module import AverageModule, accuracy
from nmfw.util.module.parallel.stateless import get_per_sample_grad
from nmfw.util.reproducability.checkpoint import load_checkpoint
from nmfw.util.reproducability.state import reproducible_dataloaders


def grad_per_sample_hook(collection: List):
    """
    Gradient collection hook for getting per-sample gradients.
    Args:
        collection:

    Returns:
    """
    _collection = collection

    def curried_hook(learner, task, loss_fn):
        (support_X, support_Y, _, _) = task
        support_Y, _ = unfold_target(support_Y)
        per_instance_grad = get_per_sample_grad(learner, loss_fn, support_X, support_Y)
        _collection.append(per_instance_grad)
    return curried_hook


class ExperimentAlgorithm(AbstractBaseAlgorithm):

    def train(self, start_epoch, checkpoint, epochs = 1):
        per_sample_grads = list()
        for ep, meta_batch in enumerate(self.train_loader):
            # Add offset to the learner position
            epoch = ep + start_epoch
            mb_stats, inner_optim, batch_per_sample_gradients = self.perform_meta_batch(epoch, meta_batch, None, training=True, device=torch.device('cuda'))
            per_sample_grads.append(batch_per_sample_gradients)
            break
        return mb_stats, inner_optim, per_sample_grads, meta_batch



    def task_adaptation(self,
                        learner: Union[BaseLearner, OptimizerLearner],
                        optimizer: Optional[torch.optim.Optimizer],
                        loss_fn: _Loss,
                        task: Tuple[torch.Tensor, ...],
                        regularizer_loss: Optional[Callable] = None,
                        transductive: bool = True,
                        model_avg: Optional[AverageModule] = None,
                        training: bool = True,
                        adaptation_hook = None) \
            -> Tuple[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]], AdaptationStatistics]:
        """
        Method to perform learning loop on a task specific-model \phi_i, within a meta-batch h. Effectively the
        inner-loop process for a learner within a meta-batch during meta-learning.
        Args:
            learner (BaseLearner, FirstOrderLearner): Task specific model, to be trained on the provided task Tuple.
            optimizer (torch.optim.Optimizer): (Optional) optimizer that can be used to learn first-order
            approximation algorithms.
            loss_fn (torch.nn._Loss): Loss function to be used to calculate the loss w.r.t the predictions of the
            inner-learner.
            task: (Tuple[torch.Tensor, ...]) Task tuple consisting of the Support set (D_qX, D_qY), and Query set
            (D_qX, D_qY)
            regularizer_loss (): Loss function to use to regularize the task adaptation (inner loop) process.
            transductive (): By default the experiments are transductive, will change in a future commit.
            model_avg ():
            training (bool): Whether a 'training' approach or 'testing' approach needs to be taken, i.e. whether the
            meta-gradient needs to be calculated.

        Returns: (Final) accuracy on support set, (Final) ground thruth accuracy on support set (when performing noisy
        experiments), Accuracy on query set, Groundtruth accuracy on query set, (Final) loss on support set, inner_optim

        """
        # Unpack training task for task specific model.
        (support_X, support_Y, query_X, query_Y) = task
        support_Y, support_Y_gt = unfold_target(support_Y)
        query_Y, query_Y_gt = unfold_target(query_Y)

        adap_stats = AdaptationStatistics()
        learner.train()

        # Train on query set.
        for step, indices in enumerate(self.get_task_indices(task)):
            # TODO: Decide on how to implement reptile like update
            prediction = learner.forward(support_X[indices])
            loss = loss_fn(prediction, support_Y[indices])
            acc, gt_acc = accuracy(prediction, support_Y[indices],
                                   support_Y_gt[indices] if support_Y_gt is not None else None)

            adaptation_hook(learner, task, loss_fn)

            adap_stats.adaptation_accuracies.append(float(acc))
            if gt_acc is not None:  # Only iff there is noisy labels provided for set
                adap_stats.adaptation_accuracies_gt.append(float(gt_acc))

            adap_stats.adaptation_losses.append(loss.detach().cpu())
            if gt_acc is not None:  # Only iff there is noisy labels provided for set
                with torch.no_grad():
                    gt_loss = loss_fn(prediction, support_Y[indices])
                    adap_stats.adaptation_losses_gt.append(gt_loss.detach().cpu())

            if regularizer_loss:
                loss += regularizer_loss(learner, prediction, support_Y[indices])

            learner.adapt(loss, optimizer)
            if training and model_avg:
                model_avg.update_module(learner.module)

        # Evaluate on query set.
        query_prediction = infer_query(learner, query_X, transductive)

        validation_loss = loss_fn(query_prediction, query_Y)
        validation_accuracy, validation_accuracy_gt = accuracy(query_prediction, query_Y, query_Y_gt)
        return validation_loss, (validation_accuracy, validation_accuracy_gt), adap_stats

    def perform_meta_batch(self,
                           meta_batch_id: int,
                           batch: Dict[str, torch.Tensor],
                           optim_state: OrderedDict,
                           training: bool,
                           device: torch.device = torch.device('cuda')) \
            -> Tuple[MetaBatchStatistic, Optional[torch.optim.Optimizer]]:
        """
        Helper function to run a meta-batch, either with training
        Args:
            meta_batch_id (int): Batch index/meta-step that is to be performed.
            batch (Dict[str, Tensor]): training/testing data to use in the batch.
            writer (SummaryWriter): Writer to use to log performance/progress.
            training (bool): Indication of whether training or testing must be performed.
            device (torch.device): Device object to control movement of data to make that the computation has matching
            devices between tensors.
            optim_state (torch.optim.Optimizer): Optimizer shared state (if provided) else None. Allows for sharing
            optimizer state between tasks (e.g. for Reptile learners).

        Returns: Summary object of meta-batch statistics, and shared optimizer state if provided (FO learners; Reptile).
        """
        batch_per_sample_gradients = list()
        hp_conf = self._config.training_config.hyper_param_config
        # Clear gradients of previous iteration, and destruct computational graph
        self.meta_optimizer.zero_grad()

        # Container class with meta-batch level statistics.
        mb_stats = MetaBatchStatistic(device, self._config)

        # Get train and test data
        train_inputs, train_targets = get_split('train', batch, device)
        test_inputs, test_targets = get_split('test', batch, device)

        # Create regularizer generically (arguments can be added for those other than proximal weight decay).
        regularization_fn = self.applied_loss()

        # Perform inner-loop steps with meta-batch
        for task_idx, (train_input, train_target, test_input, test_target) in enumerate(
                zip(train_inputs, train_targets, test_inputs, test_targets)):
            task_per_sample_gradients = list()
            task = (train_input, train_target, test_input, test_target)
            inner_learner = self.meta_learner.clone()
            # In case gradient attribute is used of the meta-learner
            inner_learner.zero_grad()
            # Get model averaging (optional)
            model_avg = self._config.get_average_module(inner_learner.module)

            # Get inner-loop optimizer, is None when performing exact meta-learning
            inner_optim = get_inner_optimizer(self._config, inner_learner)
            # if optim_state and self._config.learner_config.shared_optim_state:
            #     # Load shared state for Reptile
            #     inner_optim.load_state_dict(optim_state)
            # Perform inner steps + get inner_loss (task adaptation).
            outer_loss, (outer_accuracy, o_acc_gt), adap_stat = self.task_adaptation(
                    inner_learner,
                    inner_optim,
                    self.loss_fn,
                    task,
                    regularizer_loss=regularization_fn,
                    transductive=True,
                    model_avg=model_avg,
                    training=training,
                    adaptation_hook=grad_per_sample_hook(task_per_sample_gradients))
            batch_per_sample_gradients.append(task_per_sample_gradients)
            # Accumulate adaptation (inner-loop) losses and query statistics
            mb_stats.merge_task_stat(outer_loss, outer_accuracy, o_acc_gt, adap_stat)
            if training:
                self.perform_backward(hp_conf, inner_learner, model_avg, outer_loss, task, mb_stats)

        return mb_stats, inner_optim, batch_per_sample_gradients


def prepare_training_object(config: Config):
    """
    Function to load-and-configure a the base configuration for a certain learner configuration.
    Args:
        config:

    Returns:

    """

    exp_conf = config.training_config.experiment_config
    runtime_config = config.runtime_config
    hyper_param_config = config.training_config.hyper_param_config

    device = torch.device('cuda' if runtime_config.cuda and torch.cuda.is_available() else 'cpu')

    meta_model = ConvNet(1, exp_conf.ways, 64)
    meta_model.to(device)
    meta_learner = get_learner(config)(meta_model, lr=hyper_param_config.task_lr, config=config)
    _, test_loader, validation_loader = reproducible_dataloaders(config)

    meta_optimizer = get_outer_optimizer(config)(meta_learner.parameters(), lr=hyper_param_config.meta_lr)

    return meta_learner, meta_optimizer, test_loader, validation_loader


def checkpoint_sample_grads(chkpt: Path, conf, meta_learner, meta_optimizer, test_loader, validation_loader):
    """
    Function to get per-sample gradients for a checkpoint model.
    Args:
        chkpt: Path to checkpoint file
        conf: Cofiguration object
        meta_learner: Meta-learner (outer-loop) model.
        meta_optimizer: Optimizer for meta_learner model. Although currently not supported in functionality.
        test_loader: Test data loader.
        validation_loader: Validation data loader.

    Returns: Per-task-per-sample gradients.

    """
    loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')

    # Each checkpoint we load the variables into the learners from the file.
    meta_learner, epoch, train_loader, meta_optimizer = load_checkpoint(chkpt, meta_learner, meta_optimizer)
    # TODO: Might need ot get actual class reference to the learner... Rather than the model as it is done now,
    # for future reference.
    # Create algorithm to test with.
    algorithm = ExperimentAlgorithm(meta_learner,
                                    meta_optimizer,
                                    loss_fn,
                                    conf,
                                    train_loader=train_loader,
                                    test_loader=test_loader,
                                    val_loader=validation_loader)
    mb_stats, _, meta_batch_per_step_per_sample, meta_batch = algorithm.train(epoch, checkpoint=chkpt)
    # To group and flatten
    meta_batch_grads = list()
    for task_grads in meta_batch_per_step_per_sample[0]:
        flat_task_grad = [torch.cat(list(map(lambda x: torch.flatten(x, start_dim=1), step)), dim=-1) for step in
                          task_grads]

        meta_batch_grads.append(flat_task_grad)

    return meta_batch_grads, meta_batch, mb_stats

