from __future__ import annotations

import abc
import logging
import torch
import typing
from learn2learn.algorithms.base_learner import BaseLearner
from tensorboardX import SummaryWriter
# noinspection PyProtectedMember
from torch.nn.modules.loss import _Loss
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Tuple, Callable, Union, Optional, Dict, OrderedDict, List

from nmfw.learner import OptimizerLearner
from nmfw.learner.contrastive import ContrastiveLoss, contrastive_forward, SupervisedContrastiveLoss
from nmfw.learner.sampler import get_batched_manifold_sampler, default_sub_sampler, get_robin_subsampler
from nmfw.util.dataset import unfold_target
from nmfw.util.dataset.splits import get_splits, pre_process_task, get_unsupervised_splits
from nmfw.util.experiment import log_scalars, update_progress, MetaBatchStatistic, AdaptationStatistics,\
    get_inner_optimizer
from nmfw.util.module import AverageModule, scale_gradient, accuracy, contrastive_accuracy
from nmfw.util.reproducability.checkpoint import store_checkpoint
from nmfw.util.experiment import SamplingType

if typing.TYPE_CHECKING:
    from nmfw.util.experiment.config import Config, HyperParameterConfig


class AbstractBaseAlgorithm(abc.ABC):

    @abc.abstractmethod
    def train(self, writer: SummaryWriter, device: torch.device = torch.device('cpu'),
              offset: int = 0,
              optim_state=None, max_step=None):
        pass

    @abc.abstractmethod
    def test(self, writer: SummaryWriter, device: torch.device = torch.device('cpu'), logging: bool = True):
        pass

    def __init__(self,
                 learner: BaseLearner,
                 optimizer: Optimizer,
                 loss_fn: _Loss,
                 config: Config,
                 train_loader: DataLoader,
                 test_loader: DataLoader = None,
                 val_loader: DataLoader = None,
                 subsampler: Optional[Callable] = None,
                 query_sampler: Optional[Callable] = None):
        """
        Constructor for FirstOrder learning algorithm. This class implements a generalized training loop that depending
        on the call to train, performs a normal MAML update (following learn2learn's convention), or performs
        a First-Order approximation of MAML, using this repositories assumed function 'merge_grads'. When performing
        first-order approximation learning, make sure that the learner implements the 'merge_grads' function,
        as otherwise the update cannot be performed.
        Args:
            learner (BaseLearner):
            optimizer (Optimizer):
            loss_fn (_Loss):
            config (object):
            train_loader (DataLoader):
            test_loader (DataLoader):
            val_loader (DataLoader):
        """
        # Outer learner weights
        self.meta_learner: Union[BaseLearner, OptimizerLearner] = learner
        # Outer weight optimizer (e.g. torch.nn.Adam)
        self.meta_optimizer: Optimizer = optimizer
        self.train_loader: DataLoader = train_loader
        self.test_loader: DataLoader = test_loader
        self.val_loader: DataLoader = val_loader
        self.loss_fn: _Loss = loss_fn
        self.reg_fn: Optional[Callable] = config.get_regularizer()
        self._config: Config = config
        # Inner loop sampler, sets the number of steps.
        self.get_task_indices = default_sub_sampler(config) if subsampler is None else subsampler

        # In case accuracy cannot be computed, give -1 accuracy to indicate (in) correctness
        self.acc_fn = accuracy if not isinstance(self.loss_fn, ContrastiveLoss) else contrastive_accuracy(self._config)
        if query_sampler:
            self.query_sampler = query_sampler

    def graceful_stop(self, writer: SummaryWriter, epoch: int, inner_optim, save: bool = True):
        logging.log(logging.INFO, f'Shutting down after {epoch} epoch(s)')
        exec_config = self._config.training_config.execution_config
        exp_config = self._config.training_config.experiment_config
        if exec_config.save_model and save:
            store_checkpoint(self.meta_learner,
                             self.meta_optimizer,
                             inner_optim.state_dict() if inner_optim is not None else None,
                             self.train_loader, exp_config.meta_batches,
                             self._config, )
        writer.close()

    def applied_loss(self, *args, **kwargs) -> Optional[_Loss]:
        """
        Function to partially apply loss function that was passed to the constructor.

        Returns: None if no regularizer was set in the configuration object, else return the applied loss
        function.

        """
        hp_conf = self._config.training_config.hyper_param_config
        if self.reg_fn:
            reg_coeff = hp_conf.regularization_coeff
            applied_fn = self.reg_fn(*args, **kwargs,
                                     theta=self.meta_learner.module,
                                     coeff=reg_coeff)
            return applied_fn

    def perform_backward(self,
                         hp_conf: HyperParameterConfig,
                         inner_learner: torch.nn.Module,
                         model_avg: torch.nn.Module,
                         outer_loss: torch.Tensor,
                         task: Tuple[torch.Tensor, ...],
                         mb_stats: MetaBatchStatistic) -> None:
        """
        Function to perform backward usign the meta-learner, supports both first-order and higher-order learners to
        perform the update. N.B. requires a task to be passed in case of a first-order learner, incase it is required
        to compute meta-gradients.
        Args:
            hp_conf (HyperParameterConfig): Hyperparameter config needed for some first-order learners.
            inner_learner (torch.nn.Module): Task specific module.
            model_avg (torch.nn.Module): Model averaging learner, e.g. for Lazy-MAML, but also for SWA learning.
            outer_loss (torch.Tensor): Loss on query set of a task.
            task (Tuple[torch.Tensor,...]): Task on which the `inner_learner` was trained.
            mb_stats (MetaBatchStatistic): Statistic agg. object, needed for teacher-style meta-learners.

        Returns:

        """
        if self._config.learner_config.first_order:
            # First-order learner needs to be able to merge the gradients before adapting.
            self.meta_learner.merge_grad(outer_loss,
                                         task=task,
                                         loss_fn=self.loss_fn,
                                         inner_learner=model_avg if model_avg else inner_learner,
                                         alpha=hp_conf.task_lr,
                                         subsampler=self.get_task_indices)
        else:
            # Perform backward through the inner loop of the task specific learner, i.e. BaseLearner.
            outer_loss.backward()

    def meta_update(self, scale_batch: float) -> None:
        """
        Perform meta-update, in-place, using meta-gradient (pre-calculated), scaled by the meta-batch to account for the
        meta-batch size during the update.
        :param scale_batch: Float representation to scale for the size of the meta-batch
        :type scale_batch: float
        :return: None
        """
        # Scale meta-gradients according to meta-batch size
        scale_gradient(self.meta_learner, scale_batch)
        # Depending on meta-learner this can be a no-op. Mainly needed for Eigen-Reptile and friends.
        # self.meta_learner.scale_accum()
        # Take step towards the gradient calculated using meta_optimizer. (MAML -> 2nd order gradient)
        # First order regularizers must add gradients in-place in the merge-grad routine.
        self.meta_optimizer.step()


def infer_query(learner: torch.nn.Module, query_X: torch.Tensor, transductive: bool):
    """
    Function to perform predictions on a query sample. Configurable to perform transdictively.
    Args:
        learner (torch.nn.Module): Task specific model to predict labels for.
        query_X (torch.Tensor): Query input to predict labels for.
        transductive (bool): Whether or not to perform transductive learning on query set, known to boost performance of
        Meta-learners that employ statistics such as batch norm.

    Returns:

    """
    if transductive:
        # BN statistics are shared between all the test samples, affected by statistical properties of Query set.
        query_prediction = learner.forward(query_X)
    else:
        # TODO: Use functorch to compute 'efficiently'?
        """
        from functorch.experimental import replace_all_batch_norm_modules_
        # Needs to be remapped to drop the None dimension.
        vmap(make_functional(replace_all_batch_norm_modules_(net))(query_x[:, None])
        """
        query_prediction = torch.cat([learner.forward(torch.unsqueeze(x, dim=0)) for x in query_X])
    return query_prediction


class BaseAlgorithm(AbstractBaseAlgorithm):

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
        # Train on support set.
        for step, (indices_samples, indices_labels) in enumerate(
                self.get_task_indices(processed_task, loss_fn, train=training)):
            # TODO: Decide on how to implement reptile like update
            if isinstance(loss_fn, ContrastiveLoss):
                prediction, loss, gt_loss, _, indices_labels = contrastive_forward(learner, support_X, support_Y,
                                                                                   support_Y_gt, loss_fn,
                                                                                   indices_samples, indices_labels)
            else:
                prediction = learner.forward(support_X[indices_samples])
                loss = loss_fn(prediction, support_Y[indices_labels])
                gt_loss = None  # TODO: Fixme!
            adap_stats.adaptation_losses.append(loss.detach().cpu())
            if gt_loss is not None and training:  # Only iff there is noisy labels provided for set
                adap_stats.adaptation_losses_gt.append(gt_loss.detach().cpu())
            # Reconstruct indexing and original labels.
            acc, gt_acc = self.acc_fn(prediction, support_Y[indices_labels],
                                      support_Y_gt[indices_labels] if support_Y_gt is not None else None)
            adap_stats.adaptation_accuracies.append(acc.detach())
            if gt_acc is not None:  # Only iff there is noisy labels provided for set
                adap_stats.adaptation_accuracies_gt.append(gt_acc.detach())

            if regularizer_loss:
                loss += regularizer_loss(learner, prediction, support_Y[indices_labels])

            learner.adapt(loss, optimizer)
            if training and model_avg:
                model_avg.update_module(learner.module)

        # Evaluate on query set
        if isinstance(loss_fn, ContrastiveLoss):
            if hasattr(self, 'query_sampler'):
                indices_samples, indices_labels = next(self.query_sampler((query_X, torch.vstack([query_Y, query_Y_gt]), None, None), loss_fn, steps=1))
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

        validation_accuracy, validation_accuracy_gt = self.acc_fn(query_prediction, query_Y[indices_labels],
                                                                  query_Y_gt[indices_labels])
        return validation_loss, (validation_accuracy, validation_accuracy_gt), adap_stats

    def train(
            self,
            writer: SummaryWriter,
            device: torch.device = torch.device('cpu'),
            offset: int = 0,
            optim_state=None,
            max_step=None
    ) -> None:
        """
        Training loop to learn using a BaseLearner compatible learner (e.g. Reptile, iMAML, MAML, etc.).
        """
        logging.log(logging.INFO, f'Loss is regularized: {self.reg_fn}')
        lr_scheduler = self._config.get_meta_lr_scheduler(self.meta_optimizer, offset=offset - 1)
        val_best, val_best_gt = torch.zeros((1), device=device), torch.zeros((1), device=device)
        validation_stats = MetaBatchStatistic(device, self._config)
        # Number of training steps outerloop is equal to the number fo batches that we consider
        with tqdm(self.train_loader, total=self._config.training_config.experiment_config.meta_batches,
                  initial=int(offset)) as pbar:
            for batch_id, batch in enumerate(pbar):
                batch_idx = batch_id + offset
                # Clear gradients at beginning of meta-epoch
                self.meta_learner.zero_grad()
                train_mb_stat, inner_optim = self.perform_meta_batch(
                        batch_idx,
                        batch,
                        writer,
                        optim_state,
                        training=True,
                        device=device
                )

                if self._config.learner_config.shared_optim_state:
                    # In case optimizer state sharing is configured, we keep track of the inner-optimizer.
                    optim_state = inner_optim.state_dict()
                if batch_idx > 0 and batch_idx % self._config.training_config.execution_config.save_epoch_interval == 0:
                    # Include inner-optimizer for learners  such as Reptile which share optimizer state between tasks
                    store_checkpoint(self.meta_learner, self.meta_optimizer, inner_optim, self.train_loader, batch_idx,
                                     self._config)

                if batch_idx and batch_idx % self._config.training_config.experiment_config.test_interval == 0:
                    logging.log(logging.INFO, f'Performing meta-testing in round: {batch_idx}')
                    # Clear gradients at beginning of meta-validation
                    self.meta_learner.zero_grad()
                    validation_stats = self.validate(writer=writer, meta_epoch=batch_idx)
                    val_cont, val_gt_cont = validation_stats.query_acc_accum, validation_stats.query_acc_gt_accum
                    val_best, val_best_gt = self.track_best(batch_idx, inner_optim, val_best, val_best_gt, val_cont,
                                                            val_gt_cont)
                update_progress(train_mb_stat, validation_stats, pbar)
                if batch_idx >= self._config.training_config.experiment_config.meta_batches:
                    break
                if lr_scheduler:
                    # Execute lr-scheduler for meta-learner, e.g. Linear (not decay) for Reptile.
                    lr_scheduler.step()

                if max_step is not None and batch_idx > max_step:
                    logging.info(f"Stopping with requested step {max_step}")
                    break
        self.graceful_stop(writer, batch_idx, inner_optim)

    def track_best(self, batch_idx, inner_optim, val_best, val_best_gt, val_cont, val_gt_cont):
        """
        Function to all for tracking and saving a 'best' model based on meta-validation performance.
        Args:
            batch_idx:
            inner_optim:
            val_best:
            val_best_gt:
            val_cont:
            val_gt_cont:

        Returns:

        """

        def check(contender: float, best: float, suffix: str):
            if contender > best:
                store_checkpoint(self.meta_learner, self.meta_optimizer, inner_optim, None,
                                 meta_epoch=batch_idx, config=self._config,
                                 suffix=suffix)
                return best
            return contender

        val_best = check(val_cont, val_best, 'best')
        val_best_gt = check(val_gt_cont, val_best_gt, 'best_gt')
        return val_best, val_best_gt

    def test(self, writer: SummaryWriter, device: torch.device = torch.device('cpu'), logging: bool = True, opt_state = None):
        """
        Testing loop to learn using a BaseLearner compatible learner (e.g. Reptile, iMAML, MAML, etc.).
        """
        # Number of training steps outerloop is equal to the number fo batches that we consider
        accum = 0
        with tqdm(self.test_loader, total=len(self.test_loader)) as pbar:
            # Loop over the 'batch' of tasks, to perform inner-loop optimization over
            for batch_idx, batch in enumerate(pbar):
                test_mb_stat, _ = self.perform_meta_batch(
                        batch_idx,
                        batch,
                        writer,
                        optim_state=opt_state,  # Don't share optimizer state between testing rounds
                        training=False,
                        device=device,
                        logging=logging
                )
                update_progress(test_mb_stat, test_mb_stat, pbar)
                if batch_idx >= self._config.training_config.experiment_config.meta_batches:
                    break
                accum += test_mb_stat.query_acc_accum
                print(accum / (batch_idx + 1))
        if logging:
            self.graceful_stop(writer, batch_idx, inner_optim=None, save=False)

    def perform_meta_batch(
            self,
            meta_batch_id: int,
            batch: Dict[str, torch.Tensor],
            writer: SummaryWriter,
            optim_state: OrderedDict,
            training: bool,
            device: torch.device = torch.device('cpu'),
            logging: bool = True,
            loss_function: Optional[torch.nn.Module] = None
    ) -> Tuple[MetaBatchStatistic, Optional[torch.optim.Optimizer]]:
        """
        Helper function to run a meta-batch, either with training
        Args:
            meta_batch_id (int): Batch index/meta-step that is to be performed.
            batch (Dict[str, Tensor]): training/testing data to use in the batch.
            writer (SummaryWriter): Writer to use to log performance/progress.
            optim_state (torch.optim.Optimizer): Optimizer shared state (if provided) else None. Allows for sharing
                optimizer state between tasks (e.g. for Reptile style learning).
            training (bool): Indication of whether training or testing must be performed.
            device (torch.device): Device object to control movement of data to make that the computation has matching
            devices between tensors.
            logging (bool): Optional kwarg to disable logging of the meta-batch learning (e.g. debugging).
            loss_function (torch.nn.Module): Optional kwarg to overwrite the loss function as passed in the
                configuration, e.g. for debugging and testing.

        Returns: Summary object of meta-batch statistics, and shared optimizer state if provided (FO learners; Reptile).
        """
        hp_conf = self._config.training_config.hyper_param_config
        loss_fn = self.loss_fn if not isinstance(loss_function, torch.nn.Module) else loss_function
        if training:
            # Clear gradients of previous iteration, and destruct computational graph
            self.meta_optimizer.zero_grad()

        # Container class with meta-batch level statistics.
        mb_stats = MetaBatchStatistic(device, self._config, train=training)
        test_inputs, test_targets, train_inputs, train_targets = self.pre_process_meta_batch(batch, device, training)

        # Create regularizer generically (arguments can be added for those other than proximal weight decay).
        regularization_fn = self.applied_loss()

        # Some algorithms require the learner to be slightly modified before learnign, i.e. changing the meta-initialization.
        self.prepare_learner(meta_batch_id)
        # Perform inner-loop steps with meta-batch
        for task_idx, (task) in enumerate(zip(train_inputs, train_targets, test_inputs, test_targets)):
            # task = (train_input, train_target, test_input, test_target)
            inner_learner = self.meta_learner.clone(train=training)
            # In case gradient attribute is used of the meta-learner
            inner_learner.zero_grad()
            # Get model averaging (optional)
            model_avg = self._config.get_average_module(inner_learner.module)

            # Get inner-loop optimizer, is None when performing exact meta-learning
            inner_optim = get_inner_optimizer(self._config, inner_learner, train=training)
            if optim_state and self._config.learner_config.shared_optim_state:
                # Load shared state for Reptile
                inner_optim.load_state_dict(optim_state)
                # Ensure zero-grads
                inner_optim.zero_grad()
            # Perform inner steps + get inner_loss (task adaptation).
            outer_loss, (outer_accuracy, o_acc_gt), adap_stat = self.task_adaptation(
                    inner_learner,
                    inner_optim,
                    loss_fn,
                    task,
                    regularizer_loss=regularization_fn,
                    transductive=True,
                    model_avg=model_avg,
                    training=training,
                    meta_batch_id=meta_batch_id)
            # Accumulate adaptation (inner-loop) losses and query statistics
            mb_stats.merge_task_stat(outer_loss, outer_accuracy, o_acc_gt, adap_stat)
            if training:
                self.perform_backward(hp_conf, inner_learner, model_avg, outer_loss, task, mb_stats)
        scale_batch = 1.0 / float(len(train_inputs))
        mb_stats.scale_stats(scale_batch)
        if training:
            self.meta_update(scale_batch)
        if logging:
            # log_curves(mb_stats, meta_batch_id, writer, train=training)
            log_scalars(mb_stats, meta_batch_id, writer, train=training)
        return mb_stats, inner_optim

    def pre_process_meta_batch(self, batch: List[torch.Tensor], device: torch.device, training: bool):
        """
        Supervised (default) implementation of meta-learner in default (supervised) fashion. Will deconstruct a
        meta-batch into feature and label Tensors, that can be
        Args:
            batch: List of Tensors of a collated batch (assumed Learn2Learn format).
            device: Device to which to move the tensors.
            training: Whether or not evaluation or training parameters are to be used.

        Returns:

        """
        shots = self._config.training_config.experiment_config.shots
        if not training:
            shots = self._config.training_config.experiment_config.test_shots
        # Get train and test data
        train_inputs, train_targets, test_inputs, test_targets = get_splits(
                batch,
                device,
                contrastive=isinstance(self.loss_fn, ContrastiveLoss),
                shots=shots)
        return test_inputs, test_targets, train_inputs, train_targets

    def prepare_learner(self, meta_index):
        """
        Modify learner according to implementation. TO be done with hooks rather than if else.
        Returns:

        """
        if self._config.learner_config.zeroing_config:
            # Assumes that learnere head is linear without non-linearity.
            name, module = list(self.meta_learner.named_modules())[-1]
            if meta_index % self._config.learner_config.zeroing_config.period == 0:
                module.weight.data.copy_(torch.zeros_like(module.weight.data))
                module.bias.data.copy_(torch.zeros_like(module.bias.data))

    def validate(self, writer: SummaryWriter, meta_epoch: int = -1):
        """
        TODO: Merge with test loop and simplify, by passing correct loader/setting.
        Validation loop to learn using a BaseLearner compatible learner (e.g. Reptile, iMAML, MAML, etc.).
        """
        # Number of training steps outerloop is equal to the number fo batches that we consider
        accum = MetaBatchStatistic(torch.device('cuda'), self._config, train=False)
        batch_idx = 0

        # Loop over the 'batch' of tasks, to perform inner-loop optimization over
        for batch_idx, batch in enumerate(self.val_loader):
            test_mb_stat, _ = self.perform_meta_batch(
                    batch_idx,
                    batch,
                    writer,
                    optim_state=None,
                    training=False,
                    device=torch.device('cuda'),
                    logging=False
            )
            accum += test_mb_stat

        accum.scale_stats(1.0 / (batch_idx + 1.0))
        log_scalars(accum, meta_epoch, writer, train=False)
        return accum



class UnsupervisedBaseAlgorithm(BaseAlgorithm):
    """
    Base extention for Unsupervised learners, which assume that unsupervised data is generated through augmenting
    samples
    """

    def pre_process_meta_batch(self, batch: List[torch.Tensor], device: torch.device, training: bool):
        """
        Supervised (default) implementation of meta-learner in default (supervised) fashion. Will deconstruct a
        meta-batch into feature and label Tensors, that can be
        Args:
            batch: List of Tensors of a collated batch (assumed Learn2Learn format).
            device: Device to which to move the tensors.
            training: Wether evaluation or training parameters are to be used, e.g. for Reptile style learners.

        Returns:

        """
        shots = self._config.training_config.experiment_config.shots
        if not training:
            shots = self._config.training_config.experiment_config.test_shots
        # Get train and test data
        train_inputs, train_targets, test_inputs, test_targets = get_unsupervised_splits(
                batch,
                device,
                contrastive=True,
                shots=shots)
        return test_inputs, test_targets, train_inputs, train_targets