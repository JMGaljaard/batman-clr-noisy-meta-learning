from collections import OrderedDict
from typing import Union, Optional, Tuple, Callable, Dict

import numpy as np
import opacus as opacus
import tensorboardX as tensorboardX
import torch

# from functorch import make_functional_with_buffers, grad, vmap

from nmfw.algorithm.base import infer_query, BaseAlgorithm
from nmfw.learner import OptimizerLearner
from nmfw.util.dataset import unfold_target, get_split
from nmfw.util.experiment import AdaptationStatistics, MetaBatchStatistic, get_inner_optimizer, log_curves, log_scalars
from nmfw.util.module import AverageModule, accuracy, unflatten_tensor
from nmfw.util.module.grads import merge_grad_inplace


def process_eigenvector(a, b, m_bar, q, p, W):
    """
    Function to process the eigenvector of Eigen Reptile.
    Args:
        a ():
        b ():
        m_bar ():
        q ():
        p ():
        W ():

    Returns:

    """
    accum = torch.sum(a.detach())
    max_eig_val_indx = torch.argsort(a, descending=False)[0]
    eig_vec = (W.T @ b[max_eig_val_indx]).detach()
    # Get ||e_1||_2^2 = 1,  normalize the eigenvector of the weights
    eig_vec /= torch.linalg.vector_norm(eig_vec)
    # Get corresponding eigenvalue
    eig_val = a[max_eig_val_indx].detach()
    return eig_val, eig_vec, accum

def get_eigen(_weight_list):
    # Center around the mean value
    q, p = _weight_list.shape
    m_bar = torch.mean(_weight_list, dim=0)
    _weight_list -= m_bar.repeat(q, 1)
    # Construct scatter matrix from weights, this is a symmetric real matrix by construction.
    A = _weight_list @ _weight_list.T
    # As A is constructed symmetricly, use eigh. Otherwise, we get dtype=ComplexFloat128
    # Otherwise take real component of eig and cast to Float64
    a, b = torch.linalg.eigh(A)

    return a, b, m_bar, q, p, _weight_list

def parallel_sample_grad(module, loss_fn, reg_loss_fn, X, Y, Y_gt = None):
    """
    Get per-sample gradients as per description of https://pytorch.org/functorch/stable/notebooks/per_sample_grads.html.
    N.B. that this does not allow for unpatched batchnorm modules, due to the implementation of vmap from functorch.
    This extention allows to keep track of the relevant per-sample statistics that can be used for logging.
    Args:
        module (torch.nn.Module): Learner module to calculate per-sample gradients for.
        loss_fn (torch.nn._Loss): Loss function to parallelize on the predictions.
        X (torch.Tensor):
        Y (torch.Tensor):
    :return: Per-sample gradient, its loss, its ground truth loss, accuracy (1/0), and ground-truth accuracy (0/1).
    """

    fmodel, params, buffers = make_functional_with_buffers(module)

    def compute_loss_stateless_model(params, buffers, sample, target, target_gt = None):
        """
        Curried function that allows to compute the vmapped gradient and corresponding statistics in a per-sample
        fashion.
        Args:
            params:
            buffers:
            sample:
            target:
            target_gt:

        Returns:

        """
        batch = sample.unsqueeze(0)
        targets = target.unsqueeze(0)
        gt_loss = torch.tensor(0.0, device='cuda')

        predictions = fmodel(params, buffers, batch)
        if target_gt is not None:
            gt_loss = loss_fn(predictions.detach(), target_gt.unsqueeze(0)).detach()
        loss = loss_fn(predictions, targets)
        if reg_loss_fn is not None:
            # in case iMAML is used
            loss += reg_loss_fn(params, predictions, targets)
        # Return 4 auxiliary values.
        return loss, (loss.detach(), gt_loss, *accuracy(predictions, targets, target_gt[None] if target_gt is not None else None))
    # Computes gradient w.r.t first element that is returned, i.e. the per-sample loss. The rest gets accumulated during the
    # vmap operation, afterwards requiring to be aggregated.
    ft_compute_grad = grad(compute_loss_stateless_model, has_aux=True)
    if Y_gt is not None:
        ft_compute_sample_grad = vmap(ft_compute_grad, in_dims=(None, None, 0, 0, 0))
        return ft_compute_sample_grad(params, buffers, X, Y, Y_gt)
    else:
        ft_compute_sample_grad = vmap(ft_compute_grad, in_dims=(None, None, 0, 0))
        return ft_compute_sample_grad(params, buffers, X, Y)


class DecompositonInnerLearner(BaseAlgorithm):

    # TODO: Figure out how to apply to MAML itself, potentially like lazy-maml , by constructing a vacous forward-backward
    # to create a graph.
    def task_adaptation(self,
                        learner: Union[OptimizerLearner],
                        optimizer: Optional[torch.optim.Optimizer],
                        loss_fn: torch.nn.modules.loss._Loss,
                        task: Tuple[torch.Tensor, ...],
                        regularizer_loss: Optional[Callable] = None,
                        transductive: bool = True,
                        model_avg: Optional[AverageModule] = None,
                        training: bool = True,
                        meta_batch_id: int = -1) \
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
            regularizer_loss (_Loss): Loss function to use to regularize the task adaptation (inner loop) process.
            transductive (bool): By default the experiments are transductive, will change in a future commit.
            model_avg (AverageModule): Average incase inner-loop SWA learning is performed.
            training (bool): Whether a 'training' approach or 'testing' approach needs to be taken, i.e. whether the
            meta-gradient needs to be calculated.

        Returns: (Final) accuracy on support set, (Final) ground truth accuracy on support set (when performing noisy
        experiments), Accuracy on query set, Groundtruth accuracy on query set, (Final) loss on support set, inner_optim

        """
        # Unpack training task for task specific model.
        (support_X, support_Y, query_X, query_Y) = task
        support_Y, support_Y_gt = unfold_target(support_Y)
        query_Y, query_Y_gt = unfold_target(query_Y)

        adap_stats = AdaptationStatistics()
        #
        # optimizer.load_state_dict(state_dict)
        # Train on query set.
        for step, indices in enumerate(self.get_task_indices(task)):
            sample_grads, (loss, loss_gt, acc, gt_acc) = parallel_sample_grad(opacus.validators.ModuleValidator.fix(learner)
                                                                              , loss_fn, regularizer_loss,
                                                                              support_X[indices],
                                                                              support_Y[indices], support_Y_gt[
                                                                                  indices] if support_Y_gt is not None else None)
            # Note that this may explode memory, e.g. when many samples are provided.
            grad_matrix = torch.empty((25, sum(p.numel() for p in learner.parameters() if p.requires_grad)),
                                      device='cuda')
            offset = 0
            for indx, module_grad in enumerate(sample_grads):
                params = module_grad[0].numel()
                grad_matrix[:, offset:offset + params] = torch.flatten(module_grad.contiguous(), start_dim=1)
                offset += params
                del module_grad
            del sample_grads
            if meta_batch_id < 40:
                merge_grad_inplace(learner.module, unflatten_tensor(torch.mean(grad_matrix, dim=0),
                                               shape_list=[mod.data.shape for mod in learner.parameters()],
                                               module=None))
            else:
                # test_grad = torch.empty((25, sum(p.numel() for p in learner.parameters() if p.requires_grad)),
                #                         device='cuda')
                # samples = np.random.choice(np.arange(25), size=(25, 7))
                # for indx, sample in enumerate(samples):
                #     test_grad[indx] = torch.mean(grad_matrix[sample], dim=0)
                # grad_matrix=test_grad
                # Note: Compute the adaptation itself, can't implement like an optimizer in pytorch, as it assumes a single
                # Gradient being passed to the element.
                # Get eigen-decomposition of adaptation process
                a, b, batch_grad, q, p, _ = get_eigen(grad_matrix)
                # Get largest eigen vector, rather than selecting largest at the end.
                e_val, e_vec, eigen_val_sum = process_eigenvector(a, b, batch_grad, q, p, grad_matrix)
                # Restore per_grad matrix, by adding average to back to the weights
                # grad_matrix += batch_grad.repeat(q, 1)
                le = torch.mean(torch.abs(grad_matrix @ e_vec))
                # Approximate direction matrix
                # Eigen reptile to take step towards the direction in case of opposing directions.
                if torch.dot(e_vec, batch_grad) < 0:
                    e_vec *= -1

                rel_contr_max_eig = e_val / eigen_val_sum

                decomposed_grad = unflatten_tensor(e_vec,
                                                   shape_list=[mod.data.shape for mod in learner.parameters()],
                                                   module=None)

                del grad_matrix, a, b, q, p, batch_grad, e_vec
                # Approach one, only support LazyMAML, Reptile, iMAML, etc.
                # fixme: test whether setting to the ordinary gradient woudl actually work
                merge_grad_inplace(learner.module, decomposed_grad, rel_contr_max_eig * le)

            optimizer.step()
            # del rel_contr_max_eig, decomposed_grad
            # torch.cuda.empty_cache()
            adap_stats.adaptation_accuracies.append(float(torch.mean(acc.detach())))
            if gt_acc is not None: # Only iff there is noisy labels provided for set
                adap_stats.adaptation_accuracies_gt.append(float(torch.mean(gt_acc.detach())))

            adap_stats.adaptation_losses.append(torch.mean(loss.detach()).cpu())
            if gt_acc is not None: # Only iff there is noisy labels provided for set
                adap_stats.adaptation_losses_gt.append(torch.mean(loss_gt.detach()).cpu())
            if training and model_avg:
                model_avg.update_module(learner.module)
        # Evaluate on query set.
        query_prediction = infer_query(learner, query_X, transductive)

        validation_loss = loss_fn(query_prediction, query_Y)
        # TODO: loss on ground truth?
        validation_accuracy, validation_accuracy_gt = accuracy(query_prediction, query_Y, query_Y_gt)
        return validation_loss, (validation_accuracy.detach(), validation_accuracy_gt.detach()), adap_stats

    def perform_meta_batch(self,
                           meta_batch_id: int,
                           batch: Dict[str, torch.Tensor],
                           writer: tensorboardX.SummaryWriter,
                           optim_state: OrderedDict,
                           training: bool,
                           device: torch.device = torch.device('cpu')) \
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
        hp_conf = self._config.training_config.hyper_param_config
        # Clear gradients of previous iteration, and destruct computational graph
        self.meta_optimizer.zero_grad()

        # Container class with meta-batch level statistics.
        mb_stats = MetaBatchStatistic(device, self._config, train=training)

        # Get train and test data
        train_inputs, train_targets = get_split('train', batch, device)
        test_inputs, test_targets = get_split('test', batch, device)

        # Create regularizer generically (arguments can be added for those other than proximal weight decay).
        regularization_fn = self.applied_loss()

        # Perform inner-loop steps with meta-batch
        for task_idx, (train_input, train_target, test_input, test_target) in enumerate(
                zip(train_inputs, train_targets, test_inputs, test_targets)):
            task = (train_input, train_target, test_input, test_target)
            inner_learner = self.meta_learner.clone()
            # In case gradient attribute is used of the meta-learner
            inner_learner.zero_grad()
            # Get model averaging (optional)
            model_avg = self._config.get_average_module(inner_learner.module)

            # Get inner-loop optimizer, is None when performing exact meta-learning
            inner_optim = get_inner_optimizer(self._config, inner_learner)
            if optim_state and self._config.learner_config.shared_optim_state:
                # Load shared state for Reptile
                inner_optim.load_state_dict(optim_state)
            # Perform inner steps + get inner_loss (task adaptation).
            outer_loss, (outer_accuracy, o_acc_gt), adap_stat = self.task_adaptation(
                inner_learner,
                inner_optim,
                self.loss_fn,
                task,
                regularizer_loss=regularization_fn,
                transductive=True, # TODO: Perform/transitipon to non-transductive learning.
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

        log_curves(mb_stats, meta_batch_id, writer, train=training)
        log_scalars(mb_stats, meta_batch_id, writer, train=training)
        return mb_stats, inner_optim


class DecompositonInnerLearner(BaseAlgorithm):

    def task_adaptation(self,
                        learner: Union[OptimizerLearner],
                        optimizer: Optional[torch.optim.Optimizer],
                        loss_fn: torch.nn.modules.loss._Loss,
                        task: Tuple[torch.Tensor, ...],
                        regularizer_loss: Optional[Callable] = None,
                        transductive: bool = True,
                        model_avg: Optional[AverageModule] = None,
                        training: bool = True,
                        meta_batch_id:int = -1) \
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
            regularizer_loss (_Loss): Loss function to use to regularize the task adaptation (inner loop) process.
            transductive (bool): By default the experiments are transductive, will change in a future commit.
            model_avg (AverageModule): Average incase inner-loop SWA learning is performed.
            training (bool): Whether a 'training' approach or 'testing' approach needs to be taken, i.e. whether the
            meta-gradient needs to be calculated.

        Returns: (Final) accuracy on support set, (Final) ground truth accuracy on support set (when performing noisy
        experiments), Accuracy on query set, Groundtruth accuracy on query set, (Final) loss on support set, inner_optim

        """
        # Unpack training task for task specific model.
        (support_X, support_Y, query_X, query_Y) = task
        support_Y, support_Y_gt = unfold_target(support_Y)
        query_Y, query_Y_gt = unfold_target(query_Y)

        adap_stats = AdaptationStatistics()
        #
        # optimizer.load_state_dict(state_dict)
        # Train on query set.
        for step, indices in enumerate(self.get_task_indices(task)):
            sample_grads, (loss, loss_gt, acc, gt_acc) = parallel_sample_grad(opacus.validators.ModuleValidator.fix(learner)
                                                                              , loss_fn, regularizer_loss,
                                                                              support_X[indices],
                                                                              support_Y[indices], support_Y_gt[
                                                                                  indices] if support_Y_gt is not None else None)
            # Note that this may explode memory, e.g. when many samples are provided.
            grad_matrix = torch.empty((len(indices), sum(p.numel() for p in learner.parameters() if p.requires_grad)),
                                      device='cuda')
            offset = 0
            for indx, module_grad in enumerate(sample_grads):
                params = module_grad[0].numel()
                grad_matrix[:, offset:offset + params] = torch.flatten(module_grad.contiguous(), start_dim=1)
                offset += params
                del module_grad
            del sample_grads
            if meta_batch_id < 20 or step < 2:
                merge_grad_inplace(learner.module, unflatten_tensor(torch.mean(grad_matrix, dim=0),
                                               shape_list=[mod.data.shape for mod in learner.parameters()],
                                               module=None))
            else:
                # Note: Compute the adaptation itself, can't implement like an optimizer in pytorch, as it assumes a single
                # Gradient being passed to the element.
                # Get eigen-decomposition of adaptation process
                a, b, batch_grad, q, p, _ = get_eigen(grad_matrix)
                # Get largest eigen vector, rather than selecting largest at the end.
                e_val, e_vec, eigen_val_sum = process_eigenvector(a, b, batch_grad, q, p, grad_matrix)
                # Restore per_grad matrix, by adding average to back to the weights
                grad_matrix += batch_grad.repeat(q, 1)
                le = torch.mean(torch.abs(grad_matrix @ e_vec))
                # Approximate direction matrix
                # Eigen reptile to take step towards the direction in case of opposing directions.
                if torch.dot(e_vec, batch_grad) < 0:
                    e_vec *= -1

                rel_contr_max_eig = e_val / eigen_val_sum
                decomposed_grad = unflatten_tensor(e_vec * le,
                                                   shape_list=[mod.data.shape for mod in learner.parameters()],
                                                   module=None)

                del grad_matrix, a, b, q, p, batch_grad, e_vec
                # Approach one, only support LazyMAML, Reptile, iMAML, etc.
                # fixme: test whether setting to the ordinary gradient woudl actually work
                merge_grad_inplace(learner.module, decomposed_grad, 1.0)
            if optimizer:
                optimizer.step()
            # del rel_contr_max_eig, decomposed_grad
            # torch.cuda.empty_cache()
            adap_stats.adaptation_accuracies.append(float(torch.mean(acc.detach())))
            if gt_acc is not None: # Only iff there is noisy labels provided for set
                adap_stats.adaptation_accuracies_gt.append(float(torch.mean(gt_acc.detach())))

            adap_stats.adaptation_losses.append(torch.mean(loss.detach()).cpu())
            if gt_acc is not None: # Only iff there is noisy labels provided for set
                adap_stats.adaptation_losses_gt.append(torch.mean(loss_gt.detach()).cpu())
            if training and model_avg:
                model_avg.update_module(learner.module)
        # Evaluate on query set.
        query_prediction = infer_query(learner, query_X, transductive)

        validation_loss = loss_fn(query_prediction, query_Y)
        # TODO: loss on ground truth?
        validation_accuracy, validation_accuracy_gt = accuracy(query_prediction, query_Y, query_Y_gt)
        return validation_loss, (validation_accuracy.detach(), validation_accuracy_gt.detach()), adap_stats