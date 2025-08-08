import copy
from math import floor

from typing import Optional, List

import torch
from torch.nn import Module

from nmfw.learner.reptile import Reptile
from nmfw.util.module.grads import apply_leap, merge_leap_inplace
from nmfw.util.module.mappings import flatten_data, unflatten_tensor
import torch.nn.functional as F

def test_teacher_performance(outer: Module, inner: Module, teacher_leap: List[torch.Tensor], step_size: float):
    teacher = copy.deepcopy(outer.module)
    for module, leap in zip(outer.parameters(), teacher_leap):
        module.data += step_size * leap

    # TODO: test performance between learner and teacher module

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
    max_eig_val_indx = torch.argsort(a, descending=True)[0]
    eig_vec = F.normalize((W.T @ b[max_eig_val_indx]), dim=0, p=2).detach()
    # Get ||e_1||_2^2 = 1,  normalize the eigenvector of the weights
    # Get corresponding eigenvalue
    eig_val = a[max_eig_val_indx].detach()
    return eig_val, eig_vec, accum


class EigenReptile(Reptile):
    """
    Implementation of Eigen-Reptile learning algorithm, as first-order approximation of Model-Agnostics Meta-Learning
    (Finn et al., 2017). Performs steps in the direction of the different manifolds of the learners.

    Current implementation effectively behaves as learner as First-Order MAML, with a custom call to perform
    backward phase.
    """

    def scale_accum(self):
        for module in self.module.parameters():
            if hasattr(module, 'grad') and module.grad is not None:
                # Add the gradient to the pre-existing gradients, requires zero-ing out gradients after a step.
                # The default learning loop does this as one of the first steps before continuing.
                module.grad *= self._le_accum

    def merge_grad(self, loss: torch.Tensor, **kwargs) -> None:
        """
        Function to merge gradients of inner-loop in outer-loop model, to allow for quicker recovery of memory during
        training. Gradients will be calcuated as a step towards the inner-learners parameterization, and added to the
        outer-learners (self) gradient. That way, the outer-loop optimizer can take steps, without having to manually
        calculate the gradient updates.

        N.B. This function must always be called on the meta-learner itself. It is not assumed to be called on the
        inner-learner, hence it must be provided as a kwarg.
            module (BaseLearner): BaseLearner, reptile or otherwise, to use to take a step towards.
            meta_batch_size (int): Number of meta-batch, to rescale the parameter

        Returns:
        """
        # Get the task specific model
        inner_learner = kwargs['inner_learner']
        jilu_copy = torch.clone(inner_learner._weight_list)

        # Get eigen-decomposition of adaptation process
        a, b, m_bar, q, p, W = get_eigen(inner_learner._weight_list)
        # Get largest eigen vector, rather than selecting largest at the end.
        e_val, e_vec, eigen_val_sum = process_eigenvector(a, b, m_bar, q, p, W)

        # Calculate the overlap with the inner steps with the eigen vector
        le = sum(torch.abs(torch.dot(jilu_copy[i+1] - jilu_copy[i], e_vec)) for i in range(self._inner_step))
        self._le_accum += le
        n_half = floor((self._inner_step + 1) / 2)
        # Approximate direction matrix
        V_dir = torch.mean(jilu_copy[n_half:] - jilu_copy[:n_half], dim=0)
        # Eigen reptile to take step towards the direction in case of opposing directions.
        #
        if torch.dot(e_vec, V_dir) < 0:
            e_vec *= -1
        rel_contr_max_eig = e_val / eigen_val_sum
        e_leap = unflatten_tensor(e_vec, shape_list=inner_learner._dims, module=None)
        merge_leap_inplace(self.module, e_leap, rel_contr_max_eig)

        teacher = copy.deepcopy(self.module)
        teacher.zero_grad()
        # Get 'teacher
        apply_leap(teacher, rel_contr_max_eig, e_leap)

        return teacher

    def __init__(self,
                 model,
                 lr,
                 weight_list: Optional[torch.Tensor] = None,
                 dims: Optional = None,
                 config = None,
                 inner_steps: int = None):
        super(EigenReptile, self).__init__(model, lr)
        self.lr = lr
        self._weight_list = weight_list
        if config:
            self._inner_step = config.training_config.hyper_param_config.inner_loop_steps
        else:
            self._inner_step = inner_steps
        self._dims = dims
        self._le_accum = torch.zeros(1, device='cuda')

    def adapt(self,
              loss,
              optimizer: torch.optim.Optimizer, **kwargs) -> None:
        """
        Takes a gradient step on the loss and updates the cloned parameters in place.
        **Arguments**
        * **loss** (Tensor) - Loss to minimize upon update.
        * **allow_unused** (bool, *optional*, default=None) - Whether to allow differentiation
            of unused parameters. Defaults to self.allow_unused.
        * **allow_nograd** (bool, *optional*, default=None) - Whether to allow adaptation with
            parameters that have `requires_grad = False`. Defaults to self.allow_nograd.
        """
        if optimizer:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if self._weight_list is not None:
                # Keep track of parameterization
                self._weight_list[self._inner_step + 1] = flatten_data(self.module)[0].detach().clone()
                self._inner_step += 1
        else:
            raise NotImplementedError("Provide inner-loop optimizer in configuration file.")


    def clone(self, allow_unused: Optional[bool] = None, allow_nograd: Optional[bool] = None,
              clear_accum = True, train=True) -> Module:
        """
        **Description**
        Returns self by default, as Reptile interleaves the update on the different learners.
        For more information, refer to learn2learn.clone_module().
        **Arguments**
        * **first_order** (bool, *optional*, default=None) - Whether the clone uses first-
            or second-order updates. Defaults to self.first_order.
        * **allow_unused** (bool, *optional*, default=None) - Whether to allow differentiation
        of unused parameters. Defaults to self.allow_unused.
        * **allow_nograd** (bool, *optional*, default=False) - Whether to allow adaptation with
            parameters that have `requires_grad = False`. Defaults to self.allow_nograd.
        """
        if clear_accum:
            # Clear own _le_accum if requested
            self._le_accum *= 0
        flat_module, dims = flatten_data(self.module)
        if train:
            weight_list = torch.zeros((self._inner_step + 1, len(flat_module)), device='cuda')
            weight_list[0] = flat_module.detach().clone()
        else:
            # For testing we don't need to keep track of progress.
            weight_list = None
        return EigenReptile(copy.deepcopy(self.module),
                            lr=self.lr,
                            weight_list=weight_list,
                            dims=dims,
                            inner_steps=0)
