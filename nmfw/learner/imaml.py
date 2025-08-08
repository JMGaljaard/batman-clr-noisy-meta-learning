import copy
import torch
from torch.nn import Module
from typing import Iterable

from nmfw.learner.contrastive import contrastive_forward, ContrastiveLoss
from nmfw.learner.reptile import OptimizerLearner
from nmfw.util.dataset.splits import pre_process_task
from nmfw.util.dataset.target import unfold_target
from nmfw.util.module import unflatten_tensor
from nmfw.util.module.grads import merge_grad_inplace


def hvp(x: torch.Tensor, params: Iterable[torch.Tensor], in_grad: torch.Tensor, lmbda: float = 100.0, retain_graph=False):
    """
    Compute hessian vector product using double backward on phi_k (i.e. Task specific parameters of size k).
    Args:
        v (torch.Tensor): 1-d (flat) vector to perform HVP with.
        model (torch.nn.Module): Model/parameters wrt. to which the HVP needs beens to be computed.

    Returns: Detached flat HVP wrt model and v.

    """
    # Get derivative wrt. grad \cdot v, resulting in hvp, retain graph as we must do this backward cg_iter times.
    # Requires graph to be retained.
    # Caluclate HVP w.r.t. provided jacobian of gradient w.r.t. outputs.
    # Equivalent to torch.autograd.grad(in_grad.dot(x), params, retain_graph=retain_graph)
    h = torch.autograd.grad(in_grad, params, grad_outputs=x, retain_graph=retain_graph)
    # Perform detach to prevent higher-order gradients in next iteration. Reshape in case tensors are non-contiguous
    h = torch.cat([g.reshape(-1) for g in h])
    return h / lmbda + x


def eval_matrix_fn(model: torch.nn.Module,
                   inner_grad: torch.Tensor,
                   lam: float = 1.0,
                   regularizer_const: float = 1.0,
                   damp: float = 100.0):
    """
    Curried application of evaluation function. Allows scope to be re-used in inner evaluation function
    Args:
        model (torch.nn.Module): Meta-learner model.
        inner_grad (torch.Tensor): (Flat) Inner-gradient of task-specific learner, requires `create_graph` for
        computations of Hessian Vector Product.
        lam (float): Lambda coefficient for evaluation.
        regularizer_const (float): Constant for regularization
        damp (float): Dampening factor for calculation.

    Returns: Curried function that takes a vector for evaluation.

    """
    grad_scale = (1.0 + regularizer_const)
    hvp_scale = (lam + damp)
    def eval_fn(v):
        """
        Curried evaluation function, uses the scope outside to prevent the need to pass parameters each time.
        Args:
            v:

        Returns:

        """
        # Retrain graph to allow for re-use fo the inner-gradients computational graph.
        Av = (grad_scale * v) + (hvp(v, model.parameters(), inner_grad, retain_graph=True) / hvp_scale)
        return Av

    return eval_fn


def perform_cg(eval_fn, b, steps, residual_tolerance: float =1e-5):
    """
    Implementation of Conjugate Gradient method based on the implementation by Rajesahwan et al. Used for iMAML
    implementation. Requires pre-initialized (curried) evaluation function to be passed for estimation of meta-gradient.
    Args:
        eval_fn (Callable):
        b (torch.Tensor): (Flat) outer-gradient vector.
        steps (int): Number of CG iterations to perform approximation with.
        residual_tolerance (float): Tolerance to error, default set to (1e-5). Note that a value for vector norm
            checking (hypergrad) should be squared.

    Returns: Approximation of the meta-gradient (flattened).

    """
    x = torch.zeros_like(b)
    r = b.clone().detach() - eval_fn(x)
    p = r.clone().detach()
    rTr = r.dot(r)

    for step in range(steps):
        Ap = eval_fn(p)

        alpha = rTr / (p.dot(Ap))

        x = x + alpha * p
        r = r - alpha * Ap

        new_rTr  = r.dot(r)
        beta = new_rTr / rTr

        p = r + beta * p
        rTr = new_rTr
        if rTr < residual_tolerance:
            break
    return x


class IMAML(OptimizerLearner):

    def __init__(self,
                 model: torch.nn.Module,
                 lr: float,
                 **kwargs):
        """
        Function that **mostly** works similar to MAML, however, with the additional first_order argument.
        This argument allows to set **which** modules are meta-learned during the training process.
        As such, this is provides the **generalized** functionality of BOIL and ANIL, in addition it allows for
        custom implementations with partial, or even random selection of first order and second order parameters.
        Args:
            model ():
            lr ():
            allow_unused ():
            allow_nograd ():
        """
        super().__init__(model)
        self.lr = lr

    def merge_grad(self, loss, **kwargs) -> None:
        loss_fn = kwargs['loss_fn']
        support_sampler = kwargs['subsampler']


        (support_X, support_Y, _, _) = processed_task = pre_process_task(kwargs['task'], loss_fn)
        support_Y, support_Y_gt = unfold_target(support_Y)
        inner_learner = kwargs['inner_learner']

        # Get outer-gradient, need vector only.
        parameters = list(inner_learner.parameters())
        outer_grad = torch.nn.utils.parameters_to_vector(torch.autograd.grad(loss, parameters))

        # Evaluate on support set.
        if isinstance(loss_fn, ContrastiveLoss):
            (indices_samples, indices_labels) = next(support_sampler(processed_task, loss_fn, steps=1))
            _, inner_loss, _, _, _ = contrastive_forward(inner_learner, support_X, support_Y, support_Y_gt, loss_fn, indices_samples, indices_labels)
        else:
            inner_loss = loss_fn(inner_learner(support_X), support_Y)




        inner_grad = torch.nn.utils.parameters_to_vector(torch.autograd.grad(inner_loss, parameters, create_graph=True))
        # Compute Inverse hessian product using CG
        eval_fn = eval_matrix_fn(inner_learner, inner_grad)
        meta_grad = perform_cg(eval_fn, outer_grad, steps=5, residual_tolerance=1e-10)

        # Merge gradients in-place in the meta-learner's module, updating/setting the value to the CG value.
        merge_grad_inplace(self.module, unflatten_tensor(meta_grad, module=inner_learner))

    def clone(self, train: bool = True) -> Module:
        return IMAML(copy.deepcopy(self.module), self.lr)
