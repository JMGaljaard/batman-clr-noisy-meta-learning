"""
Module for shared gradient operation functions. In addition, it provides functionality to utilize a 'leap', i.e.
negative gradient, or update direction, directly as a gradient. Thereby preventing the need to set a negative
step-direction during implementation.
"""
import copy
import logging
from typing import Union, List, Tuple

import torch
from torch import Tensor
from torch.nn import Module


def set_grad(module: torch.nn.Module, module_grad: torch.Tensor) -> None:
    """
    Module to set gradient in-place, e.g. needed for setting gradient manually to utilize default `torch.optim.Optimizer`
    directly without patching behavior.
    Args:
        module (torch.nn.Module):
        module_grad ():

    Returns:

    """
    # If not adapting, we assign the gradient to the meta-module's gradient attribute
    if hasattr(module, 'grad') and module.grad is not None:
        # Add the gradient to the pre-existing gradients, requires zero-ing out gradients after a step.
        # The default learning loop does this as one of the first steps before continuing.
        module.grad += module_grad
    else:
        # Remove gradients after a step.
        module.grad = module_grad



def merge_grad_inplace(learner: Module,
                       grads: Union[List[torch.Tensor], Tuple[torch.Tensor]] = None,
                       alpha: float = 1.0) -> None:
    """
    Function to perform the REPTILE update, uses the gradients of tge the module itself to perform a gradient descent
    step. Requires the 'inner loop' task specific 'gradients' to be stored provided in the 'grads' tensor.

    N.B. this function may raise the UserWarning `grad attribute of a Tensor that is not a leaf Tensor is being accessed`,
    as we may be performing an sgd
    Args:
        learner ():
        alpha (float): Step size to take the gradient. Defaults to 1, depending on how to scale (e.g. for calculating the
        outer meta-update for Reptile.
        grads ():

    Returns:

    """
    parameters: List[Tensor] = list(learner.parameters())
    if len(parameters) != len(grads):
        msg = f'Mismatch between learners parameter set: {len(parameters)}, and gradients {len(grads)} in update'
        logging.log(logging.FATAL, msg=msg)
        raise AssertionError(msg)

    # Perform manual update during process.
    for (learner_module, module_grad) in zip(parameters, grads):
        set_grad(learner_module, alpha * module_grad)

def merge_leap_inplace(learner: Module,
                       grads: Union[List[torch.Tensor], Tuple[torch.Tensor]] = None,
                       alpha: float = 1.0) -> None:
    """
    Function synonymos to apply grad in-place, however, as the leap is in the opposite direction of the gradient,
    we take make the gradient merge take a step in the 'wrong' direction.
    Args:
        learner ():
        alpha (float): Step size to take the gradient. Defaults to 1, depending on how to scale (e.g. for calculating the
        outer meta-update for Reptile.
        grads ():
    Returns: None
    """
    return merge_grad_inplace(learner, grads, alpha=-alpha)


def leap_grad(theta: torch.nn.Module, phi: torch.nn.Module) -> List[torch.Tensor]:
    """
    Function to get the effective gradient step between two parameterizations of DNNs.
    Currently the function assumes that all the modules have learnable parameters.

    Thus calculates grad = phi - theta, the opposite to the step that is taken, phi <- theta - grad

    Args:
        theta (torch.nn.Module): Meta-module, the initialization from which a task-specific module started.
        phi (torch.nn.Module): Task-specific module, the learnt parameterization from the meta-module.

    Returns: List of tensors, representing the gradient step between two modules.

    """
    grad_list = []
    if isinstance(phi, list):
        phi_list = phi
    else:
        phi_list  = phi.parameters()
    for theta_module, phi_module in zip(theta.parameters(), phi_list):
        layer_grad = theta_module.data - phi_module.data
        grad_list.append(layer_grad)

    return grad_list


def scale_gradient(learner: Module, alpha: float) -> None:
    """
    Function to rescale gradients to account for scaling of meta-batches during training. Otherwise, gradient step
    will be too-large as we don't take the empirical (stochastic) gradient estimate. Requires the meta-gradients to be
    merged 'in-place' as otherwise gradient will be None, resulting in unchecked Exceptions.
    Args:
        learner (Module): Meta-learner which meta-gradients needs to be scaled before a step is taken.
        alpha (float): Scaling parameter to adjust the accumulated gradient.

    Returns: None

    """
    for module in learner.parameters():
        module.grad.mul_(alpha)


def apply_grad(model, lr, grads=None, inplace=True):
    """
    Function to manually apply gradient to model. N.B. this does not retain a computational graph and will work on the
    provided model _in place_, when `inplace` was set to True.
    Args:
        model (torch.nn.Module): Module to apply gradient update to
        lr (float): Learning rate or step-size.
        grads (List[torch.Tensor]): List of gradients to apply to model.
        inplace (bool): Whether to apply gradient update in-place, default to True. Otherwise, a deep copy of the
        original model is returned with the gradient directly applied.

    Returns: Updated model with gradient applied.

    """
    work_model = model if inplace else copy.deepcopy(model)
    if grads is not None:
        params = list(work_model.parameters())
        if not (a := len(grads)) == (b := len(list(params))):
            logging.warning(f"Cannot apply gradient update with size mis-match expected {a}, got {b}! Applying "
                            f"partially.")
        for p, g in zip(params, grads):
            if g is not None:
                p.data = - lr * g
    return


def apply_leap(model, lr, leap=None, inplace=True):
    """
    Function to apply a leap (oposite of gradient) to a model). Helper function to prevent sign related errors in
    implementations. See also apply_grad.
    Args:
        model (torch.nn.Module): Module to apply gradient update to
        lr (float): Learning rate or step-size.
        leap (List[torch.Tensor]): List of leap paramters (negative gradients) to apply to model.
        inplace (bool): Whether to apply gradient update in-place, default to True. Otherwise, a deep copy of the
        original model is returned with the gradient directly applied.

    Returns: Updated model with leap applied.
    """
    return apply_grad(model, -lr, leap, inplace)
