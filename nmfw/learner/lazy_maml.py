import copy
from typing import List, Tuple

import torch
from learn2learn import clone_module
from learn2learn.algorithms.maml import maml_update
# noinspection PyProtectedMember
from torch.nn.modules.loss import _Loss

from nmfw.util.dataset.splits import pre_process_task
from nmfw.learner.reptile import OptimizerLearner
from nmfw.util.dataset.target import unfold_target
from nmfw.util.module.grads import merge_grad_inplace, leap_grad


def hf_approx(theta: torch.nn.Module,
              outer_loop_grad: List[torch.Tensor],
              task: Tuple[torch.Tensor, ...],
              loss_fn: _Loss,
              grad: List[torch.Tensor],
              alpha: float,
              delta: float = 0.5) -> List[torch.Tensor]:
    """
    Funtion to estimate the meta-gradient between two parameterizations. Approximates the HVP part of the
    gradient update rule as proposed in HF-MAML between phi_ib and phi_i.
    Args:
        phi_ib (torch.nn.Module): (Task specific) module that is b ahead of phi_i.
        outer_loss (): Loss of query task, to compute meta-gradient with.
        theta (torch.nn.Module): (Meta initialization) module that is b steps behind of phi_i.
        task (tuple): Tuple containing query and test input and labels. Needed to evaluate
        loss_fn (_Loss):
        lr (float): Learning rate for step-size.
        delta (float): HF delta (step-size of approximation) parameter.
        grad (Optional[List[torch.Tensor]]]): Optional gradient list to provide to HF hvp approximation.

    Returns: List of (meta-) gradients.

    """
    test_input, test_target = task

    # Take the module to the opposite side.
    # Take a step into the direction of the outer-loop grad
    merge_grad_inplace(theta, grad, alpha=-delta)
    a = torch.autograd.grad(loss_fn(theta(test_input), test_target),
                            list(theta.parameters()))

    # Undo previous update, and take step in the opposite direction of the outer-loop grad
    merge_grad_inplace(theta, grad, alpha=2.0 * delta)
    b = torch.autograd.grad(loss_fn(theta(test_input), test_target),
                            list(theta.parameters()))

    hf_grad = list()
    for (module_a, module_b, lp_grad) in zip(a, b, outer_loop_grad):
        hf_hvp = alpha / delta * (module_a - module_b)
        module_meta_grad = lp_grad - hf_hvp
        hf_grad.append(module_meta_grad)

    return hf_grad


class LazyMAML(OptimizerLearner):

    def __init__(self,
                 model: torch.nn.Module,
                 lr: float,
                 allow_unused: bool = None,
                 allow_nograd: bool = False,
                 b: int = 3,
                 **kwargs):
        """
        Re-implementation of LazyMAML.
        Args:
            model (torch.nn.Module): Meta learner.
            lr (float): Inner-optimizer learning rate.
            allow_unused (bool): Whether or not to allow unused.
            allow_nograd (bool): Whether or not to allow modules with no gradient.
            b (int): Number of last gradient updates to keep track of.
        """
        super().__init__(model)
        self.lr = lr
        self.allow_unused = allow_unused
        self.allow_nograd = allow_nograd
        self._b = b

    def merge_grad(self, outer_loss, exact=True, **kwargs) -> None:
        """
        Function to 'merge' gradients of the backward process.
        Args:
            loss ():
            **kwargs ():

        Returns:

        """
        # Get the task from keyword args
        # (train_input, train_target, test_input, test_target) = kwargs['task']
        # Unpack the task to compute the teacher models meta-gradient
        (train_input, train_target, test_input, test_target) = pre_process_task(kwargs['task'],
                                                                                kwargs['loss_fn'])
        train_target, train_target_gt = unfold_target(train_target)
        test_target, test_target_gt = unfold_target(test_target)
        task_module = kwargs['inner_learner']
        loss_fn = kwargs['loss_fn']
        alpha = kwargs['alpha']

        # If no gradient is provided,
        lp_grads = leap_grad(self.module, task_module)
        if not exact:
            # HF-approximation task
            outer_loop_grad = torch.autograd.grad(outer_loss,
                                                  task_module.parameters())

            # Provide clone of meta-module to perform calculations with.
            meta_gradient = hf_approx(clone_module(self.module),
                                      list(outer_loop_grad),
                                      (test_input, test_target),
                                      loss_fn,
                                      lp_grads,
                                      alpha)

            merge_grad_inplace(self.module, meta_gradient, self.lr)
        if exact:
            # l2l clone to keep track of history for autograd
            teacher = clone_module(self.module)
            dummy_loss = loss_fn(teacher(train_input), train_target, train_target_gt)
            t_grads = torch.autograd.grad(dummy_loss, teacher.parameters(),
                                          retain_graph=True,
                                          create_graph=True,
                                          allow_unused=True)
            for t_grad, lp_grad in zip(t_grads, lp_grads):
                t_grad.data.copy_(lp_grad.data)
            maml_update(teacher, 1.0, t_grads)

            teacher_loss = loss_fn(teacher(test_input), test_target, test_target_gt)
            teacher_loss.backward()
            return teacher

    # noinspection PyMethodMayBeStatic
    def adapt(self,
              loss,
              optimizer) -> None:
        """
        Adapatation using normal backward call, iMAML does not require keeping track of inner-loop steps and gradients
        for meta-gradient.
        Args:
            loss ():
        Returns:

        """
        loss.backward()
        optimizer.step()

    def clone(self, allow_unused: bool = None,
              allow_nograd: bool = False,
              b: int = None,
              train: bool=True):
        """
        Function to clone the meta-learner to perform inner-loop optimization.
        Args:
            allow_unused ():
            allow_nograd ():
            b ():

        Returns:

        """
        allow_unused = self.allow_unused or allow_unused
        allow_nograd = self.allow_nograd or allow_nograd
        b = b or self._b
        # We want a detached copy of the module
        return LazyMAML(copy.deepcopy(self.module),
                        self.lr,
                        allow_unused=allow_unused,
                        allow_nograd=allow_nograd,
                        b=b)
