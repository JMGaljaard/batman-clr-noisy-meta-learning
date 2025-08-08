from __future__ import annotations

import copy
import logging
import torch
from learn2learn import update_module
from torch.nn import Module
from typing import Optional

from nmfw.learner.reptile import OptimizerLearner
from nmfw.util.module.grads import merge_grad_inplace


class FoMAML(OptimizerLearner):
    """
    Implementation of REPTILE learning algorithm, as first-order approximation of Model-Agnostics Meta-Learning
    (Finn et al., 2017). Performs steps in the direction of the different manifolds of the learners.

    Current implementation effectively behaves as learner as First-Order MAML, with a custom call to perform
    backward phase.
    """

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

        # Calculate the Reptile update gradient as a leap towards the inner_learner parameterization
        grad = torch.autograd.grad(loss, inner_learner.parameters())
        # Perform in-place update of the weights using the gradients provided, or the ones stored in the outer
        # loop learners grads.


        merge_grad_inplace(self.module, grad)

    def __init__(self,
                 model,
                 lr,
                 **kwargs):
        super(FoMAML, self).__init__(model)
        self.lr = lr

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
            torch.autograd.backward(loss)
            optimizer.step()
        else:
            self.module.zero_grad()
            grads = torch.autograd.grad(loss, self.module.parameters())
            params = list(self.module.parameters())
            if grads is not None:
                if not len(list(params)) == len(grads):
                    msg = f'Parameters, gradients, lrs have different length. ({len(params)}):({len(grads)}):({len(grads)})'
                    logging.log(logging.WARNING, msg)
                    raise Exception(msg)
                for p, g in zip(params, grads):
                    if g is not None:
                        p.update = - self.lr * g
            return update_module(self.module)

    def clone(self, allow_unused: Optional[bool] = None, allow_nograd: Optional[bool] = None,
              train: bool = True) -> Module:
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

        return FoMAML(copy.deepcopy(self.module), lr=self.lr)
