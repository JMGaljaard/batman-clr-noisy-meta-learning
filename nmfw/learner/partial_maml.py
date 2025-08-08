from __future__ import annotations

import copy
import logging
from copy import deepcopy
from typing import List, Union, Optional

import torch
from learn2learn import update_module, clone_module
from learn2learn.algorithms.base_learner import BaseLearner
from torch import Tensor
from torch.nn import Module, Parameter


def partial_update(model: Module,
                   lr_l: Union[float, List[float]],
                   grads: Optional[List[Tensor]] = None) -> Module:
    """
    **Description**

    Performs a (partial) MAML update on model using grads and a list of module specific learning rates.
    The implementation is based on `learn2learn`'s re-routing of Python objects, only using a module specific learning
    rate to implement ANIL and BOIL generically.

    NOTE: The model itself is updated in-place (no deepcopy), but the
          parameters' tensors are not (using learn2learn's `update_module` functionality).

    **Arguments**

    * **model** (Module) - The deep neural network to implement. * **lr_l** (float, List[float]) - The list of (or
    constant) learning rate(s)  to be used for the different modules. Providing a constant (float) will effectively
    be equivalent to an ordinary MAML update.
    * **grads** (list, *optional*, default=None) - A list of gradients for each parameter of the model. If None, will
    use the gradients in .grad attributes.

    **Example**
    ~~~python
    partial_maml = distilgrad.learner.BOIL(Model(), lr=0.1)
    model = partial_maml.clone() # The next two lines essentially implement model.adapt(loss)
    # ... (see PartialMAML.adapt, or MAML.adapt for implementation specifics)
    grads = autograd.grad(loss, model.parameters(), create_graph=True)
    model.adapt(loss)
    ~~~
    """
    if isinstance(lr_l, float):
        learning_rates = [lr_l] * len(grads)
    else:
        learning_rates = lr_l
    if grads is not None:
        params = list(model.parameters())
        if not len(grads) == len(list(params)) == len(grads):
            msg = f'Parameters, gradients, lrs have different length. ({len(params)}):({len(grads)}):({len(grads)})'
            logging.log(logging.WARNING, msg)
            raise Exception(msg)
        for p, g, lr in zip(params, grads, learning_rates):
            if g is not None:
                p.update = - lr * g
    return update_module(model)


class PartialGMBL(BaseLearner):
    def scale_accum(self):
        pass

    def __init__(self,
                 model: Module,
                 lr_l: Union[float, List[float]],
                 first_order=False,
                 allow_unused=None,
                 allow_nograd=False,
                 **kwargs):
        """
        Function that **mostly** works similar to MAML, however, with the additional first_order argument.
        This argument allows to set **which** modules are meta-learned during the training process.
        As such, this is provides the **generalized** functionality of BOIL and ANIL, in addition it allows for
        custom implementations with partial, or even random selection of first order and second order parameters.
        Args:
            model ():
            meta_params ():
            lr ():
            allow_unused ():
            allow_nograd ():
        """
        super().__init__(model)
        if not isinstance(lr_l, list):
            # Set the learning rate list to the lenght of parameters.
            lr_l = [float(lr_l)] * len(list(self.module.parameters()))
        self._lr_l = lr_l
        self.lr = 0.01
        self._grad_indx = [indx for indx, num in enumerate(self._lr_l) if num != 0][0]
        self._first_order = first_order
        self._allow_unused = allow_unused
        self._allow_nograd = allow_nograd

    def adapt(self,
              loss,
              first_order=None,
              allow_unused=False,
              allow_nograd=None) -> None:
        # L-OR trick to select either provided or own learning rate.
        first_order = first_order or self._first_order
        allow_nograd = allow_nograd or self._allow_nograd
        if not allow_unused:
            allow_unused = self._allow_unused or False
        second_order = not first_order

        if allow_nograd:
            diff_params = [p for p in self.module.parameters() if p.requires_grad]

            grad_params = torch.autograd.grad(loss,
                               diff_params,
                               retain_graph=second_order,
                               create_graph=second_order,
                               allow_unused=allow_unused)
            gradients = []
            grad_counter = 0

            # Handles gradients for non-differentiable parameters
            for param in self.module.parameters():
                if param.requires_grad:
                    gradient = grad_params[grad_counter]
                    grad_counter += 1
                else:
                    gradient = None
                gradients.append(gradient)
        else:
            parameters = list(self.module.parameters())
            if self._grad_indx != 0:
                parameters = parameters[self._grad_indx:]
            gradients = torch.autograd.grad(loss,
                             parameters,
                             retain_graph=second_order,
                             create_graph=second_order,
                             allow_unused=allow_unused)
            gradients = gradients if self._grad_indx == 0 else tuple([None] * self._grad_indx) + gradients
        # Update the module
        self.module = partial_update(self.module, self._lr_l[0], gradients)

    def clone(self,
              first_order=None,
              allow_unused=None,
              allow_nograd=None,
              train: bool = True) -> PartialGMBL:
        # L-OR trick to select either provided or own learning rate.
        first_order = first_order or self._first_order
        allow_unused = allow_unused or self._allow_unused
        allow_nograd = allow_nograd or self._allow_nograd

        return PartialGMBL(model=clone_module(self.module),
                           lr_l=deepcopy(self._lr_l),
                           first_order=first_order,
                           allow_unused=allow_unused,
                           allow_nograd=allow_nograd)

    def forward(self, *args, cache=False, **kwargs):
        """
        Forward function accessing the prior initialized module
        Args:
            *args ():
            cache ():
            **kwargs ():

        Returns:

        """
        if cache:
            # TODO: Look into caching for ANIL like updates, to prevent needless computations.
            raise NotImplementedError("Not yet implemented caching intermediate results generically")
        else:
            return self.module.forward(*args, **kwargs)


def _construct_lr(model, lx, descriptor) -> List[float]:
    """
    Private function to convert **named** parameters to a coherent thingy.
    Args:
        model ():
        lx ():
        descriptor ():

    Returns:

    """
    named_params: List[(str, Parameter)] = list(model.named_parameters())
    lr_l = [lx if descriptor in name else 0.0 for (name, _) in named_params]
    return lr_l


class MAML(PartialGMBL):

    def __init__(self, model: Module, lr: float, **kwargs):
        """
        For educational purposes, implementation of MAML using Partial MAML.
        Args:
            model ():
            lr ():
            **kwargs ():
        """
        super(MAML, self).__init__(
                model=model,
                lr_l=lr,
                **kwargs)


class ANIL(PartialGMBL):

    def __init__(self, model: Module, lr: float, descriptor: str = 'linear', **kwargs):
        """
        Constructor for ANIL inference
        Args:
            model ():
            lr ():
            **kwargs ():
        """
        super(ANIL, self).__init__(
                model=model,
                lr_l=_construct_lr(model, lr, descriptor),
                **kwargs)


class BOIL(PartialGMBL):

    def __init__(self, model: Module, lr: float, descriptor: str = 'conv', **kwargs):
        """
        Constructor for ANIL inference
        Args:
            model ():
            lr ():
            **kwargs ():
        """
        super(BOIL, self).__init__(
                model=model,
                lr_l=_construct_lr(model, lr, descriptor),
                **kwargs)
