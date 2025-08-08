import copy
from typing import Any, Callable

import torch


def ewma_average(theta: float) -> Callable[[torch.nn.Parameter, torch.nn.Parameter, int], torch.nn.Parameter]:
    """
    Curried implementation of ewma average to use in generic model averaging.
    Uses closure to prevent name-shadowing with outer scopes.
    Args:
        theta (float): Weight (constant) used during the model averaging.

    Returns: Callable[[torch.nn.Parameter, torch.nn.Parameter, int], torch.nn.Parameter]

    """
    factor = theta

    # noinspection Pylint
    def avg_fun(hist_param: torch.nn.Parameter, update_param: torch.nn.Parameter, steps: int = 0) -> torch.nn.Parameter:
        """
        Curried average function for Exponential Weighted Moving Average, without bias.
        Args:
            hist_param (torch.nn.Parameter): Historical parameter that gets updated in the EWMA rule.
            update_param (torch.nn.Parameter): Update parameter to be used in the update rule.
            steps (int): Unused argument that can be used for bias correction.

        Returns: Result of the update step.

        """
        return factor * hist_param + (1.0 - factor) * update_param

    return avg_fun


class AverageModule(torch.nn.Module):
    """
    Generic implementation of Module averaging, does currently not respect buffers potentially used in the module.
    """

    def __init__(self, model: torch.nn.Module,
                 avg_fn: Callable[[torch.nn.Parameter, torch.nn.Parameter, int], torch.nn.Parameter],
                 dev: torch.device = torch.device('cpu')):

        super(AverageModule, self).__init__()
        # Initialize model with intialization model of meta-learner
        self.module = copy.deepcopy(model)
        self.avg_fn = avg_fn
        self.register_buffer('n_steps',
                             torch.tensor(0, dtype=torch.long, device=dev))

    def forward(self, *args, **kwargs) -> Any:
        """
        Perform forward using the average module
        Args:
            *args (Any...):
            **kwargs (Any...):

        Returns: Any

        """
        # Use default forward of module.
        return self.module.forward(*args, **kwargs)

    def update_module(self, update: torch.nn.Module) -> None:
        """
        Perform update of the module that is kept track of.
        Args:
            update (torch.nn.Module):

        Returns: None

        """
        for hist, update in zip(self.module.parameters(), update.parameters()):
            hist.detach().copy_(self.avg_fn(hist, update, self.n_steps))
        self.n_steps += 1


class EWMAModule(AverageModule):
    """
    Exponential Weighted Moving average for Pytorch Modules.
    """
    def __init__(self, model: torch.nn.Module,
                 theta: float):
        avg_fn = ewma_average(theta)
        super(EWMAModule, self).__init__(model, avg_fn)
