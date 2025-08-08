from typing import Callable

import torch


def proximal_weight_decay(theta: torch.nn.Module,
                          coeff: float = 1.0) -> Callable[[torch.nn.Module, torch.device], torch.Tensor]:
    """
    Function to perform l2 weight decay with proximal term, i.e. close to the initialization rather than centered around
    the Null vector. This function constructs a curried application of the proximal loss function, to allow the passing
    of the meta-module only once, making it easier to use.

    Args:
        theta (torch.nn.Module): Meta-Module to regularize towards.
        lam (float): Regularization constant for loss function.

    Returns: Function that performs proximal l2 loss, using the scope that is created in this curried function.

    """

    # noinspection PyUnusedLocal
    theta_l = list(theta.parameters())
    factor = 0.5 * coeff
    loss_fn = torch.nn.MSELoss(reduction='sum')
    def curried_loss_function(phi_i: torch.nn.Module,
                              prediction,
                              support_labels,
                              device: torch.device = torch.device('cpu')) -> torch.Tensor:
        """
        Proximal loss function.

        Args:
            phi_i (torch.nn.Module): Task-specific module at a timestep i.
            device (): Device to perform loss calculation on.

        Returns: Loss wrt. proximal point, theta provided by the closure.

        """
        return factor * sum([loss_fn(theta_j, phi_i_j) for theta_j, phi_i_j in zip(theta_l, phi_i.parameters())])
        # else:
        #     return factor * sum(torch.norm(theta_j - phi_i_j, p=2) for theta_j, phi_i_j in zip(theta_l, phi_i))

    return curried_loss_function
