from typing import Optional

import torch.nn


def batch_norm_stateless_model(model, loss):
    from functorch import make_functional_with_buffers, grad, vmap

    loss_fn = loss
    fmodel, params, buffers = make_functional_with_buffers(model.module)
    params = model.parameters()
    # TODO: Can't we just directly perform forward with funciontal model and then perform backward
    def compute_loss_stateless_model(sample, target):
        # Create artificial indices
        predictions = sample.unsqueeze(0)
        targets = target.unsqueeze(0)

        # predictions = fmodel(params, buffers, batch)
        loss = loss_fn(predictions, targets)
        return loss
    return (fmodel, params, buffers), compute_loss_stateless_model


def get_exact_sample_grad(module: torch.nn.Module,
                        loss_fn,
                        X: torch.Tensor,
                        Y: torch.Tensor,):
    """
    Args:
        module (torch.nn.Module): Learner module to calculate per-sample gradients for.
        loss_fn (torch.nn._Loss): Loss function to parallelize on the predictions.
        X (torch.Tensor):
        Y (torch.Tensor):

    """
    predictions = module(X)
    list_grad = [torch.autograd.grad(loss_fn(p.unsqueeze(0), l.unsqueeze(0)), module.parameters(), retain_graph=True) for p, l in zip(predictions, Y)]
    return map(torch.stack, zip(*list_grad))



def get_experiment_sample_grad(module, loss_fn, X, Y):
    """
    Get per-sample gradients as per description of https://pytorch.org/functorch/stable/notebooks/per_sample_grads.html.
    N.B. that this does not allow for unpatched batchnorm modules, due to the implementatin of vmap from functorch.
    Args:
        module (torch.nn.Module): Learner module to calculate per-sample gradients for.
        loss_fn (torch.nn._Loss): Loss function to parallelize on the predictions.
        X (torch.Tensor):
        Y (torch.Tensor):
    :return:
    """
    from functorch import make_functional_with_buffers, grad, vmap
    from functorch.experimental import replace_all_batch_norm_modules_

    fmodel, params, buffers = make_functional_with_buffers(replace_all_batch_norm_modules_(module))

    def compute_loss_stateless_model(params, buffers, sample, target):
        batch = sample.unsqueeze(0)
        targets = target.unsqueeze(0)

        predictions = fmodel(params, buffers, batch)
        loss = loss_fn(predictions, targets)
        return loss

    ft_compute_grad = grad(compute_loss_stateless_model)
    ft_compute_sample_grad = vmap(ft_compute_grad, in_dims=(None, None, 0, 0))
    return ft_compute_sample_grad(params, buffers, X, Y)


def get_per_sample_grad(module: torch.nn.Module,
                        loss_fn,
                        X: torch.Tensor,
                        Y: torch.Tensor,
                        experimental: bool = False):
    """
    Function to compute per-sample gradients for a meta-batch. By defaults use sequential calls to `torch.autograd.grad`
    , with `experimental` enabled, functorch needs to be installed.

    Args:
        module (torch.nn.Module): Learner module to calculate per-sample gradients for.
        loss_fn (torch.nn._Loss): Loss function to parallelize on the predictions.
        X (torch.Tensor):
        Y (torch.Tensor):
        experimental (bool): Whehter or not to use (approximate)

    Returns: Iterable containing per-module-per-sample gradients.
    """
    if experimental:
        per_sample_grad = get_experiment_sample_grad(module, loss_fn, X, Y)
    else:
        per_sample_grad = get_exact_sample_grad(module, loss_fn, X, Y)
    return per_sample_grad
