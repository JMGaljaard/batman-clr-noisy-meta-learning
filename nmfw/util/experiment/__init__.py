"""
Provides functionality to create and keep track of experiments.
"""
from __future__ import annotations

import typing

from typing import T, Dict, Type, Union, Optional, Callable, Any, Tuple, Generator

import torch.optim
from learn2learn.algorithms.base_learner import BaseLearner
from frozendict import frozendict

from nmfw.util.experiment.definitions.loss import Loss
from nmfw.util.experiment.definitions.sampling import SamplingType
from nmfw.util.experiment.logging import log_curves, log_scalars, update_progress
from nmfw.util.experiment.statistics import AdaptationStatistics, MetaBatchStatistic
from nmfw.learner import MAML, BOIL, ANIL, Reptile, EigenReptile, IMAML, LazyMAML
from nmfw.learner import FoMAML
from nmfw.learner.contrastive import ContrastiveLoss, GeneralDCL, SupervisedContrastiveLoss
from nmfw.learner.sampler import get_manifold_sampler, get_reptile_subsampler, default_sub_sampler, \
    get_batched_manifold_sampler, get_robin_subsampler

if typing.TYPE_CHECKING:
    from nmfw.util.experiment.config import Config


def _default(loss: Callable):
    local_loss_callable = loss

    def curried(config: Config, **kwargs):
        return local_loss_callable()

    return curried


def _contrastive(loss: Type[GeneralDCL], contrastive_views: int = 2) -> Callable[[Config, Any, ...], GeneralDCL]:
    """
    Helper function to instantiate loss function in a curried fashion. Utilized for parsing
    Args:
        loss (Type[GeneralDCL]): Type of loss to apply in a curried fashion.

    Returns:
        Function that can be passed information to

    """
    local_loss_callable = loss

    def curried(config: Config, views: int = contrastive_views, uncorrelated: bool = False, **kwargs):
        exp_conf = config.training_config.experiment_config
        if config:
            views = config.training_config.hyper_param_config.contrastive_views or views

        views = config.training_config.hyper_param_config.contrastive_views or views
        inner_views = views
        if (sampling_conf := config.training_config.hyper_param_config.inner_sampling_config):
            inner_views = 2
        # TODO: Hack to make uncorrelated work, default to false. Oracle overwrites.
        # This requires storing the hash in a config, or some other approach to not rely on jinja in the
        # future.
        uncorrelated = True
        return local_loss_callable(uncorrelated=uncorrelated,
                                   augmentations=inner_views,
                                   query_augmentations=views,
                                   ways=exp_conf.ways,
                                   shots=exp_conf.shots,
                                   query=exp_conf.test_samples,
                                   oracle=False)
    return curried


__sampler_lookup: Dict[SamplingType, Callable] = \
    {
        SamplingType.MANIFOLD: get_manifold_sampler,
        SamplingType.BATCH_MANIFOLD: get_batched_manifold_sampler,
        SamplingType.ROBIN_MANIFOLD: get_robin_subsampler
    }

__loss_lookup: Dict[Loss, Callable[[Config, Any, ...], GeneralDCL]] = \
    {
        Loss.CrossEntropy: _default(torch.nn.CrossEntropyLoss),
        Loss.Contrastive: _contrastive(GeneralDCL),
        Loss.SupervisedContrastive: _contrastive(SupervisedContrastiveLoss),
        Loss.SimCLR: _contrastive(ContrastiveLoss)
    }

__learner_lookup: Dict[str, Type[BaseLearner]] = frozendict({
    'maml': MAML,
    'fomaml': FoMAML,
    'boil': BOIL,
    'anil': ANIL,
    'reptile': Reptile,
    'eigreptile': EigenReptile,
    'imaml': IMAML,
    'lazy': LazyMAML
})

__optimizer_lookup = frozendict({
    'sgd': torch.optim.SGD,
    'adam': torch.optim.Adam,
    'adamw': torch.optim.AdamW
})


def __generic_lookup(term: str, lookup: Dict[str, T]) -> T:
    return lookup.get(term, None)


def get_learner(config: Config) -> Type[BaseLearner]:
    algorithm = str.lower(config.learner_config.algorithm)
    return __generic_lookup(algorithm, __learner_lookup)


def _optimizer_lookup(optim_type: str, **config_kwargs):
    """

    Args:
        config ():

    Returns:

    """
    optimizer = __optimizer_lookup.get(optim_type, None)
    return optimizer


def get_outer_optimizer(config: Config) -> Type[torch.optim.Optimizer]:
    optim_type = str.lower(config.training_config.hyper_param_config.outer_optimizer.type)
    config_kwargs = config.training_config.hyper_param_config.outer_optimizer.args
    return _optimizer_lookup(optim_type, **config_kwargs)


def get_inner_optimizer(config: Config, inner_learner: Union[torch.nn.Module], train=True) -> Optional[torch.optim.Optimizer]:
    """
    Function to get an inner optimizer initialized with the parameters of the inner-learner model.
    This requires that the module parameters are `detached` as otherwise part of the history of the
    model parameters cannot be optimized. Not doing so will result in a Value error being thrown by
    Pytorch's autograd engine.
    Args:
        config (Config): Configuration object describing the experiment setup.
        inner_learner (torch.nn.Module): Module to perform task specific optimization with in the
        inner-loop execution.
        train (bool): Indicator whether an optimizer for training or evaluation must be created. This way it allows for
            dynamically selecting the correct learning rate.

    Returns: Optimizer initialized with the first-order learner, or None if no inner optimizier was set,
    or the optimizer is a second order optimizer. See also the update routine for MAML/PartialGMBL.

    """
    if not config.is_first_order():
        return None
    if train:
        hyper_param_config = config.training_config.hyper_param_config
    else:
        hyper_param_config = config.training_config.test_hyper_param_config
    optim_type = str.lower(hyper_param_config.inner_optimizer.type)
    config_kwargs = hyper_param_config.inner_optimizer.args
    optim_class = _optimizer_lookup(optim_type)
    if optim_class:
        optim = optim_class(inner_learner.parameters(), lr=hyper_param_config.task_lr, **config_kwargs)
        optim.zero_grad()
        return optim


def get_loss_fn(config: Config, **kwargs) -> torch.nn.Module:
    """
    Helper function to retrieve loss function from learne rconfiguration.
    Args:
        config:

    Returns:

    """

    return __loss_lookup[config.learner_config.loss_fn](config, **kwargs)


def get_subsampler(conf: Config) -> Callable[[Tuple[torch.Tensor, ...]], Generator[slice, Any, None]]:
    """
    Function to obtain intra-task-sampler. When no reptile batch is configured, a default sampler that always
    return the slice containing everything will be returned. Otherwise, see reptile sampler for more information.
    Args:
        loss_fn (torch.nn.Module, *, None): Optional kwargs to overwrite the subsampler, for example when evaluating
        with a different loss.
        config: Configuration object for experiment.

    Returns: Generator that will return the samples for the number of steps that is configured in the Configuration
    object.

    """
    sampler_conf = conf.training_config.hyper_param_config.inner_sampling_config
    # If not reptile or a sampler type is specified.
    if not conf.training_config.experiment_config.reptile_batch or sampler_conf:
        if sampler_conf is None:
            return default_sub_sampler(conf)
        else:
            return __sampler_lookup.get(SamplingType(sampler_conf.strategy.value), default_sub_sampler)(conf)

    else:
        # Old configuration for reptile sub-sampler
        return get_reptile_subsampler(conf)

