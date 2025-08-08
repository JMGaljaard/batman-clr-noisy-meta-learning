from __future__ import annotations

import numpy as np
import torch
import typing
from typing import Tuple

from nmfw.util.dataset import unfold_target
from nmfw.util import is_contrastive_learner

if typing.TYPE_CHECKING:
    from nmfw.util.experiment import Config


def default_sub_sampler(config: Config):
    """
    Creates curried generator function, which return a generator that returns a slice with all the data. This is the
    assumed default behavior for meta-learners, except Reptile learners.

    Note that the subsampler is assumed to be only used on support data, not query data!
    Args:
        config: Configuration object, used to retrieve correct number of inner-loop steps for training and testing.

    Returns:

    """
    _config = config
    train_steps = _config.training_config.hyper_param_config.inner_loop_steps
    test_steps = _config.training_config.test_hyper_param_config.inner_loop_steps
    def curried_application(task: Tuple[torch.Tensor, ...], loss_fn, train: bool = True, steps = None):
        (support_X, support_Y, _, _) = task
        support_Y, support_Y_gt = unfold_target(support_Y)

        # In case contrastive learning, make sure that length of indices are matched.
        bs_X, bs_Y = len(support_X), len(support_Y)
        if steps is None:
            if train:
                steps = train_steps
            else:
                steps = test_steps
        # Yield slide of all data by default
        for _ in range(steps):
            yield slice(bs_X), slice(bs_Y)

    return curried_application


def get_reptile_subsampler(config: Config, test_samples = 15, contrastive: typing.Optional[bool] = None):
    """
    Creates curried generator function, which return a generator that returns a slice with all the data. This is the
    assumed default behavior for meta-learners, except Reptile learners.
    Args:
        config (Config): Experiment configuration object (parsed from JSON). Required for setting the number of
            inner-loop steps and samples to take each step.
        test_samples (int): Number of samples to use in the inner-loop during test-time. Generally, a lower value
            is adviced, to model the inner-adaptation during meta-train time during meta-test or meta-validation.

    Returns:

    """
    rng = np.random.default_rng(1234)
    oracle = True if config.training_config.oracle else False  # In case is none
    exp_conf = (exp_conf := config.training_config.experiment_config)
    steps, test_steps = config.training_config.hyper_param_config.inner_loop_steps, \
        config.training_config.test_hyper_param_config.inner_loop_steps
    if contrastive is None:
        contrastive = is_contrastive_learner(config)
    l_test_samples = test_samples
    def curried_application(task: Tuple[torch.Tensor, ...], loss_fn, train=True):
        """
        "Reptile" Implementation for selecting sub-samples for a inner-loop adaptation process. Selecting each inner-
        loop step a (proper) subset for the learner, without replacment. Note that each draw is conditionally
        independent of another draw.
        Args:
            task (Tuple[torch.Tensor,...]): Task instance tuple following a pytorch-meta dataset description.

        Returns: Generator object that 'yields' the random draws.

        """
        local_steps = steps if train else test_steps
        samples = exp_conf.reptile_batch if train else l_test_samples
        (support_X, support_Y, _, _) = task
        support_Y, support_Y_gt = unfold_target(support_Y)
        bs = len(support_Y)
        views = len(support_X) // bs
        view_ind_local = np.arange(views)
        for _ in range(local_steps):
            if contrastive:
                # Take random order of views as offsets.
                view_indices = rng.permuted(np.tile(view_ind_local, bs).reshape(bs, -1), axis=1) * bs
                # Take same number
                selected_views = np.arange(bs)[None, :] + view_indices[:, :(samples // bs)].T
                yield selected_views.flatten(), np.arange(bs)
            else:
                if not oracle or not isinstance(index, torch.Tensor):
                    # In case contrastive learnign, BS  lower than the number of samples.
                    indices = np.random.choice(torch.arange(bs), min(samples, bs), replace=False)
                else:
                    # fixme!
                    index = support_Y == support_Y_gt
                    indices = np.random.choice(torch.arange(bs)[index], (samples), replace=False)
                yield indices, indices

    return curried_application


def get_manifold_sampler(config: Config, sample_views=2, sample_shots=1, sample_ways=None, views: int = None,
                         shots: int = None, ways: int = None, steps = 1, contrastive: typing.Optional[bool] = None):
    """Random sampling of indices for meta-training. Allows for creating a manyfold N-way 1-shot task from an N-way K-way
    FSL learning scenario. This way, the learner explores different manifolds in a (potentially) noisy FSL task.

    In the curried sampler, the indices are sampled in the following manner:
        1. For each view, random sample `sample_views` number of indices.
        2. For each way, random sample one index, and add an offset of `i * shots` for the image of class `i`.
        3. For each shot, random sample one index, and add an offset of the shot to the way offset.

    These indices will be collated under the assumption that a FSL (contrastive) task is collated on a Task generated
    by (Fused) N-way K-shot sampling, and then contrastive sampling. As such, that the different views will need to be
    `torch.squeeze`d to a single dimension during collation.

    Args:
        sample_ways:
        sample_shots:
        config:
        sample_views (int):

    Returns:
        numpy.ndarray: The resulting indices.


    """
    rng = np.random.default_rng(1234)
    if config is not None:
        exp_conf = config.training_config.experiment_config
        steps, test_steps = config.training_config.hyper_param_config.inner_loop_steps, config.training_config.test_hyper_param_config.inner_loop_steps

        # By default only a single sample is provided during training ofc.
        ways, shots = exp_conf.shots, exp_conf.ways
        views = config.training_config.hyper_param_config.contrastive_views
    bs = ways * shots

    # TODO: Make hyper parameter
    ways_ind = np.arange(ways)
    shot_ind = np.arange(shots)
    view_ind = np.arange(views)
    def curried_application(task: Tuple[torch.Tensor, ...], loss_fn, train=True, steps = steps):
        """Random sampling of indices for meta-training. The indices are computed in the following manner:
                1. For each view, random sample `sample_views` number of indices.
                2. For each way, random sample one index, and add an offset of `i * shots` for the image of class `i`.
                3. For each shot, random sample one index, and add an offset of the shot to the way offset.
            As such, for each way and shot (default to (ways, 1)-FSL) views are independently sampled. Adding more
            shots per class \in [0, ways), shots are sampled randomly once, and the views are randomly selected.
            As a result, in a contrastive batch, each view sample will be at the correct index for ordinary contrastive
            loss.
            Args:
                task (torch.Tensor, ...): Task data (tensor based).

            Returns:
                numpy.ndarray: The resulting indices of sampling


        """
        local_steps = steps if train else test_steps
        for _ in range(local_steps):
            # Sample without replacement random view indices from the views that are available in a batch.
            way_indices = (ways_ind * shots)
            # Select randomly selected shots per class (configurable)
            #   This ensures that any independently sampled shot per class can be sampled.
            shot_indices = rng.permuted(np.tile(shot_ind, ways).reshape(ways, shots), axis=1)[:, 0]

            # Broadcast indices along axis, to allow for efficient collation
            # First 'select' the required indices, then broadcast the view indices to get the sample indices.
            # Note that this will create a layout
            # This will return np.arange(ways * shots * views) in case all samples are to be selected and there is no
            # randomness. Otherwise, it will construct in a similar fashion, but with the 'shots' and 'views' shuffled.
            #          Make column-major                             Utilize broadcast with reshaped layout
            indices = (way_indices + shot_indices)

            # Sample without replacement random view indices from the views that are available in a batch.

            view_indices = rng.permuted(np.tile(view_ind, ways).reshape(ways, views), axis=1)[:, :sample_views] * bs
            indices =  indices + view_indices.T


            # Create collated indices that match the layout of a contrastive FSL task.
            yield indices.flatten(), (indices.flatten()[:ways * sample_shots] % bs)

    return curried_application



def get_batched_manifold_sampler(config: Config, sample_views=2, sample_shots=1, sample_ways=None, views: int = None,
                         shots: int = None, ways: int = None, steps=1, contrastive: typing.Optional[bool] = None,
                           non_overlapping: bool = False):
    """
    Experimental Batched variant of contrastive learning approach. Supports manifold batmanfold sampling in conjunction
    with learnign with reptile subsampling.

    Args:
        config:
        sample_views:
        sample_shots:
        sample_ways:
        views:
        shots:
        ways:
        steps:
        contrastive:

    Returns:

    """
    rng = np.random.default_rng(1234)
    if config is not None:
        exp_conf = config.training_config.experiment_config
        steps, test_steps = config.training_config.hyper_param_config.inner_loop_steps, config.training_config.test_hyper_param_config.inner_loop_steps

        # By default only a single sample is provided during training ofc.
        shots, ways = exp_conf.shots, exp_conf.ways
        views = config.training_config.hyper_param_config.contrastive_views
    # Ways and views don't change between train and validation data.
    ways_ind = np.arange(ways)
    view_ind = np.arange(views)
    mini_batching = -1
    # Reptile style learners require a subset to be selected.
    if config.training_config.experiment_config.reptile_batch:
        print("Running with reptile batching during training inner-loop.")
        mini_batching = config.training_config.experiment_config.reptile_batch

    def curried_application(task: Tuple[torch.Tensor, ...], loss_fn, train=False, steps=steps):
        local_steps = steps if train else test_steps
        (_, support_Y, _, _) = task
        support_Y, _ = unfold_target(support_Y)
        # Calculate batch size and shot indices
        bs = len(support_Y)
        # Calculate shot offsets
        shots = bs // len(support_Y.unique())
        shot_ind = np.arange(shots)
        # Update way offsets
        way_indices = (ways_ind * shots).reshape((ways, 1))
        for _ in range(local_steps):
            # Sample a unique shot
            shot_indices = rng.permuted(np.tile(shot_ind, ways).reshape(ways, shots), axis=1)
            # Sample without replacement random view indices from the views that are available in a batch.
            if non_overlapping:
                view_indices = (rng.permuted(np.tile(view_ind, ways * shots).reshape(ways*shots, -1), axis=-1) * bs ) #  rng.permuted(np.tile(view_ind, ways * shots).reshape(shots, views, ways), axis=2) * bs
                indices = ((((shot_indices + way_indices).T.reshape(ways * shots, 1)+  view_indices))).reshape(shots, ways, views).permute(0, 2, 1)
            else:
                # Create a matrix [shots, views,
                view_indices = np.tile(view_ind, ways * shots).reshape(shots, ways, views).transpose(0, 2, 1) * bs
                # Broadcast indices together, using view indices to make collation in torch easier.
                indices = ((shot_indices[np.newaxis, :].T + way_indices).reshape(shots, 1, ways * sample_shots) +
                           rng.permuted(view_indices, axis=1))[:, :sample_views, :]

            if train and mini_batching > 0:
                # Take reptile subsample, only during training
                yield indices[:mini_batching, :sample_views, :], indices[:mini_batching, 0, :] % bs
            else:
                # Otherwise yield all manifold that were generated.
                yield indices[:, :sample_views, :], indices[:, 0, :] % bs
    return curried_application

def get_robin_subsampler(config: Config, sample_views=2, views: int = None, shots: int = None, ways: int = None, steps=1):
    """
    Random subsampler within a contrastive batch, effectively performs batman, without respecting the order in which a
    sub-sampler is provided. Meant to investigate the benefit of respective label boundaries and possibly for
    unsupervised learning.

    Args:
        config:
        sample_views:
        sample_shots:
        sample_ways:
        views:
        shots:
        ways:
        steps:
        contrastive:

    Returns:

    """
    rng = np.random.default_rng(1234)
    if config is not None:
        exp_conf = config.training_config.experiment_config
        steps, test_steps = config.training_config.hyper_param_config.inner_loop_steps, config.training_config.test_hyper_param_config.inner_loop_steps

        # By default only a single sample is provided during training ofc.
        shots, ways = exp_conf.shots, exp_conf.ways
        views = config.training_config.hyper_param_config.contrastive_views
    # views don't change between train and validation data.
    view_ind_local = np.arange(views)
    mini_batching = -1
    # Reptile style learners require a subset to be selected.
    if config.training_config.experiment_config.reptile_batch:
        print("Running with reptile batching during training inner-loop.")
        mini_batching = config.training_config.experiment_config.reptile_batch

    def curried_application(task: Tuple[torch.Tensor, ...], loss_fn, train=False, steps=steps):
        local_steps = steps if train else test_steps
        (support_X, support_Y, _, _) = task
        # Calculate batch size and shot indices
        bs = len(support_X) // views
        shots = bs // len(support_Y[0].unique())

        view_indices = np.tile(view_ind_local, bs).reshape(bs, -1)
        for _ in range(local_steps):
            # Create random order of views for each shot.
            indices = rng.permuted(view_indices, axis=1)  * bs + np.arange(bs).reshape(-1, 1)
            # Create random grouping of shots
            # Shape [shots, ways], [1, views, 1] --> [shots, views, ways]
            indices = rng.permuted(np.arange(bs)).reshape(shots, ways)[:, None, :] + rng.permuted(view_ind_local[None, :, None], axis=-1) * bs

            if train and mini_batching > 0:
                # Take reptile subsample, only during training
                yield indices[:mini_batching, :sample_views, :], indices[:mini_batching, 0, :] % bs
            else:
                # Otherwise yield all manifold that were generated.
                yield indices[:, :sample_views, :], indices[:, 0, :] % bs
    return curried_application