import functools
import logging
import os
import torch
import torch.nn.functional as F
from argparse import ArgumentParser
from pathlib import Path
from typing import Union, Optional, Tuple, Callable

from nmfw.learner.sampler import default_sub_sampler
from nmfw.algorithm import get_learning_algorithm, AbstractBaseAlgorithm
from nmfw.algorithm.base import BaseAlgorithm
from nmfw.dataset.benchmarks import get_config_noisy_taskset, get_dataset_size
from nmfw.dataset.noisy.noisy_meta_dataset import LabelNoiseTransform
from nmfw.learner import OptimizerLearner
from nmfw.learner.contrastive import ContrastiveLoss
from nmfw.util.experiment import get_learner, get_inner_optimizer
from nmfw.util.experiment.config import Config
from nmfw.util.experiment.logging import LoggingConfig
from nmfw.util.module import AverageModule
from train_contrastive import render_templates, get_model
from nmfw.util.dataset.splits import pre_process_task
from nmfw.util.dataset import MetaDataLoader


class Norm(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.normalize(x, dim=-1, p=2)


def generate_centroids_alligned(features, ways, shots):
    """
    Helper function to generate centroids that are allgned by the number of ways and shots. This assumes that an ordered
    batch was used.
    Args:
        features ():
        ways ():
        shots ():

    Returns:

    """
    return features.reshape(ways, shots, -1).mean(dim=0).detach()


def contrastive_task_adaptation(
        algorithm: AbstractBaseAlgorithm,
        learner: Union[OptimizerLearner],
        optimizer: Optional[torch.optim.Optimizer],
        loss_fn: ContrastiveLoss = ContrastiveLoss(),
        task: Tuple[torch.Tensor, ...] = None,
        regularizer_loss: Optional[Callable] = None,
        transductive: bool = True,
        model_avg: Optional[AverageModule] = None,
        training: bool = True,
        meta_batch_id: int = -1):
    """
    Helper function to facilitate task adaptation (pre-adaptation) using a contrastive loss).
    Used to create a temporary hook for calling a training/testing of a training algorithm.

    Args:
        algorithm (AbstractBaseAlgorithm): Algorithm to get learning config
        learner : (Meta-) Learner to utilize for model adapatation.
        optimizer (torch.optim.Optimizer): Inner optimizer (first-order learners).
        loss_fn (ContrastiveLoss, *, ContrastiveLoss): Contrastive loss function object.
        task (torch.Tensor,...): Tuple of tensors containing samples and labels.
        regularizer_loss (Callable): Loss implementation for regularization.
        transductive (bool): Boolean indicating whether transduction should be enabld or dissabled.
        model_avg (AverageModule, *, None): Optional (unused) averaging module.
        training (bool): Boolean indicating whether training or testing (unused).
        meta_batch_id (int): Meta-batch index/identifier.

    Returns:

    """
    exp_conf = algorithm._config.training_config.experiment_config

    (support_X, _, _, _) = pre_process_task(task, loss_fn)
    centroids = generate_centroids_alligned(learner(support_X), exp_conf.ways, exp_conf.shots)
    proto = torch.nn.Linear(128, 5, device='cuda')
    proto.weight.data = torch.nn.functional.normalize(centroids, dim=-1, p=2)
    proto.bias.data.fill_(0.0)
    learner.module.classifier = torch.nn.Sequential(
            learner.module.classifier,
            Norm(),
            proto,
            torch.nn.Softmax()
    )
    return learner


def adaptation_hook(function, object: BaseAlgorithm, pre_adaptation_function):
    """
    Helper function to inject hook to initialize a layer of a model.
    Args:
        function:
        object:
        pre_adaptation_function:

    Returns:

    """

    @functools.wraps(function)
    def run(*args, **kwargs):
        learner = pre_adaptation_function(object, *args, **kwargs)
        inner_optimizer = get_inner_optimizer(object._config, learner)
        # Pass the pre-trained learner before doing anything else.
        return function(learner, inner_optimizer, *args[2:], **kwargs)

    return run


def get_updated_inner_optimizer_state(inner_state, learner, config):
    test = torch.optim.Adam(learner.parameters()).state_dict()

    def zero_init(tensor, step=0):
        return {'step': step,
                'exp_avg': torch.zeros_like(tensor),
                'exp_avg_sq': torch.zeros_like(tensor)}

    test['state'] = {indx: inner_state['state'].get(indx, zero_init(param)) for indx, param in
                     enumerate(learner.parameters())}
    for i in range(len(test['state'])):
        test['state'][i]['step'] = 0

    test['param_groups'][0]['lr'] = config.training_config.test_hyper_param_config.task_lr
    return test

def main(config: Config, pre_train: bool = True, test_noise: Optional[LabelNoiseTransform] = None,
         expected_step: float = None,
         adaptation_style='maml_like',
         device='cuda',
         base_dir: Optional[Path] = Path("../data")):
    """
    Main function to run experiments.
    Args:
        config: Config corresponding to a learner.
        pre_train: Whether the model was pre-trained (contrastive).
        dimension: Optional indication when a differently sized head was used during learning.
        test_noise: Optional indication whether to add noise to the test dataset. N.B. This will depend on the seed
        that was set for the learner.
        base_dir: Allow setting base_dir for testing to a different directory, for efficient loading.
    Returns:

    """
    if base_dir is None:
        directory = Path(config.checkpoint_path(config.training_config.experiment_config.meta_batches)).parent
    else:
        directory = base_dir.joinpath(config.checkpoint_path(config.training_config.experiment_config.meta_batches)).parent

    if expected_step < 0:
        expected_step = config.training_config.experiment_config.meta_batches

    import torch.multiprocessing
    torch.multiprocessing.set_sharing_strategy('file_system')

    loss = torch.nn.CrossEntropyLoss()

    hyper_param_config = config.training_config.hyper_param_config
    test_hyper_param_config = config.training_config.test_hyper_param_config

    # In case test_noise is 0.0, pass None, which results in no noise being added.
    task_sets = get_config_noisy_taskset(config, test_samples=32 * 32 * 2, test_noise_transform=test_noise,
                                         resize=get_dataset_size(config), alt_path=directory)
    tst_loader = MetaDataLoader(dataset=task_sets.test, batch_size=1, num_workers=5)
    # val_loader  = MetaDataLoader(dataset=task_sets.validation, batch_size=test_hyper_param_config.meta_bs)

    device = torch.device(device)

    # TODO: Make model part of configuration...
    model = get_model(config)
    model.to(device)

    learner = get_learner(config)(model, lr=hyper_param_config.task_lr, config=config)
    if pre_train:
        print(f'Loading {directory} {expected_step}')
        last_checkpoint = max(directory.glob(f'checkpoint_{expected_step}_*'), key=os.path.getctime)
        logging.warning(f'Loading checkpoint {last_checkpoint.name}')
        checkpoint = torch.load(last_checkpoint, map_location=device)
        learner.load_state_dict(checkpoint['model']['model'], strict=True)


    # Make sure that experiment hashes match the original experiments.
    # This may lead to inconsistent states between differetn samples.
    hash = config.stable_hash()
    config.stable_hash = lambda *args, **kwargs: hash

    config.training_config.test_hyper_param_config.inner_loop_steps = 20
    config.training_config.test_hyper_param_config.task_lr = 1e-5

    subsampler = default_sub_sampler(config) #  get_reptile_subsampler(config, contrastive=False, test_samples=15)
    # Slow algorithm, i.e., taking steps w.r.t. second order derivative.
    algorithm: BaseAlgorithm = get_learning_algorithm(config)(
            learner,
            None,
            loss,
            config,
            train_loader=None,
            test_loader=tst_loader,
            val_loader=None,
            subsampler=subsampler
    )

    if adaptation_style == 'maml_like':
        empty = torch.nn.Linear(128, 5, device=device)
        empty.weight.data.fill_(0.0)
        empty.bias.data.fill_(0.0)
        if config.training_config.experiment_config.dataset == 'omniglot':
            learner.module.classifier = torch.nn.Sequential(learner.module.classifier, empty)
        else:
            learner.module.linear = torch.nn.Sequential(learner.module.linear, empty)

            inner_state = None
            if False:
                get_updated_inner_optimizer_state(checkpoint['model']['inner_optimizer'], learner, config)

    elif adaptation_style == 'meta_baseline':
        # Only do protonet like classification when having trained with embedding pretraining.
        algorithm.task_adaptation = adaptation_hook(algorithm.task_adaptation, algorithm, contrastive_task_adaptation)

    exp_conf = config.training_config.experiment_config
    conf_hash = config.stable_hash()

    dir = 'test'
    if test_noise is not None:
        dir = f"{dir}_{adaptation_style}_{expected_step}"
    else:
        dir = f"{dir}_{adaptation_style}_{expected_step}"
    dir += '_robin_batman' # For experiments where the outer-sampler was not correctly set for ROBIN (inner) Batman (outer)
    # dir += '_robin'  # For experiments where the outer-sampler was not correctly set for ROBIN
    log_config = LoggingConfig(f'{conf_hash}_{learner.__class__.__name__}_{exp_conf.ways}_{exp_conf.shots}', dir,
                               log_dir=config.training_config.execution_config.tensorboard_dir)
    algorithm.test(log_config.logger,
                   device=device,
                   logging=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--cpu', action='store_true', help='Use cpu?')
    parser.add_argument('--adaptation', type=str, help='Chose adaptation option', choices=['meta_baseline', 'maml_like'],
                        default='maml_like')
    parser.add_argument('--config', type=str, help='configuration_file path to use for loading training data')
    parser.add_argument('--step', type=int, help='Which step to load, if any', default=-1)
    sub_parsers = parser.add_subparsers(dest='action', required=True)

    # TODO: Make re-
    jinja_parser = sub_parsers.add_parser('jinja', help="Run mode multiple generated experiment")
    jinja_parser.add_argument('--head', required=False, type=int, default=None,
                              help="Set non standard head size (debugging mostly).")
    jinja_parser.add_argument('--switched', action='store_true', default=False)
    jinja_parser.add_argument('--index', help="Index option to run a specific experiment index of (deterministic)"
                                              " rendered templates. Useful for deployment with sbatch on a cluster.",
                              required=False, default=None, type=int)
    jinja_parser.add_argument('values', nargs='+', type=str)

    parsed_args = parser.parse_args()

    if parsed_args.action == 'jinja':
        logging.info("Performing testing with jinja generated config files.")
        experiments = render_templates(parsed_args, switched=parsed_args.switched)
        failed = []
        if (experiment_index := parsed_args.index) is not None:
            print(f"Running experiment with index: {experiment_index}")
            for i in range(18):
                # if i%3 != 0:
                    try:
                        exp = experiments[i]
                        logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
                        step = min(5000, exp.training_config.experiment_config.meta_batches) # 5000 for omniglot
                                                                                                              # 15000 robin
                                                                                                              # 20000 otherwise
                        main(exp, pre_train=True, adaptation_style=parsed_args.adaptation, expected_step=step, device = 'cpu' if parsed_args.cpu else 'cuda')

                    except ...:
                        pass
        else:
            for exp in experiments:
                logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
                main(exp, pre_train=True, adaptation_style=parsed_args.adaptation, device = 'cpu' if parsed_args.cpu else 'cuda')
            print(failed)
        print(failed)
