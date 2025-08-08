import json

import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional

import logging
from torchmeta.utils.data import MetaDataLoader
from torchvision import transforms as TF

from nmfw.learner.sampler import default_sub_sampler, get_reptile_subsampler
from nmfw.dataset.noisy.noisy_meta_dataset import SymmetricNoiseTransform, LabelNoiseTransform
from nmfw.algorithm import get_learning_algorithm
from nmfw.algorithm.base import BaseAlgorithm
from nmfw.dataset.benchmarks import get_config_noisy_taskset, get_dataset_size
from nmfw.util.experiment import get_learner
from nmfw.util.experiment.config import Config, get_str_hash
from nmfw.util.experiment.logging import LoggingConfig
from train import render_templates, get_model


def get_test_noise(test_noise: float):
    if test_noise and test_noise > 0.0:
        return SymmetricNoiseTransform(test_noise)


def set_test_config(config: Config, param = None):
    if param is None:
        param = config.training_config.experiment_config.dataset
    if param == 'omniglot':
        if config.learner_config.algorithm in ('reptile', 'eigreptile'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 10
            config.training_config.test_hyper_param_config.task_lr = 0.001

        if config.learner_config.algorithm in ('imaml', 'maml', 'fomaml'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 10
            config.training_config.test_hyper_param_config.task_lr = 0.001
    if param == 'cifarfs':
        if config.learner_config.algorithm in ('reptile', 'eigreptile'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 40
            config.training_config.test_hyper_param_config.task_lr = 0.001

        if config.learner_config.algorithm in ('maml', 'fomaml'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 10

        if config.learner_config.algorithm in ('imaml'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 10

    if param == 'miniimagenet':
        if config.learner_config.algorithm in ('reptile', 'eigreptile'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 40
            config.training_config.test_hyper_param_config.task_lr = 0.001
            subsampler = get_reptile_subsampler(config, test_samples=5)
        if config.learner_config.algorithm in ('imaml', 'maml', 'fomaml'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 15
            config.training_config.test_hyper_param_config.task_lr = 0.001
    subsampler = default_sub_sampler(config)  #
    return subsampler


def test_load_transform(config: Config, inverted=False, normalize=False):
    """
    Helper function to debug dataloading during testing.

    Args:
        config:
        inverted:
        normalize:

    Returns:

    """
    if config.training_config.experiment_config.dataset == 'miniimagenet':
        # Models were trained with a bug, resulting in inverted images being loaded. This resolves the issue.
        # The issue was caused by transforming
        build = TF.Compose([])
        if normalize:
            build.transforms.append(TF.Lambda(lambda x: x / 255.0))
        if inverted:
            assert normalize, "Cannot perform nomralization on images in [0, 255] input"
            build.transforms.append(TF.Lambda(lambda x: 1.0 - x))
    else:
        return None

def main(config: Config, pre_train: bool = True, dimension: Optional[int] = None, test_noise: Optional[LabelNoiseTransform] = None,
         expected_step: float = None):
    """
    Main function to run experiments.
    Args:
        config: Config corresponding to a learner.
        pre_train: Whether the model was pre-trained (contrastive).
        dimension: Optional indication when a differently sized head was used during learning.
        test_noise: Optional indication whether to add noise to the test dataset. N.B. This will depend on the seed
        that was set for the learner.

    Returns:

    """
    directory = Path(config.checkpoint_path(config.training_config.experiment_config.meta_batches)).parent
    if expected_step is None:
        expected_step = config.training_config.experiment_config.meta_batches
    else:
        pass
        # expected_step = round(config.training_config.experiment_config.meta_batches * expected_step)
    # In case multiple exist, take latest.
    last_checkpoint = max(directory.glob(f'*_{expected_step}_*'), key=os.path.getctime)

    import torch.multiprocessing
    torch.multiprocessing.set_sharing_strategy('file_system')

    loss = torch.nn.CrossEntropyLoss()

    #
    subsampler = set_test_config(config)

    hyper_param_config = config.training_config.hyper_param_config
    test_hyper_param_config = config.training_config.test_hyper_param_config

    # In case test_noise is 0.0, pass None, which results in no noise being added.
    task_sets = get_config_noisy_taskset(config, test_samples=32*32*2, test_noise_transform=test_noise, evaluation_mode=True,
                                         resize=get_dataset_size(config), alt_path=directory)
    tst_loader = MetaDataLoader(dataset=task_sets.test, batch_size=1, num_workers=10)

    device = torch.device('cuda')

    model = get_model(config)
    model.to(device)

    learner = get_learner(config)(model, lr=hyper_param_config.task_lr, config=config)
    if pre_train:
        logging.warning(f'Loading checkpoint {last_checkpoint.name}')
        checkpoint = torch.load(last_checkpoint)
        learner.load_state_dict(checkpoint['model']['model'], strict=True)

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

    exp_conf = config.training_config.experiment_config
    conf_hash = config.stable_hash()

    dir = 'random_test' if not pre_train else 'test'
    if test_noise is not None:
        dir = f"{dir}_{test_noise.epsilon}_{expected_step}"
    else:
        dir = f"{dir}_0.0_{expected_step}"
    log_config = LoggingConfig(f'{conf_hash}_{learner.__class__.__name__}_{exp_conf.ways}_{exp_conf.shots}', dir,
                               log_dir=config.training_config.execution_config.tensorboard_dir)
    algorithm.test(log_config.logger,
                   device=device,
                   logging=True)


def experiment_with_stable_hash(exp, version = 'v0.1.1'):
    """
    Overwrite stable_hash function depending on versioning model. This allows previous experiments to be loaded with
    the same syntax and be used in newer implementations that leverages new functions. Make sure to check implemented
    defaults to make sure they match your expectations.
    Args:
        exp:
        version:

    Returns:

    """
    revert_exp = json.loads(exp.to_json())
    if version < 'v0.1.4':
        # Version 0.1.4 add outer-loop sampler config.
        del revert_exp['trainingConfig']['hyperParamConfig']['outerSamplingConfig']
        del revert_exp['trainingConfig']['testHyperParamConfig']['outerSamplingConfig']
    if version < 'v0.1.2':
        # Version 0.1.3 adds version, and differentiation between train and test shots.
        del revert_exp['version']
        del revert_exp['trainingConfig']['experimentConfig']['testShots']
    if version < 'v0.1.1':
        # Version v0.1.1 adds configurable contrastive views and innersampling config object.
        #
        del revert_exp['trainingConfig']['hyperParamConfig']['contrastiveViews']
        del revert_exp['trainingConfig']['hyperParamConfig']['innerSamplingConfig']
        del revert_exp['trainingConfig']['testHyperParamConfig']['contrastiveViews']
        del revert_exp['trainingConfig']['testHyperParamConfig']['innerSamplingConfig']

    revert_exp = json.dumps(revert_exp)
    stab_hash = get_str_hash(revert_exp)
    exp.stable_hash = lambda *args, **kwargs: stab_hash
    return exp


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--step', type=int, help='meta-epoch from which to load the model. Note that always the most '
                                                 'recently trained model will be loaded.', required=False, default=None)
    parser.add_argument('--config', type=str, help='configuration_file path to use for loading training data')
    sub_parsers = parser.add_subparsers(dest='action', required=True)

    jinja_parser = sub_parsers.add_parser('jinja', help="Run mode multiple generated experiment")
    jinja_parser.add_argument('--head', required=False, type=int, default=None, help="Set non standard head size (debugging mostly).")
    jinja_parser.add_argument('--switched', action='store_true', default=False)
    jinja_parser.add_argument('--index', help="Index option to run a specific experiment index of (deterministic)"
                                              " rendered templates. Useful for deployment with sbatch on a cluster.",
                              required=False, default=None, type=int)
    jinja_parser.add_argument('values', nargs='+', type=str)


    path_parser = sub_parsers.add_parser('path', help="Run mode multiple generated experiment")
    path_parser.add_argument('value', type=str)
    parsed_args = parser.parse_args()
    if parsed_args.action == 'jinja':
        logging.info("Performing testing with jinja generated config files.")
        experiments = render_templates(parsed_args, switched=parsed_args.switched)
        failed = []
        if (experiment_index := parsed_args.index) is not None:
            print(f"Running experiment with index: {experiment_index}")

            # calculate experiment HASH. Need to find a way to make this more persistent
            exp: Config = experiments[experiment_index]
            if exp.training_config.experiment_config.dataset == 'cifarfs':
                exp = experiment_with_stable_hash(exp, version='v0.1.0')
            else:
                exp = experiment_with_stable_hash(exp, version=exp.version)
            print(exp.stable_hash())

            logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
            main(exp, test_noise=None, expected_step=parsed_args.step)
        else:
            for exp in experiments:
                logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
                main(exp, pre_train=True)
            print(failed)


