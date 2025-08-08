import copy

import json

import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional

import logging
from torchvision import transforms as TF

from nmfw.algorithm import get_learning_algorithm
from nmfw.dataset.transform import SymmetricSwapSamplerTransform

from nmfw.learner.sampler import default_sub_sampler, get_reptile_subsampler
from nmfw.dataset.benchmarks import get_dataset_size, get_config_noisy_taskset_with_evaluation_noise
from nmfw.util.experiment import get_learner
from nmfw.util.experiment.config import Config, get_str_hash
from nmfw.util.experiment.logging import LoggingConfig
from nmfw.util.dataset import MetaDataLoader

from train import render_templates
from train_contrastive import get_model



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
            config.training_config.test_hyper_param_config.inner_loop_steps = 10
            config.training_config.test_hyper_param_config.task_lr = 0.00001
            subsampler = default_sub_sampler(config)  #

        if config.learner_config.algorithm in ('maml', 'fomaml'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 10
            subsampler = default_sub_sampler(config)  #

        if config.learner_config.algorithm in ('imaml'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 10
            subsampler = default_sub_sampler(config)  #

    if param == 'miniimagenet':
        if config.learner_config.algorithm in ('reptile', 'eigreptile'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 15
            config.training_config.test_hyper_param_config.task_lr = 0.001
            subsampler =default_sub_sampler(config)  #
        if config.learner_config.algorithm in ('imaml', 'maml', 'fomaml'):
            config.training_config.test_hyper_param_config.inner_loop_steps = 15
            config.training_config.test_hyper_param_config.task_lr = 0.001
            subsampler = default_sub_sampler(config)  #
    return subsampler

def test_load_transform(config: Config):
    if config.training_config.experiment_config.dataset == 'miniimagenet':
        # Models were trained with a bug, resulting in inverted images being loaded. This resolves the issue.
        # The issue was caused by transforming
        return lambda _: TF.Compose([TF.Lambda(lambda X:   ( X ) / 255.0)])
    else:
        return None

def main(config: Config, pre_train: bool = True, dimension: Optional[int] = None, test_noise: Optional[float] = None,
         expected_step: float = None, alt_path = Path("../data/"), adaptation_style='maml_like'):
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
    if alt_path:
        directory = alt_path.joinpath(Path(config.checkpoint_path(config.training_config.experiment_config.meta_batches)).parent)
    else:
        directory = Path(config.checkpoint_path(config.training_config.experiment_config.meta_batches)).parent
    if expected_step is None:
        expected_step = config.training_config.experiment_config.meta_batches
    else:
        pass
        # expected_step = round(config.training_config.experiment_config.meta_batches * expected_step)
    # In case multiple exist, take latest.
    try:
        last_checkpoint = max(directory.glob(f'*_{expected_step}_*'), key=os.path.getctime)
    except:
        print(directory)
        exit(-1)
    import torch.multiprocessing
    torch.multiprocessing.set_sharing_strategy('file_system')

    loss = torch.nn.CrossEntropyLoss()

    #
    subsampler = set_test_config(config)

    hyper_param_config = config.training_config.hyper_param_config
    # test_hyper_param_config = config.training_config.test_hyper_param_config

    # In case test_noise is 0.0, pass None, which results in no noise being added.
    task_sets = get_config_noisy_taskset_with_evaluation_noise(
            config,
            test_samples=32*32*2,
            support_transform=SymmetricSwapSamplerTransform(),
            resize=get_dataset_size(config),
            alt_path=directory,
            noise_level=test_noise,
    )

    tst_loader = MetaDataLoader(dataset=task_sets.test, batch_size=1, num_workers=1)
    device = torch.device('cuda')
    model = get_model(config, hidden=128 if config.training_config.experiment_config.dataset =='cifarfs' else None)
    model.to(device)

    learner = get_learner(config)(model, lr=hyper_param_config.task_lr, config=config)
    if pre_train:
        logging.warning(f'Loading checkpoint {last_checkpoint.name}')
        checkpoint = torch.load(last_checkpoint)
        learner.load_state_dict(checkpoint['model']['model'], strict=True)

    if adaptation_style == 'maml_like':
        empty = torch.nn.Linear(128, 5, device=device)
        empty.weight.data.fill_(0.0)
        empty.bias.data.fill_(0.0)
        if config.training_config.experiment_config.dataset in ['omniglot', 'miniimagenet']:
            learner.module.classifier = torch.nn.Sequential(learner.module.classifier,  empty)
        else:
            learner.module.linear = torch.nn.Sequential(learner.module.linear, empty)

    algorithm = get_learning_algorithm(config)(
            learner,
            None,
            loss,
            config,
            train_loader=None,
            val_loader=None,
            test_loader=tst_loader,
            subsampler=subsampler
    )

    exp_conf = config.training_config.experiment_config
    conf_hash = config.stable_hash()

    dir = 'random_test' if not pre_train else 'test'
    if test_noise is not None:
        dir = f"{dir}_{test_noise}_symswap_{expected_step}"
    else:
        dir = f"{dir}_0.0_symswap_{expected_step}"
    log_config = LoggingConfig(f'{conf_hash}_{learner.__class__.__name__}_{exp_conf.ways}_{exp_conf.shots}', dir,
                               log_dir=config.training_config.execution_config.tensorboard_dir)
    algorithm.test(log_config.logger,
                   device=device,
                   logging=True)





if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--noise', type=float, help='Amount of noise to use', default=0.0)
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

        print(f"Running experiment with indices 0-{len(experiments)-1}")
        failed = []
        exp_idx = {
            'cifarfs': "v0.1.1",
            'miniimagenet': 'v0.1.3',
            'omniglot': None
        }
        for noise_level in [0.4]:
            for exp in experiments:
                try:
                    # calculate experiment HASH. Need to find a way to make this more persistent
                    # CifarFS ->

                    exp = experiment_with_stable_hash(copy.deepcopy(exp), exp_idx.get(
                            exp.training_config.experiment_config.dataset
                    ) or exp.version)


                    print(exp.stable_hash())
                    logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
                    main(exp, test_noise=noise_level)
                except:
                    failed.append(exp.stable_hash())
        print(failed)
        print(len('failed'))


