import datetime
import json
import learn2learn.vision.models
import os

import logging
import re
from pathlib import Path
from typing import List, Optional

import jinja2
import yaml

from nmfw.learner.sampler import default_sub_sampler, get_reptile_subsampler
from nmfw.models.cifar_cnn import CifarCNN
from nmfw.algorithm import get_learning_algorithm
from argparse import ArgumentParser

from nmfw.util.experiment import get_learner, get_outer_optimizer, get_loss_fn
from nmfw.util.experiment.loader import default_range_loader
from nmfw.util.experiment.logging import LoggingConfig
from nmfw.util.experiment.config import Config
from nmfw.util.experiment.series import build_experiments, RangedConfig
from nmfw.util.reproducability.checkpoint import load_checkpoint
from nmfw.util.reproducability.state import reproducible_dataloaders

def get_model(config: Config, max_pool=False):


    if config.training_config.experiment_config.dataset == 'cifarfs':
        return CifarCNN(output_size=config.training_config.experiment_config.ways)
    if config.training_config.experiment_config.dataset == 'omniglot':
        return learn2learn.vision.models.OmniglotCNN(output_size=config.training_config.experiment_config.ways)
    if config.training_config.experiment_config.dataset in ('cub', 'miniimagenet'):
        return learn2learn.vision.models.MiniImagenetCNN(output_size=config.training_config.experiment_config.ways,
                                                         max_pool=max_pool,
                                                         embedding_size=2304 if not max_pool else None)


def config_based_subsampler(config: Config):
    """
    Helper function to construct correct subsampler for an experiment.
    Args:
        config:

    Returns:

    """
    sampler = {
        "reptile": get_reptile_subsampler(config, test_samples=5),
        "eigreptile": get_reptile_subsampler(config, test_samples=5)
    }
    algorithm = config.learner_config.algorithm
    return sampler.get(algorithm, default_sub_sampler(config))


def main(config: Config, recover_path: Path = None, checkpoint_path: Optional[bool] = None):
    """
    Default 'run' behavior.
    Args:
        arguments ():

    Returns:

    """
    # Hack for being friendlier for Unix systems.
    import torch.multiprocessing
    torch.multiprocessing.set_sharing_strategy('file_system')

    runtime_config = config.runtime_config
    hyper_param_config = config.training_config.hyper_param_config

    time = datetime.datetime.now()

    loss_fn = get_loss_fn(config, uncorrelated=True)

    train_loader, validation_loader, test_loader = reproducible_dataloaders(config)

    device = torch.device('cuda' if runtime_config.cuda and torch.cuda.is_available() else 'cpu')
    model = get_model(config)
    model.to(device)
    learner = get_learner(config)(model, lr=hyper_param_config.task_lr, config=config)

    # Slow algorithm, i.e., taking steps w.r.t. second order derivative.
    meta_optimizer = get_outer_optimizer(config)(learner.parameters(), lr=hyper_param_config.meta_lr)
    epoch = 0
    inner_optimizer_state = None
    if checkpoint_path:
        # Also sets the reproducible random state.
        directory = Path(config.checkpoint_path(config.training_config.experiment_config.meta_batches)).parent
        if directory.exists() and len(checkpoints  := list(directory.glob('checkpoint*'))) != 0:
            # Find latest of latest run, expect it to contain epoch.
            last_checkpoint = max(checkpoints, key=os.path.getctime)

            learner, epoch, meta_optimizer, inner_optimizer = load_checkpoint(last_checkpoint, learner, meta_optimizer)
            if isinstance(inner_optimizer, torch.optim.Optimizer):
                # Currently the inner-optimizer is saved as a entity as a whole.
                inner_optimizer_state = inner_optimizer.state_dict()
            if epoch == config.training_config.experiment_config.meta_batches:
                print("Already run to completion")
                return True
        else:
            print("No checkpoint was found")

    elif checkpoint_path and not recover_path:
        msg = "Cannot expect to run with checkpoint path without a recovery path..."
        print(msg)
        raise Exception(msg)

    sampler = config_based_subsampler(config)
    algorithm = get_learning_algorithm(config)(learner,
                              meta_optimizer,
                              loss_fn,
                              config,
                              train_loader,
                              test_loader=test_loader,
                              val_loader=validation_loader,
                              subsampler=sampler)

    exp_conf = config.training_config.experiment_config
    conf_hash = config.stable_hash()
    print(conf_hash)
    log_config = LoggingConfig(f'{conf_hash}_{learner.__class__.__name__}_{time}_{exp_conf.ways}_{exp_conf.shots}', 0,
                               log_dir=config.training_config.execution_config.tensorboard_dir)
    config.save(log_config)
    algorithm.train(log_config.logger,
                    device=device,
                    offset=epoch,
                    optim_state=inner_optimizer_state)


def render_templates(parsed_args, switched = False) -> List[Config]:
    """

    Args:
        parsed_args:
        switched:  If set to true, consider the config as shared and templates as variable. I.e. switched/swapped
            execution.

    Returns:

    """
    exp_list, templates = [], []
    if not switched:
        template_paths = parsed_args.values
        values = yaml.safe_load(open(parsed_args.config).read())
        for template in template_paths:
            with open(template) as template_file:
                rendered_template = jinja2.Template(template_file.read()).render(**values)
                json_rendered = json.loads(rendered_template)
                for exp in json_rendered:
                    exp_list.append(Config.from_dict(exp))
    else:
        value_paths = parsed_args.values
        values_list = [yaml.safe_load(open(value_path).read()) for value_path in value_paths]
        template = jinja2.Template(open(parsed_args.config).read())
        for values in values_list:
            rendered_template = template.render(**values)
            json_rendered = json.loads(rendered_template)
            for exp  in json_rendered:
                exp_list.append(Config.from_dict(exp))

    return exp_list


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, help='configuration_file path to use for loading training data')
    parser.add_argument('--norecover', action='store_false', help='configuration_file path to use for loading training data')

    sub_parsers = parser.add_subparsers(dest='action', required=True)
    single_parser = sub_parsers.add_parser('single',  help="Run mode single experiment")
    multi_parser = sub_parsers.add_parser('multi', help="Run mode multiple generated experiment")
    default_parser = sub_parsers.add_parser('default', help="Run mode multiple generated experiment")
    jinja_parser = sub_parsers.add_parser('jinja', help="Run mode multiple generated experiment")
    jinja_parser.add_argument('--switched', action='store_true', default=False)
    jinja_parser.add_argument('--index', help="Index option to run a specific experiment index of (deterministic)"
                                              " rendered templates. Useful for deployment with sbatch on a cluster.",
                              required=False, default=None, type=int)
    jinja_parser.add_argument('values', nargs='+', type=str)
    parsed_args = parser.parse_args()
    if parsed_args.action == 'multi':
        regex_path = Path(parsed_args.config)

        assert regex_path.parent.is_dir()
        files = []
        for x in regex_path.parent.iterdir():
            a = re.search(str(regex_path.name), str(x))
            if a is not None:
                files.append(x)
        experiment_list = []
        for file in files:
            with open(str(file)) as f:
                range_config = RangedConfig.from_json(f.read())
            with open(str(range_config.config_file)) as f:
                deff = Config.from_json(f.read())
            col = range_config.collect()

            exps = build_experiments(range_config, deff)
            experiment_list += exps
        for exp in experiment_list:
            main(exp)
    elif parsed_args.action == 'default':
        experiments = list(default_range_loader(parsed_args))
        failed = []
        for exp in experiments:
            main(exp)

        print(failed)
    elif parsed_args.action == 'jinja':
        experiments = render_templates(parsed_args, switched=parsed_args.switched)

        failed = []
        if (experiment_index := parsed_args.index) is not None:
            print(f"Running experiment with index: {experiment_index}")
            exp = experiments[experiment_index]
            logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
            main(exp, checkpoint_path=parsed_args.norecover)
        else:
            for exp in experiments:
                logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
                main(exp)
            print(failed)
    else:
        regex_path = Path(parsed_args.config)
        with open(str(regex_path)) as f:
            config = Config.from_json(f.read())

        main(config)
