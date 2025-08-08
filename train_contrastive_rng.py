import datetime
import logging
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional

import train_contrastive
from nmfw.algorithm import UnsupervisedBaseAlgorithm
from nmfw.util.experiment import get_learner, get_outer_optimizer, get_loss_fn, get_subsampler
from nmfw.util.experiment.config import Config
from nmfw.util.experiment.logging import LoggingConfig
from nmfw.util.reproducability.checkpoint import load_checkpoint
from nmfw.util.reproducability.state import reproducible_dataloaders
from train import render_templates


def main(config: Config, recover_path: Path = None, checkpoint_path: Optional[bool] = None, max_step=None):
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

    train_loader, validation_loader, test_loader = reproducible_dataloaders(config,
                                                                            contrastive_views=config.training_config.hyper_param_config.contrastive_views,
                                                                            unsupervised=True)

    device = torch.device('cuda' if runtime_config.cuda and torch.cuda.is_available() else 'cpu')
    # Run with larger dimension head.
    model = train_contrastive.get_model(config)
    model.to(device)
    learner = get_learner(config)(model, lr=hyper_param_config.task_lr, config=config)

    # Slow algorithm, i.e., taking steps w.r.t. second order derivative.
    meta_optimizer = get_outer_optimizer(config)(learner.parameters(), lr=hyper_param_config.meta_lr)
    epoch = 0
    inner_optimizer_state = None
    if checkpoint_path:
        # Also sets the reproducible random state.
        directory = Path(config.checkpoint_path(config.training_config.experiment_config.meta_batches)).parent
        if directory.exists() and len(checkpoints := list(directory.glob('checkpoint*'))) != 0:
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

    # Unsupervised uses all samples for query, so no sub-sampler provided.
    algorithm = UnsupervisedBaseAlgorithm(
            learner,
            meta_optimizer,
            loss_fn,
            config,
            train_loader,
            test_loader=test_loader,
            val_loader=validation_loader,
            subsampler=get_subsampler(config),
            query_sampler=None
    )

    exp_conf = config.training_config.experiment_config
    conf_hash = config.stable_hash()
    print(conf_hash)
    log_config = LoggingConfig(f'{conf_hash}_{learner.__class__.__name__}_{time}_{exp_conf.ways}_{exp_conf.shots}', 0,
                               log_dir=config.training_config.execution_config.tensorboard_dir)
    config.save(log_config)
    algorithm.train(log_config.logger,
                    device=device,
                    offset=epoch,
                    optim_state=inner_optimizer_state,
                    max_step=max_step)


if __name__ == '__main__':
    parser = ArgumentParser()

    parser.add_argument('--config', type=str, help='configuration_file path to use for loading training data')
    parser.add_argument('--norecover', action='store_false',
                        help='configuration_file path to use for loading training data')
    parser.add_argument('--max', type=int, default=None,
                        help='Allow to stop training before reaching end of training.')
    sub_parsers = parser.add_subparsers(dest='action', required=True)
    jinja_parser = sub_parsers.add_parser('jinja', help="Run mode multiple generated experiment")
    jinja_parser.add_argument('--switched', action='store_false', default=False)
    jinja_parser.add_argument('--index', help="Index option to run a specific experiment index of (deterministic)"
                                              " rendered templates. Useful for deployment with sbatch on a cluster.",
                              required=False, default=None, type=int)
    jinja_parser.add_argument('values', nargs='+', type=str)
    parsed_args = parser.parse_args()
    if parsed_args.action == 'jinja':
        experiments = render_templates(parsed_args, switched=parsed_args.switched)

        failed = []
        if (experiment_index := parsed_args.index) is not None:
            print(f"Running experiment with index: {experiment_index}")
            exp = experiments[experiment_index]
            logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
            main(exp, checkpoint_path=parsed_args.norecover, max_step=parsed_args.max)
        else:
            for exp in experiments:
                logging.warning(f"Running with noise: {exp.training_config.experiment_config.label_noise}")
                main(exp)
            print(failed)
    else:
        raise NotImplementedError('Contrastive training is limited!')
