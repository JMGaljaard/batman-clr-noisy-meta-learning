from argparse import Namespace
from itertools import chain
from pathlib import Path

from nmfw.util.experiment.config import Config
from nmfw.util.experiment.series import RangedConfig, build_experiments, RangeConfig


def default_range_loader(args: Namespace):
    default_config = Path(args.config)

    range_directory = default_config.parent.joinpath('range')


    # Get all range paths, ending in json extension, to prevent other files
    # from being added.
    range_files = list(range_directory.glob('*.json'))

    experiment_list = []
    for range_file in range_files:
        with open(str(range_file)) as f:
            range_config = RangedConfig.from_json(f.read() , infer_missing=True)
        with open(str(range_config.config_file)) as f:
            deff = Config.from_json(f.read())

        exps = build_experiments(range_config, deff)
        experiment_list += exps

    with open(str(default_config)) as default:
        default_config = RangedConfig(RangeConfig.from_json(default.read(), infer_missing=True), None)
    all_experiments = [build_experiments(default_config, parsed_config) for parsed_config in experiment_list]


    return chain(*all_experiments)

