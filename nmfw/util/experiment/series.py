import copy
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Collection, Any, Optional, Tuple, Dict, Union
from frozendict import frozendict

from dataclasses_json import dataclass_json, LetterCase, config

from nmfw.util.experiment.config import AveragingConfig, OptimizerConfig, Config, LearnerConfig, LabelNoiseConfig
from nmfw.util.experiment.definitions import TargetNoise
from nmfw.util.experiment.util import merge_optional_dataclass


def _attr_setter(obj, attr, value):
    """
    Recursive
    :param obj:
    :param attr:
    :param value:
    :return:
    """
    if not isinstance(attr, list):
        attr = attr.split('.')
    if len(attr) == 1:
        setattr(obj, attr[0], value)
    else:
        _attr_setter(getattr(obj, attr[0]), '.'.join(attr[1:]), value)

@dataclass
class RangeDataclass(object):
    ignore = ['ignore']

    def collect_attrs(self, link: str = '', collection=None, skip_list = None) -> List[Any]:
        if collection is None:
            collection = list()
        for attr, val in vars(self).items():
            if attr not in self.ignore:
                n_link = f'{link}.{attr}'
                if isinstance(val, RangeDataclass):
                    val.collect_attrs(n_link, collection)
                elif val:
                    # Base case, adding configurable options.
                    res = []
                    for value in val:
                        # In this case the object itself can collect itself...
                        if isinstance(value, RangeDataclass):
                            value.collect_attrs(n_link, collection)
                        else:
                            res.append(value)
                    if res:
                        collection.append((n_link, res))
        return collection


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangedLabelNoiseConfig(RangeDataclass):
    type: Optional[TargetNoise]
    epsilon: Optional[List[str]]

    def collect_attrs(self, link: str = '', collection=None, skip_list = None) -> List[Any]:
        if self.epsilon is not None:
            collection.append((link, [LabelNoiseConfig(self.type, frozendict({"epsilon": eps})) for eps in self.epsilon]))
            return collection
        return collection


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangeExperimentConfig(RangeDataclass):
    ways: Optional[List[int]]
    shots: Optional[List[int]]
    test_samples: Optional[List[int]]
    meta_batches: Optional[List[int]] = field(metadata=config(field_name='numberBatches'))
    label_noise: List[RangedLabelNoiseConfig]
    reptile_batch: Optional[List[int]] = field(metadata=config(field_name='innerLoopBatchSize'))

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangeModelAveraging(RangeDataclass):
    type: Optional[str]
    args: Optional[List[float]]

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangeHyperParamConfig(RangeDataclass):
    inner_optimizer: Optional[List[OptimizerConfig]]
    outer_optimizer: Optional[List[OptimizerConfig]]
    inner_lr: Optional[List[float]] = field(metadata=config(field_name='innerLR'))
    outer_lr: Optional[List[float]] = field(metadata=config(field_name='outerLR'))
    regularization_coeff: Optional[List[float]]
    inner_loop_steps: Optional[List[int]]
    meta_batch_size: Optional[List[int]]
    default_model_avg: Optional[AveragingConfig]
    model_avg_configs: Optional[List[AveragingConfig]]
    model_averaging: List[AveragingConfig] = field(default_factory=list)


    def __post_init__(self):
        self.ignore += ['default_model_avg', 'model_avg_configs']
        if self.model_avg_configs:
            self.model_averaging = []
            for alt_mod_conf in self.model_avg_configs:
                updated_conf = merge_optional_dataclass(self.default_model_avg, alt_mod_conf, AveragingConfig)
                self.model_averaging.append(updated_conf)



@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangeRuntimeConfig(RangeDataclass):
    seed: Optional[Union[List[int], int]]


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangeExecutionConfig(RangeDataclass):
    save_model: List[bool]
    save_epoch_interval: List[int]
    save_model_path: List[str]
    epoch_save_start_suffix: List[str]
    epoch_save_end_suffix: List[str]
    tensorboard: List[bool]
    tensorboard_dir: List[str]
    oracle: Optional[List[bool]]

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangeTrainingConfig(RangeDataclass):
    hyper_param_config: Optional[RangeHyperParamConfig]
    experiment_config: Optional[RangeExperimentConfig]
    execution_config: Optional[RangeExecutionConfig]
    oracle: Optional[bool] = False




@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangeConfig(RangeDataclass):
    runtime_config: Optional[RangeRuntimeConfig]
    training_config: Optional[RangeTrainingConfig]
    learner_config: Optional[List[LearnerConfig]]


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass
class RangedConfig:
    ranges: RangeConfig
    config_file: Path = field(metadata=config(encoder=str, decoder=Path))

    def collect(self):
        return self.ranges.collect_attrs()


def build_experiments(range_conf: RangedConfig, default: Config) -> List[Config]:
    # Get parameters with set ranges
    variants = range_conf.collect()
    val_list = [vals for _, vals in variants]
    link_list = [link for link, _ in variants]
    # Generate all combinations
    combs = list(itertools.product(*val_list))
    # Build collection of experiments.
    res = []
    for comb in combs:
        version = copy.deepcopy(default)
        for link, var in zip(link_list, comb):
            _attr_setter(version, link[1:], var)
        res.append(version)

    return res
