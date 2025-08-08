from __future__ import annotations
import typing

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Any, T, Callable, Union, Dict

import torch
from dataclasses_json import dataclass_json, LetterCase, config
from frozendict import frozendict
# noinspection PyProtectedMember
from torch.nn.modules.loss import _Loss
from torch.utils.data import DataLoader
# from torchmeta.datasets.helpers import omniglot, cifar_fs, miniimagenet, tieredimagenet

from nmfw.util.experiment.definitions import LRSchedulerDefinition, get_lr_scheduler, TargetNoise, Decomposition, \
    NoiseSource
from nmfw.util.experiment import Loss
from nmfw.util.module import EWMAModule, AverageModule
from nmfw.util.module.loss import proximal_weight_decay
from nmfw.util.experiment.definitions.sampling import SamplingType

if typing.TYPE_CHECKING:
    from nmfw.util.experiment.logging import LoggingConfig

# fixme: Differentiate between types of dataclasses to be used in conjunction with label noise.
# __dataset_lookup = frozendict({
#     "omniglot": omniglot,
#     "cifarfs": cifar_fs,
#     "miniimagenet": miniimagenet,
#     "tieredimagenet": tieredimagenet
# })

__regularization_lookup = frozendict({
    'proximal_decay': proximal_weight_decay,
    'l2': lambda model: sum(torch.norm(module, p=2) for module in model.parameters())
})

__average_lookup = frozendict({
    'ewma': EWMAModule      # SWA implementation for inner-loop learners.
})


def get_str_hash(config: str):
    """
    Helper function to calulcate MD5sum of a string representation of a config.
    Args:
        config:

    Returns:

    """
    return hashlib.md5(config.encode('utf-8')).digest().hex()


def get_hash(config: "Config"):
    return get_str_hash(config.to_json())


def __generic_lookup(term, lookup) -> T:
    return lookup[term]


def _regularizer_lookup(regularization) -> Optional[Callable[[...], _Loss]]:
    return __generic_lookup(regularization, __regularization_lookup)

def _dataset_lookup(config) -> Callable[[...], DataLoader]:
    """
    Helper function to get helper function to instantiate dataset. Currently, only Omniglot is supported.
    Returns: Callable that can be called to instantiate dataset.

    """
    dataset = str.lower(config.training_config.experiment_config.dataset)
    if not (
    noise_source := config.training_config.experiment_config.label_noise) or noise_source == NoiseSource.INSTANCE_LEVEL:
        return __generic_lookup(dataset, __dataset_lookup)
    else:
        raise NotImplementedError("Underlying dataset noise not implemented for Pytorch Meta.")


def _average_lookup(config) -> Optional[AverageModule]:
    avg_conf = config.training_config.hyper_param_config.model_averaging
    if avg_conf:
        average = str.lower(avg_conf.avg_type)
        return __generic_lookup(average, __average_lookup)

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class RuntimeConfig:
    seed: Union[int, Tuple[int]] = 42
    cuda: bool = False
    download: bool = False
    data: Optional[str] = './data'


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class LRScedulerConfig:
    type: LRSchedulerDefinition
    arguments: frozendict

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class OptimizerConfig:
    type: str
    args: frozendict
    learning_rate_scheduler: Optional[LRScedulerConfig] = None


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class AveragingConfig:
    args: Optional[Tuple[Any, ...]]
    avg_type: Optional[str] = field(metadata=config(field_name="type"), default=None)

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class SamplingConfig:
    strategy: SamplingType = field(metadata=config(field_name='type'), default=SamplingType.BATCH)
    args: Optional[Dict[str, Union[str, int, float]]] = None

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class HyperParameterConfig:
    inner_optimizer: OptimizerConfig
    outer_optimizer: OptimizerConfig
    meta_bs: int = field(metadata=config(field_name="metaBatchSize"))
    task_lr: float = field(metadata=config(field_name="innerLR"))
    meta_lr: float = field(metadata=config(field_name="outerLR"))
    inner_loop_steps: int
    regularization_coeff: Optional[float]
    model_averaging: Optional[AveragingConfig] = None
    contrastive_views: Optional[int] = None
    inner_sampling_config: Optional[SamplingConfig] = None
    outer_sampling_config: Optional[SamplingConfig] = None
@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class ExecutionConfig:
    save_model: bool = True
    save_epoch_interval: int = 1
    save_model_path: str = 'models'
    epoch_save_start_suffix: str = 'checkpoint'
    epoch_save_end_suffix: str = 'final'
    tensorboard: bool = True
    tensorboard_dir: str = 'logging'


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class LabelNoiseConfig:
    type: TargetNoise
    config: frozendict
    noise_source: Optional[NoiseSource] = None


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class ExperimentConfig:
    meta_batches: int = field(metadata=config(field_name='numberBatches'))
    dataset: str
    ways: int = 5                   # Number of different classes in support/adaptation and query/test set.
    shots: int = 5                  # Number of samples PER CLASS in support/adaptation set
    test_shots: Optional[int] = None
    test_samples: int = 15          # Number of samples PER CLASS in query/test set.
    number_workers: int = 1         # Dataloader workers
    test_interval: int = 1          # Interval between meta-testing the trained model.
    label_noise: Optional[LabelNoiseConfig] = None
    reptile_batch: Optional[int] = field(metadata=config(field_name='innerLoopBatchSize'), default=None)

    def __post_init__(self):
        if self.test_shots is None:
            logging.info("Setting testing shots to shots (default behavior)!")
            self.test_shots = self.shots

@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class DecompositionConfig:
    strategy: Decomposition
    decomposed: bool = True # Whether to use the decomposition learner.


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class ZeroingConfig:
    period: int = 1         # How often the module should be tiered.


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class LearnerConfig:
    algorithm: str
    first_order: bool
    zeroing_config: Optional[ZeroingConfig] = None
    regularization: Optional[str] = None
    shared_optim_state: bool = False
    decomposed_config: DecompositionConfig = None
    loss_fn: Optional[Loss] = field(default=Loss.CrossEntropy, metadata=config(field_name='loss'))


@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class TrainingConfig:
    hyper_param_config: HyperParameterConfig
    execution_config: ExecutionConfig
    experiment_config: ExperimentConfig
    test_hyper_param_config: HyperParameterConfig = field(default=None)
    oracle: bool = field(default=False)

    def __post_init__(self):
        if self.test_hyper_param_config is None:
            logging.warning("Setting testing hyper-parameters to testing parameters!")
            self.test_hyper_param_config = self.hyper_param_config


def _create_or_verify(path: str, config: dataclass_json):
    file = Path(path)
    parent = file.parent
    parent.mkdir(parents=True, exist_ok=True)
    backup_config = parent.joinpath('config.json')
    if not backup_config.is_file():
        with open(str(backup_config), 'w') as backup_file:
            backup_file.write(config.to_json())


# noinspection PyTypeChecker
@dataclass_json(letter_case=LetterCase.CAMEL)
@dataclass(frozen=False)
class Config:
    runtime_config: RuntimeConfig
    training_config: TrainingConfig
    learner_config: LearnerConfig
    version: str = 'v0.1.4'

    def get_seed(self):
        return self.runtime_config.seed

    def get_gpu(self):
        return self.runtime_config.cuda

    def get_dataset(self):
        return _dataset_lookup(self)

    def get_regularizer(self) -> Optional[Callable[[...], _Loss]]:
        if self.learner_config.regularization:
            regularization = str.lower(self.learner_config.regularization)
            return _regularizer_lookup(regularization)

    def checkpoint_path(self, epoch: int, t: str = None) -> Path:
        exec_conf = self.training_config.execution_config
        lr_conf = self.learner_config
        config_hash = self.stable_hash()
        if t is None:
            t = time.time()
            path = f'{exec_conf.save_model_path}/{config_hash}/{exec_conf.epoch_save_start_suffix}_{epoch}_{lr_conf.algorithm}_{t}'
        else:
            path = f'{exec_conf.save_model_path}/{config_hash}/{exec_conf.epoch_save_start_suffix}_{lr_conf.algorithm}_{t}'
        _create_or_verify(path, self)
        return path


    def get_meta_lr_scheduler(self, optim: torch.optim.Optimizer, offset: int = -1):
        lr_sched_config = self.training_config.hyper_param_config.outer_optimizer.learning_rate_scheduler
        if lr_sched_config:
            return get_lr_scheduler(lr_sched_config.type)(optim, **lr_sched_config.arguments,
                                                          init_lr=self.training_config.hyper_param_config.meta_lr,
                                                          max_epoch=self.training_config.experiment_config.meta_batches,
                                                          last_epoch=offset)

    def is_first_order(self):
        return self.learner_config.first_order

    def stable_hash(self):
        return get_hash(self)

    def get_average_module(self, module: torch.nn.Module) -> Optional[torch.nn.Module]:
        class_ref = _average_lookup(self)
        if self.training_config.hyper_param_config.model_averaging:
            conf_args = self.training_config.hyper_param_config.model_averaging.args
            return class_ref(module, *conf_args)

    def save(self, log_config: LoggingConfig):
        path = log_config.generate_path()
        store_path = path.joinpath("experiment.conf.json")
        os.makedirs(path, exist_ok=True)
        with open(str(store_path), 'w+') as f:
            # noinspection PyTypeChecker
            f.write(self.to_json())
