"""
Provides a series of definitions used for parsing and configuring experiments.
"""
import copy
from enum import Enum, unique
from frozendict import frozendict

from nmfw.dataset.noisy.meta_batch_loader import UniformLabelNoiseBatchMetaLoader
from nmfw.util.experiment.definitions.decomposition import Decomposition
from nmfw.util.experiment.definitions.loss import Loss
from nmfw.util.experiment.definitions.noise import TargetNoise, NoiseSource
from nmfw.util.module import EWMAModule
from nmfw.util.optimizer.lr_optimizer import LinearDecreaseLR


class AverageDefinition(Enum):
    EWMA: EWMAModule

@unique
class LRSchedulerDefinition(Enum):
    LINEAR = 'linear'


def get_lr_scheduler(definition: LRSchedulerDefinition):
    mapping = {
        LRSchedulerDefinition.LINEAR: LinearDecreaseLR
    }
    return mapping[definition]


def get_dataloader_class(noise_type: TargetNoise, arguments: frozendict):
    """
    Get partially applied dataloader class reference, allows to pass configuration to the dataloader without having to
    provide arguments manually/dynamically during instantiation-time.
    Args:
        noise_type ():
        arguments ():

    Returns:

    """
    mapping = {
        TargetNoise.UNIFORM: UniformLabelNoiseBatchMetaLoader
    }
    clss = mapping[noise_type]
    noise_args = copy.deepcopy(arguments)
    def curried_application(*args, **kwargs):
        return clss(*args, **kwargs, **noise_args)
    return curried_application
