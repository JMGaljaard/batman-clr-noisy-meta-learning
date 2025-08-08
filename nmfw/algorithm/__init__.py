"""
Provides implementations of learning algorithms, used for running meta-learning experiments.
"""
from typing import Type

from nmfw.algorithm.base import AbstractBaseAlgorithm, BaseAlgorithm, UnsupervisedBaseAlgorithm
from nmfw.algorithm.student_teacher import StudentTeacherAlgorithm
from nmfw.algorithm.decomposed import DecompositonInnerLearner
from nmfw.util.experiment.config import Config
from nmfw.util.experiment.definitions import Decomposition


def get_learning_algorithm(config: Config) -> Type[AbstractBaseAlgorithm]:
    """
    Function to retrieve Type of learning algorithm based on configuration file.
    Args:
        config (Config): Configuration object for learning experiment.

    Returns: Class type to start learning with.

    """


    if (dconf := config.learner_config.decomposed_config):
        return get_decomposition_learner(dconf.strategy)
    # if config.learner_config.algorithm in ['eigreptile', 'lazy']:
    #     return StudentTeacherAlgorithm
    return BaseAlgorithm


def get_decomposition_learner(type: Decomposition) -> Type[BaseAlgorithm]:
    """
    Function to get a type of decomposition learner.
    Args:
        type (Decomposition): Enum indicating the type of decomposition learner to employ.

    Returns: Type of BaseAlgorithm to be used.

    """
    return DecompositonInnerLearner
