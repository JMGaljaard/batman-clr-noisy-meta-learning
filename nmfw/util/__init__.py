"""
Provides a series of utilities for meta-learning experiments in @project.
"""
from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from nmfw.util.experiment import Config

def is_contrastive_learner(conf: Config):
    """
    Helper function to establish whether a configuration is intended to train with a contrastive loss.
    Args:
        conf (Config): Parsed experiment configuration object.

    Returns:

    """
    classification_loss = {'CrossEntropy'}
    return conf.learner_config.loss_fn.value not in classification_loss
