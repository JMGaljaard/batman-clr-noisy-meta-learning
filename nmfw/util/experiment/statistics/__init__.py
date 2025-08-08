from collections import OrderedDict
from dataclasses import dataclass, fields, field
from typing import List

import torch

@dataclass
class TeacherStatistics():
    """
    Dataclass to contain statistics of performance on query set (i.e. testing the adapted model).
    """
    accuracy: float = 0.0
    accuracy_gt: float = 0.0
    loss: float = 0.0
    loss_gt: float = 0.0

    def scale(self, other):
        self.accuracy *= other
        self.accuracy_gt *= other
        self.loss *= other
        self.loss_gt *= other


def merge_teacher_stats(accum: TeacherStatistics, up: TeacherStatistics):
    """
    Makes sure to ask the correct values ot emrge
    Args:
        accum:
        up:

    Returns:

    """
    return TeacherStatistics(
            accum.accuracy + up.accuracy,
            accum.accuracy_gt + up.accuracy_gt if up.accuracy_gt else 0,
            accum.loss + up.loss,
            accum.loss_gt + up.loss_gt if up.loss_gt else 0
    )

@dataclass()
class AdaptationStatistics():
    """
    Dataclass to contain statisitc of performance on support set (i.e. adaptation). Note that teacher is assumed to
    be set as well, but defaults to 0.0, as it is optional for most learners.
    """
    adaptation_accuracies: List[float] = field(default_factory=list)
    adaptation_accuracies_gt: List[float] = field(default_factory=list)
    adaptation_losses: List[float] = field(default_factory=list)
    adaptation_losses_gt: List[float] = field(default_factory=list)

    # For teacher models
    teacher_loss: float = 0.0
    teacher_loss_gt: float = 0.0
    teacher_acc: float = 0.0
    teacher_acc_gt: float = 0.0


@dataclass
class MetaBatchStatistic:
    """
    Datacontainer class for per-meta-batch statistics.
    """
    # Scalar statistics
    query_loss_accum: torch.Tensor
    query_loss_gt_accum: torch.Tensor
    query_acc_accum: torch.Tensor
    query_acc_gt_accum: torch.Tensor
    # Performance on support sets.
    adapt_losses: torch.Tensor
    adapt_losses_gt: torch.Tensor
    # Performance on query sets.
    adapt_accuracies: torch.Tensor
    adapt_accuracies_gt: torch.Tensor

    # For teacher models
    adapt_teachers: TeacherStatistics = TeacherStatistics()
    test_teachers: TeacherStatistics = TeacherStatistics()


    def __init__(self, device: torch.device, config, train: bool=True):
        """
        Args:
            device:
            config:
            train: Boolean indicating whether statistics for training or testing should be kept.
                This is needed for example for SOTA training of Reptile.
        """
        self.query_loss_accum = torch.tensor(0.0, device=device)    # Accums the losses on query sets after adaptation
        self.query_loss_gt_accum = torch.tensor(0.0, device=device)    # Accums the losses on query sets after adaptation

        self.query_acc_accum = torch.tensor(0.0, device=device)     # Accums the final accuracy on query set
        self.query_acc_gt_accum = torch.tensor(0.0, device=device)  # Accums the final accuracy on query set GT

        if train:
            inner_steps = config.training_config.hyper_param_config.inner_loop_steps
        else:
            inner_steps = config.training_config.test_hyper_param_config.inner_loop_steps
        self.adapt_losses = torch.zeros(inner_steps)
        self.adapt_losses_gt = torch.zeros(inner_steps)
        self.adapt_accuracies = torch.zeros(inner_steps)
        self.adapt_accuracies_gt = torch.zeros(inner_steps)

    def scale_stats(self, scale_batch):
        """
        Scale all statistics that were collected to prevent manually scaling the attriubtes fo teh object.
        Args:
            scale_batch ():

        Returns:

        """
        for field in fields(self):
            attr = getattr(self, field.name)
            if isinstance(attr, torch.Tensor):
                attr.mul_(scale_batch)
            else:
                attr.scale(scale_batch)
    def get_scalars(self):
        return OrderedDict

    def merge_task_stat(self,
                        outer_loss,
                        outer_accuracy,
                        o_acc_gt,
                        adap_stat: AdaptationStatistics) -> None:
        """
        Function to aggregate (mean) per-task statistics to create a MetaBatchStatistic object.
        Args:
            outer_loss: Loss on query set data.
            outer_accuracy: Accuracy on query set data.
            o_acc_gt: Accuracy of query set data based on groundtruth in case of noisy learning.
            adap_stat: Inner-loop optimization process statistics, based on support-set data.

        Returns: None

        """
        self.adapt_losses += torch.stack(adap_stat.adaptation_losses).flatten().detach()
        self.query_loss_accum += outer_loss.detach().item()

        self.query_acc_accum += outer_accuracy
        if o_acc_gt is not None:
            self.query_acc_gt_accum += o_acc_gt

        if adap_stat.adaptation_losses_gt:
            self.adapt_losses_gt += torch.stack(adap_stat.adaptation_losses_gt).flatten()
        # Accumulate Adaptation (inner-loop) accuracies
        self.adapt_accuracies += torch.tensor(adap_stat.adaptation_accuracies).flatten()
        if adap_stat.adaptation_accuracies_gt:
            self.adapt_accuracies_gt += torch.tensor(adap_stat.adaptation_accuracies_gt).flatten()

    def merge_teacher_stat(self, inner_stat: TeacherStatistics, outer_stat: TeacherStatistics):
        """
        Specific implementation to aggregate statistics (mean) for teacher models. Allowing to keep track (and thus
        calculate) the performance difference during training/testing for a model.
        Args:
            inner_stat (TeacherStatistics): Statistics (loss, accuracy) of teacher module on support data.
            outer_stat (TeacherStatistics): Statistics (loss, accuracy) of teacher module on query data.

        Returns:

        """
        self.adapt_teachers = merge_teacher_stats(self.adapt_teachers, inner_stat)
        self.test_teachers = merge_teacher_stats(self.test_teachers, outer_stat)

    def __add__(self, other: "MetaBatchStatistic"):
        self.query_loss_accum += other.query_loss_accum.detach()
        self.query_loss_gt_accum += other.query_loss_gt_accum.detach()
        self.query_acc_accum += other.query_acc_accum.detach()
        self.query_acc_gt_accum += other.query_acc_gt_accum.detach()
        # Performance on support sets.
        self.adapt_losses += other.adapt_losses.detach()
        self.adapt_losses_gt += other.adapt_accuracies_gt.detach()
        # Performance on query sets.
        self.adapt_accuracies += other.adapt_accuracies.detach()
        self.adapt_accuracies_gt += other.adapt_accuracies_gt.detach()
        return self