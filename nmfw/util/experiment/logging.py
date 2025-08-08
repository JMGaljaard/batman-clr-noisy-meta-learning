from dataclasses import dataclass
from pathlib import Path
from typing import Union

from tensorboardX import SummaryWriter


from nmfw.util.experiment.statistics import MetaBatchStatistic


def log_scalars(mb_stat: MetaBatchStatistic,
                batch_idx: int,
                writer: SummaryWriter,
                train: bool):
    """
    Function to log meta-learning scalars during training process for each meta-batch/meta-step of the
    training process. N.B. that it is assumed that all data is provided in a dataclass itself.
    Args:
        mb_stat (MetaBatchStatistic): Container object for metrics on meta-batch level.
        batch_idx ():
        writer ():
        train ():

    Returns:

    """
    name = 'train' if train else 'test'

    # Inner learner
    writer.add_scalar(f'loss/inner_{name}_adapt',mb_stat.adapt_losses[-1].detach(), global_step=batch_idx)
    writer.add_scalar(f'loss_gt/inner_{name}_adapt',  mb_stat.adapt_losses_gt[-1].detach(), global_step=batch_idx)
    writer.add_scalar(f'acc/inner_{name}_adapt', mb_stat.adapt_accuracies[-1].detach(), global_step=batch_idx)
    writer.add_scalar(f'acc_gt/inner_{name}_adapt', mb_stat.adapt_accuracies_gt[-1].detach(), global_step=batch_idx)
    # Meta-performance
    writer.add_scalar(f'loss/meta_{name}_query', mb_stat.query_loss_accum.detach(), global_step=batch_idx)
    writer.add_scalar(f'loss_gt/meta_{name}_query', mb_stat.query_loss_gt_accum.detach(), global_step=batch_idx)
    writer.add_scalar(f'acc/meta_{name}_query', mb_stat.query_acc_accum.detach(), global_step=batch_idx)
    writer.add_scalar(f'acc_gt/meta_{name}_query', mb_stat.query_acc_gt_accum.detach(), global_step=batch_idx)


def log_curves(mb_stat: MetaBatchStatistic,
               batch_indx: int,
               writer: SummaryWriter,
               train: bool) -> None:
    """
    Function to log track of histograms during training/testing.
    Args:
        mb_stat (MetaBatchStatistic): Container object for metrics on meta-batch level.
        writer ():
        train ():

    Returns:

    """
    # TODO: Implement based on this.
    # https://stackoverflow.com/a/68851567/14661801
    name = 'train' if train else 'test'
    for indx, (train_loss, train_loss_gt, train_acc, train_acc_gt) in enumerate(zip(mb_stat.adapt_losses,
                                                                                    mb_stat.adapt_losses_gt,
                                                                                    mb_stat.adapt_accuracies,
                                                                                    mb_stat.adapt_accuracies_gt)):
        writer.add_scalars(f'inner_{name}', {f'/{batch_indx}/loss': train_loss,
                                              f'/{batch_indx}/loss_gt': train_loss,
                                             f'/{batch_indx}/acc': train_acc,
                                             f'/{batch_indx}/acc_gt': train_acc_gt}, indx)


@dataclass
class LoggingConfig:
    experiment: str
    repetition: Union[int, str] = 0
    log_dir: str = 'logging'

    def generate_path(self) -> Path:
        # TODO: Fix mistake
        return Path(f'{self.log_dir}/{self.experiment}/{self.repetition}')

    @property
    def logger(self):
        return SummaryWriter(
                log_dir=str(self.generate_path()),
                filename_suffix=f'{self.experiment}_{self.repetition}')


def update_progress(train_mb_stat: MetaBatchStatistic, test_mb_stat: MetaBatchStatistic, pbar):
    """
    Helper function to update progress bar for training performance of meta-learning progress.
    Args:
        train_mb_stat (MetaBatchStatistic): MetaBatch statistic to log progress of training (adaptation).
        test_mb_stat (MetaBatchStatistic): MetaBatch statisit to log progress of testing (validation).
        pbar (object): Progressbar object to update

    Returns:

    """
    pbar.set_postfix(train_o_accuracy=f'{train_mb_stat.query_acc_accum.item():0.3f}',
                     train_o_accuracy_gt=f'{train_mb_stat.query_acc_gt_accum.item():0.3f}',
                     train_o_loss=f'{train_mb_stat.query_loss_accum.item():0.3f}',
                     train_i_accuracy=f'{train_mb_stat.adapt_accuracies[-1].item():0.3f}',
                     train_i_accuracy_gt=f'{train_mb_stat.adapt_accuracies_gt[-1].item():0.3f}',
                     train_i_loss=f'{train_mb_stat.adapt_losses[-1].item():0.3f}',
                     test_accuracy=f'{test_mb_stat.query_acc_accum.item():0.3f}',
                     test_accuracy_gt=f'{test_mb_stat.query_acc_gt_accum:0.3f}',
                     test_loss=f'{test_mb_stat.query_loss_accum.item():0.3f}',
                     test_i_accuracy=f'{test_mb_stat.adapt_accuracies[-1].item():0.3f}',
                     test_i_accuracy_gt=f'{test_mb_stat.adapt_accuracies_gt[-1].item():0.3f}',
                     test_i_loss=f'{test_mb_stat.adapt_losses[-1].item():0.3f}')