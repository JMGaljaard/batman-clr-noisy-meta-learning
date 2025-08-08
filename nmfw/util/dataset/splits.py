from __future__ import annotations
from typing import Dict, Tuple, Union, Optional, List

import torch
from torch import Tensor

from nmfw.learner.contrastive import ContrastiveLoss
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from nmfw.util.experiment import Config


def get_split(category: str, batch: Union[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
              device: torch.device, shots=1) -> Tuple[Tensor, Tensor]:
    """
    Function to get a split of data from a batch of data (Pytorch-Meta). Will provide tuple containing  the
    input/X in the LHS, and targets/labels/Y in the RHS. The function assumes the data resides in system memory,
    and may require the data to load to the GPU when training on GPU.
    Args:
        category (str): Category, corresponding to the needed data.
        batch (dict): Dictionary containing the mapping of the catagories to data.
        device (torch.device): device to which the data must be loaded, providing the wrong device will

    Returns:

    """
    if isinstance(batch, dict):
        inputs, targets = batch[category]
        inputs = inputs.to(device=device)
        targets = targets.to(device=device)
        return inputs, targets
    else:
        (support_X, support_Y), (query_X, query_Y) = partition_task(batch[0], batch[1], shots=shots)
        return (support_X, support_Y) if category == 'train' else (query_X, query_Y)


def partition_task(data: torch.Tensor, labels: torch.Tensor, shots: int = 1,
                   ways = None) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """
    Adapted from [[Source]](https://github.com/learnables/learn2learn/blob/master/learn2learn/data/utils.py),
    allowing for multiple labels per-task. This can also be used for multiple-categorical labels/multi label datasets.

    **Description**

    Partitions a classification task into support and query sets.

    The support set will contain `shots` samples per class, the query will take the remaining samples.

    Assumes each class in `labels` is associated with the same number of samples in `data`, and that  the first index
    is relates to the intended label.

    **Arguments**

    * **data** (Tensor) - Data to be partitioned into support and query.
    * **labels** (Tensor) - Labels of each data sample, used for partitioning.
    * **shots** (int, *optional*, default=1) - Number of data samples per class in the support set.

    **Example**
    ~~~python
    X, y = taskset.sample()
    (X_support, y_support), (X_query, y_query) = partition_task(X, y, shots=5)
    ~~~
    """

    assert data.size(0) % labels.size(0) == 0
    unique_labels = labels[:, 0].unique()
    ways = ways or unique_labels.numel()
    data_shape = data.shape[1:]
    num_support = ways * shots
    num_query = data.size(0) - num_support
    assert num_query % ways == 0, 'Only query_shot == support_shot supported.'
    query_shots = num_query // ways
    support_data = torch.empty(
            (num_support,) + data_shape,
            device=data.device,
            dtype=data.dtype,
    )
    support_labels = torch.empty(
            (num_support, *labels.shape[1:]),
            device=labels.device,
            dtype=labels.dtype,
    )
    query_data = torch.empty(
            (num_query,) + data_shape,
            device=data.device,
            dtype=data.dtype,
    )
    query_labels = torch.empty(
            (num_query, *labels.shape[1:]),
            device=labels.device,
            dtype=labels.dtype,
    )
    for i, label in enumerate(unique_labels):
        support_start = i * shots
        support_end = support_start + shots
        query_start = i * query_shots
        query_end = query_start + query_shots

        # filter data
        label_data = data[labels[:, 0] == label]  # TODO: fancy index makes a copy.
        target_data = labels[labels[:, 0] == label]
        num_label_data = label_data.size(0)
        assert num_label_data == shots + query_shots, \
            'Only same number of query per label supported.'

        # set value of labels
        support_labels[support_start:support_end, :] = target_data[:shots]
        query_labels[query_start:query_end, :] = target_data[shots:]

        # set value of data
        support_data[support_start:support_end].copy_(label_data[:shots])
        query_data[query_start:query_end].copy_(label_data[shots:])
    # Transposed support labels in case they need to be split. If one dimensional
    return (support_data, support_labels.T), (query_data, query_labels.T)


def get_splits(
        batch: Union[Dict[str, torch.Tensor], List[torch.Tensor]], device: torch.device, contrastive: bool = False,
        shots: int = 1, ways=None) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]:
    """
    Helper to get a split of data from a batch of data (Pytorch-Meta). Will provide tuple containing  the
    input/X in the LHS, and targets/labels/Y in the RHS. The function assumes the data resides in system memory,
    and may require the data to load to the GPU when training on GPU.
    Args:
        batch (dict): Dictionary containing the mapping of the catagories to data.
        device (torch.device): device to which the data must be loaded, providing the wrong device will
        shots (int, *optional*, default=1): Number of shots to be used for the support

    Returns:
        Tensor containing support samples support_X
        Tensor containing support samples labels support_Y
        Tensor containing query samples query_X
        Tensor containing query samples labels query_Y

    """
    if isinstance(batch, dict):
        # In case of a pytorch-meta dataset.
        (support_X, support_Y), (query_X, query_Y) = batch['train'], batch['test']
        return tuple(tensor.to(device) for tensor in [support_X, support_Y, query_X, query_Y])
    else:
        # Learn2Learn style dataset: List (of BS), with each entry a task.
        support_X, support_Y, query_X, query_Y = list(), list(), list(), list()
        for fsl_instance in batch:
            X, Y = fsl_instance[0], fsl_instance[1]
            if len(Y) == 2:
                Y = torch.stack(Y).T
            else:
                Y = torch.stack((Y, Y)).T
            (inst_support_X, inst_support_Y), (inst_query_X, inst_query_Y) = partition_task(X.to(device), Y.to(device), shots=shots, ways=ways)
            support_X.append(inst_support_X)
            support_Y.append(inst_support_Y)
            query_X.append(inst_query_X)
            query_Y.append(inst_query_Y)

    return support_X, support_Y, query_X, query_Y


def get_unsupervised_splits(
        batch: Union[Dict[str, torch.Tensor], List[Tensor]], device: torch.device, contrastive: bool = False,
        shots: int = 1, ways=None) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]:
    """
    Unsupervised batch decollation function, where shots are assumed to be provided through augmentations. Meant for
    ProtoCLR, and UMTRA/CACTUS style learning, where shots are assumed to be of the same class. This allows for example
    to utilize pre-existing dataloaders/splitters for meta-learning/few-shot learning with minimal adaptation.
    Here effectively a `single' shot is used, as such, even for multiple shots, a single set of labels is provided.
        batch:
        device:
        contrastive:
        shots:
        ways:

    Returns:

    """
    # Learn2Learn style dataset: List (of BS), with each entry a task.
    support_X, support_Y, query_X, query_Y = list(), list(), list(), list()
    for fsl_instance in batch:
        features, labels = fsl_instance[0], fsl_instance[1]
        # [samples, augmentations, channels, width, height]
        assert len(features.size()) == 5
        ways, augmentations, _, _, _ = features.size()
        if len(labels) == 2:
            labels = torch.stack(labels)
        else:
            labels = torch.stack((labels, labels))
        labels = labels.to(device)
        # Augmentations are unsqueezed in order along first dimension of features tensor

        support_X.append(features[:, :shots].to(device))
        support_Y.append(labels)
        query_X.append(features[:, shots:].to(device))
        query_Y.append(labels)
    return support_X, support_Y, query_X, query_Y

def pre_process_task(task: Tuple, loss_fn: Optional[torch.nn.Module] = None):
    """
    Helper function to pre-process a task instance. This allows for example to utilize pre-existing dataloaders/splitters
    for meta-learning/few-shot learning with int learnign.
    Args:
        task (Tensor, Tensor, Tensor, Tensor): 4-tuple of Tensors containing support and query features and labels collated.

    Returns:
        (Tensor, Tensor, Tensor, Tensor):
    """
    if isinstance(loss_fn, ContrastiveLoss):
        # TODO: Move towards detecting [BS, Augmentations, channels, width, height]
        (support_X, support_Y, query_X, query_Y) = task

        # Collate augmentated FSL instance to a tensor with [N * K * n_views, channels, Height, Width]
        support_X = support_X.transpose(0, 1).reshape(-1, *support_X.shape[-3:])
        # Same for query set samples.
        query_X = query_X.transpose(0, 1).reshape(-1, *support_X.shape[-3:])
        return support_X, support_Y, query_X, query_Y
    else:
        return task


def pre_process_task_unsupervised(task: Tuple, loss_fn: Optional[torch.nn.Module] = None):
    """
    Helper function to pre-process a task that was generated as an 'unsupervised' task. Meant for ProtoCLR, and UMTRA/
    CACTUS style learning, where shots are assumed to be of the same class. This allows for example to utilize
    pre-existing dataloaders/splitters for meta-learning/few-shot learning.
    Args:
        task (Tensor, Tensor, Tensor, Tensor): 4-tuple of Tensors containing support and query features and labels collated.

    Returns:
        (Tensor, Tensor, Tensor, Tensor):
    """
    (support_X, support_Y, query_X, query_Y) = task

    # Collate augmentated FSL instance to a tensor with [N * K * n_views, channels, Height, Width]
    support_X = support_X.transpose(0, 1).reshape(-1, *support_X.shape[-3:])
    # Same for query set samples.
    query_X = query_X.transpose(0, 1).reshape(-1, *support_X.shape[-3:])
    return support_X, support_Y, query_X, query_Y