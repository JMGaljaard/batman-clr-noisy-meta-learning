import abc
from collections import OrderedDict
from typing import List, Union, Tuple, Optional

import numpy as np
import torch
from torch.utils.data.dataset import Dataset as TorchDataset


class TargetNoiseFn(abc.ABC):

    @abc.abstractmethod
    def __call__(self, inp: Union[Tuple[torch.Tensor, torch.Tensor], List[torch.Tensor]]):
        """
        Function to collate and potentially transform the target noise
        Args:
            inp ():

        Returns:

        """
        pass


class UniformTargetNoiseFn(TargetNoiseFn):
    """
    Target transform function for unfirom target/label noise on a (meta) dataset.
    """

    def __init__(self, epsilon: float):
        self._epsilon = epsilon

    def __call__(self, inp: Union[Tuple[torch.Tensor, torch.Tensor], List[torch.Tensor]]):
        """
        Function to transform a torch.Tensor containing the entire meta-batch of information. It is assumed that a
        `default_collate` precedes the application of this mpapping funciton.
        Args:
            inp (Union[Tuple[torch.Tensor, torch.Tensor], List[torch.Tensor]]): List of targets to be transformed.

        Returns: Original input with apppended label noise assuming uniform noise.

        """
        inp, labels = inp
        clss = torch.max(labels) # Assumes zero-indexed
        samples = int(len(labels) * self._epsilon)
        indices = np.random.choice(np.arange(len(labels)),  size=samples, replace=False)
        # todo: discuss the type of noise that is realistic of real-life running.
        # A uniform sample over other samples is equivalent to adding an index with offset [1, num_classes - 1]
        offsets = np.random.randint(1, clss, samples)
        noise = labels.detach().clone()
        for indx, offset in zip(indices, offsets):
            noise[indx] += offset
        # Prevent out-of-index error
        noise %= clss + 1
        # During unpacking this will result in (X, true_label, noise)
        return inp, torch.stack([noise, labels])


class NoiseBatchMetaCollate(object):

    def __init__(self, collate_fn, target_noise_fn, all_noise: bool = False):
        """

        Args:
            collate_fn (): Collate function to map a torch-meta dataset into a collated representation.
            target_noise_fn (): Pre-applied/curried noise function configured to run with a specific amount of noise.
            all_noise (bool): Defaults to false, but allows for uniform noise to be applied on the
        """
        super(NoiseBatchMetaCollate, self).__init__()
        self.collate_fn = collate_fn
        self.target_noise_fn = target_noise_fn
        self.all_noise = all_noise

    def collate_task(self, task, key: Optional[str] = None) -> Union[OrderedDict[str, TorchDataset], TorchDataset]:
        """
        Function to collate a task (assuming pytorch-meta datset style, so dataset per category in a few-shot learning
        task).
        Args:
            task (Union[TorchDataset, OrderedDict[str, Iterable[TorchDataset]]]): Task to collate (flatten) into an
                OrderedDict for training and testing.
            key (str, *, default = None): Key of a subtask/dataset, allows to perform different behavior between 'test' and
                'train dataset. By default, None.

        Returns: Dictionary containing the train (support) and test (query) set of a few-shot learning dataset. By
        defaults to adding only noise on the support set.
        """
        if isinstance(task, TorchDataset):
            pre_noise_collate = self.collate_fn([task[idx] for idx in range(len(task))])
            if key == 'train' or self.all_noise:
                return self.target_noise_fn(pre_noise_collate)
            else:
                return pre_noise_collate
        elif isinstance(task, OrderedDict):
            return OrderedDict([(key, self.collate_task(subtask, key=key))
                                for (key, subtask) in task.items()])
        else:
            raise NotImplementedError()

    def __call__(self, batch):
        return self.collate_fn([self.collate_task(task) for task in batch])

