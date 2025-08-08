from copy import copy

import abc

import logging
import numpy as np
import random
from learn2learn.data.meta_dataset import MetaDataset
from typing import Optional, List, Any, Dict

from learn2learn.data import transforms


from nmfw.dataset.noisy.data_description import NoisyDataDescription

class SamplerTransform(abc.ABC):
    """
    A sampler transform object, that implements a (NoisyMetaDataset) aware noise transformation. This allows for the
    construction of noisy FSL tasks, where noise is added 'within' each task. Aimed at learning a noise rejection
    mechanism or evaluating on noise on new unseen data.
    """

    @abc.abstractmethod
    def __call__(self, task: List[NoisyDataDescription], indices_to_change: List[int],
                 ways: int, shots: int):
        """
        FUnction implementing the transformation on a tasks, utilzing embedded logic.
        Args:
            task (List[NoisyDatasDescription): Pre-corrupted list of samples of NoisyDataDescription
            indices_to_change: Iterable of indices in a task that are required to be altered.

        Returns:

        """

class SymmetricSwapSamplerTransform(SamplerTransform):
    """
    Simple intra task symmetric noise transform, which assigns pairs of 'confused' classes, and re-pairs them to become
    new tasks.

    Implements operation out-of-place, by using additional memory.
    """

    def get_task_derangement(self, ways):
        """
        Get reordered classes, such that no index between the derangement and 'way order' shares a value at any given
            index. Thereby ensuring that a one-to-one and onto mapping within a class can be created.
        Args:
            ways:

        Returns:

        """
        re_index = np.arange(ways)
        while np.isin(0, (new_index := np.random.permutation(re_index)) - re_index):
            continue
        return new_index

    def __call__(self, task: List[NoisyDataDescription], indices_to_change: List[int],
                 ways: int, shots: int):
        # Get size per-task (number support + number query)
        samples_per_class = len(task) // ways
        # Get number of corrupt samples. This must be one-to-one
        corrupt_per_class = len(indices_to_change) // ways
        # Get assingment of class_i --> class_j, such that no i == j, and each class occurs once.
        swap_lookup = {indx: target for indx, target in enumerate(self.get_task_derangement(ways))}

        updated_task: List[NoisyDataDescription] = copy(task)
        # Replace each sample in the new task, with its replacement within the task.
        for indx, corrupt_indx in enumerate(indices_to_change):
            # Get 'way' index of sample that we are replacing, and corruption index
            way_index = corrupt_indx // samples_per_class
            shot_index = indx % corrupt_per_class
            # Get index of sample that replaces current element
            replace_with_way = swap_lookup[way_index]
            replacement_index = replace_with_way * corrupt_per_class + shot_index
            # Use indices to swap elements
            sample: NoisyDataDescription = task[indices_to_change[replacement_index]]
            # Update task in updated task to return to caller.
            updated_task[corrupt_indx] = NoisyDataDescription(sample.index, task[corrupt_indx].supposed)
        return updated_task


class NoisyFusedNWayKShotTransform(transforms.TaskTransform):
    """
    Adaptation from learn2learn FusedNWaykShot transform, to allow for noisy meta-testing with a clean evaluation set.
    Generalized Noisy selection compatible N-way Kshot fused loader. This approach allows to select whether noise is
    sampled or clean samples are provided. Its intended purpose is to ease evaluation of datasets, not necessarily
    for training, as it will act as an oracle during training.
    """

    def __init__(self,
                 dataset: MetaDataset,
                 n: int = 2,
                 k_support: int = 1,
                 k_query: int = 1,
                 filter_labels: Optional[List[Any]] = None,
                 noise: float = 0.0,
                 transform: SamplerTransform = None):
        logging.info("Only use this FusedNWayKShot approach for evaluation on noise robustness, this will provide"
                     "knowledge to a meta learner about labels that it should not know.")
        super(NoisyFusedNWayKShotTransform, self).__init__(dataset)
        # Classes
        self.n = n
        # self.k = k_support + k_query # Equivalent to ordinary implementation.
        self.k_support = k_support
        self.k_query = k_query
        self.epsilon = noise

        if filter_labels is None:
            filter_labels = self.dataset.labels
        self.filter_labels = filter_labels
        self.filter = transforms.FilterLabels(self.dataset, self.filter_labels)
        self.transform = transform


    def __reduce__(self):
        return NoisyFusedNWayKShotTransform, (self.dataset,
                                     self.n,
                                     self.k_support,
                                     self.k_query,
                                     self.filter_labels)

    def new_task(self):
        """
        Generate new task in fused fashion. This assumes by default that noise is added in a uniform fashion over all
        classes.

        TODO: Implement indexing function to make type of evaluation noise easier to compare.
        Returns:

        """
        task_description: List[NoisyDataDescription] = []
        corrupted_indices: List[int] = []
        labels = self.filter_labels
        corrupt_per_support = int(round(self.epsilon * self.k_support))
        # Select n 'ways'
        selected_labels = random.sample(labels, k=self.n)

        # Step one, construct 'clean' class, and keep track of which support indices to corrupt
        for way, sl in enumerate(selected_labels):
            # Ensure that utilized elements don't occur as a 'Noisy' or 'Clean' sample for another class.
            indices = self.dataset.labels_to_indices[sl]
            way_samples = random.sample(indices, k=self.k_support + self.k_query)
            # Append the noisy data description
            task_description += [NoisyDataDescription(idx, sl) for idx in way_samples]
            # Calculate offset in indices
            begin = way * (self.k_support + self.k_query)
            corrupted_indices += random.sample(range(begin, begin+self.k_support), k=corrupt_per_support)
        return self.transform(task_description, corrupted_indices, self.n, self.k_support)

    def __call__(self, task_description):
        if task_description is None:
            return self.new_task()

        raise Exception("Cannot work in non fused setting.")

    def __call__(self, task_description):
        if task_description is None:
            return self.new_task()
        # Not fused:

        # TODO: Figure out whether this destroys the sample due to filtering out (accidentalty) samples that lay.
        # TODO: Test with notebook.
        return self.kshots(self.nways(self.filter(task_description)))
