import abc
import logging
import pickle
import random
from collections import defaultdict
from typing import Dict, List, Optional

from learn2learn.data import MetaDataset
from torch.utils.data import Dataset


class LabelNoiseTransform(abc.ABC):
    """
    Base class of implementation of label noise target transform.
    """

    def __init__(self, epsilon, *args, **kwargs):
        self.epsilon = epsilon

    @staticmethod
    def class_weight(labels_to_indices):
        """
        By default, each class has a same class-weight, i.e. assuming uniform sampling, with balanced classes.
        Overwriting this method allows for adding class imbalance.

        Args:
            labels_to_indices (Dict[int, List[int]): Dictionary mapping labels to indices, to get the number of classes.

        Returns (Dict[int, float]): Mapping of class_id/labels to weight (which is constant).

        """
        classes = len(labels_to_indices.keys())
        weight = 1 / classes
        return {class_id: weight for class_id in labels_to_indices.keys()}

    @abc.abstractmethod
    def transform(self, indices_to_labels, labels_to_indices) -> (
            Dict[int, int], Dict[int, List[int]], Dict[int, int], Dict[int, List[int]]):
        pass


class SymmetricNoiseTransform(LabelNoiseTransform):
    """
    Implementation of Symmetric (uniform) Noise Transform. Each sample is selected with equal likelihood, and gets
    and offset (uniformly) to be assigned to one of the other classes in a dataset.

    It is important to note that this noise is persistent. A
    """

    def __init__(self, epsilon, *args, **kwargs):
        super().__init__(epsilon, *args, **kwargs)

    def transform(self, indices_to_labels, labels_to_indices) -> (
    Dict[int, int], Dict[int, List[int]], Dict[int, int], Dict[int, List[int]]):
        """
        Transformer function to create SymmetricNoisy Label transform for l2l MetaDatasets. N.B. this implementation is
        not fast, but only requires to be run at the start of the experiment.

        fixme: Rewrite (partly) using numpy to speed up selection, generation and mapping of labels.
        Args:
            indices_to_labels:
            labels_to_indices:

        Returns:

        """
        if self.epsilon <= 0.0:
            logging.warning("Adding label noise seq. to zero is equivalent to running without noise."
                            "Returning clean mappings as noisy mappings. This behavior may change in a future release.")
            return indices_to_labels, labels_to_indices, indices_to_labels, labels_to_indices
        labels = labels_to_indices.keys()
        if len(labels) == 0:
            msg = "Cannot create sample-able dataset without any labels!"
            logging.fatal(msg=msg)
            raise ValueError(msg)
        # Create lookups for noisy and clean data (for guaranteed generation)
        noisy_indices: repr(defaultdict[int, int]) = dict()  # Needed to append list of indices
        noisy_labels: Dict[int, List[int]] = defaultdict(list)  # Can be set one after-another.

        gt_indices_to_labels: Dict[int, int] = dict()  # Will be updated with ground truth
        gt_labels_to_indices: Dict[int, List[int]] = dict()  # Will be set using 'ground-truth' split
        for cls, indices in labels_to_indices.items():
            # TODO: ALLOW FOR FOR SCALING CLASSES
            class_weight = 1

            select_indices = list(range(len(indices)))
            random.shuffle(select_indices)
            # Split list
            len_noisy = int(class_weight * self.epsilon * len(indices))
            noisy, clean = select_indices[:len_noisy], select_indices[len_noisy:]
            # If only two labels, we can only permit having 2
            uniform_class_sample = random.choices(list(set(labels) - {cls}), k=len_noisy)
            for offset, index in zip(uniform_class_sample, noisy):
                noisy_label = offset
                noisy_labels[noisy_label].append(indices[index])  # Append index to noisy list
                noisy_indices[indices[index]] = noisy_label  # Set mapping in noisy dict

            # fixme: Don't shuffle the indices, create inverse mapping
            gt_labels_to_indices[cls] = [indices[indx] for indx in clean]  # Set list of clean indices
            gt_indices_to_labels.update({indx: cls for indx in gt_labels_to_indices[cls]})  # Merge with clean mapping
        return noisy_indices, noisy_labels, gt_indices_to_labels, gt_labels_to_indices


class UnsupervisedNoiseTransform(LabelNoiseTransform):
    """
    Noise transform implementation for `Unsupervised` noise, using the interpretation that sampling in an unsupervised
    fashion equals to sampling from a completely corrupt dataset. Note that the transform is a No-OP, to allow for
    datasets like omniglot to be loaded from a config.

    N.B. if you want different types of noise during training and testing, pass different types of noise arguments
    to the fabricator functions, so that you can initialize the datasets as needed.
    """

    def transform(self, indices_to_labels, labels_to_indices) -> (
            Dict[int, int], Dict[int, List[int]], Dict[int, int], Dict[int, List[int]]):
        """
        NOOP, to ensure that implementation remains consistent accross multiple learners.
        Args:
            indices_to_labels:
            labels_to_indices:

        Returns:

        """
        return indices_to_labels, labels_to_indices, indices_to_labels, labels_to_indices

    def __init__(self, *args, **kwargs):
        super().__init__(epsilon = 1.0)


class NoisyMetaDataset(MetaDataset):
    """
    GenericWrapper for making 'ordinary' Datasets, noisy, by allowing to wrap an pre-existing dataset.

    This acts as a 'MetaDataset', where the most important part is to change the behavior of bookkeeping of clean and
    noisy samples.
    """

    def __init__(self, dataset: Dataset, noise_transform: LabelNoiseTransform, bookkeeping: Optional[Dict] = None):
        """

        Args:
            dataset (Dataset): Dataset, to be wrapped in a MetaDatset to create clean bookkeeping.
            noise_transform: Implementation of label-noise as a transformation on the label.
            seed (Optional[int]): (Optional) seed to create specific partitions of noisy dataset.
        """
        self.dataset: MetaDataset = dataset
        self._noise_transform = noise_transform
        if not bookkeeping:

            e_map, e_ind, c_map, clean_ind = self._noise_transform.transform(self.dataset.indices_to_labels,
                                                                             self.dataset.labels_to_indices)
            self._noisy_labels_to_indices: Dict[int, List[int]] = e_ind
            self._noisy_indices_to_labels: Dict[int, int] = e_map
            self._clean_labels_to_indices: Dict[int, List[int]] = clean_ind
            self._clean_indices_to_labels: Dict[int, int] = c_map

            self._bookkeeping = {
                'noisy_indices_to_train': self._noisy_indices_to_labels,
                'noisy_labels_to_train': self._noisy_labels_to_indices,
                'clean_indices_to_train': self._clean_indices_to_labels,
                'clean_labels_to_train': self._clean_labels_to_indices,
                'labels': self.dataset.labels
            }
        else:
            logging.info("Recovering bookkeeping from provided argument.")
            self._bookkeeping = bookkeeping
            self._noisy_indices_to_labels = self._bookkeeping['noisy_indices_to_train']
            self._noisy_labels_to_indices = self._bookkeeping['noisy_labels_to_train']
            self._clean_indices_to_labels = self._bookkeeping['clean_indices_to_train']
            self._clean_labels_to_indices = self._bookkeeping['clean_labels_to_train']
        self.labels = list(self._clean_labels_to_indices.keys())
        self.clean_labels = list(self._clean_indices_to_labels.keys())

    @property
    def labels_to_indices(self) -> Dict[int, List[int]]:
        """
        Property implementation to allow compatibility with ordinary TaskDataset. Using this functionality will return
        a unified view of both noisy and clean data.

        Returns:
            Dictionary containing a mapping of label to a list of indices corresponding to the labels.

        """
        if hasattr(self, 'unified_view_labels'):
            return self.unified_view_labels
        else:
            self.unified_view_labels = {key: self._clean_labels_to_indices[key] + self._noisy_labels_to_indices[key]
                                        for key in self._clean_labels_to_indices.keys()}
            return self.unified_view_labels

    @property
    def indices_to_labels(self) -> Dict[int, int]:
        """
        Property to get unified indices to labels of merged dictionaries. This to allow for 'ordinary' few-shot
        learning with an underlying noisy (consistent) dataset.
        Returns:
            Dictionary containing a mapping of indices to labels.

        """
        if hasattr(self, 'unified_view_indices'):
            return self.unified_view_indices
        else:
            # Create union of existing labels
            self.unified_view_indices = {**self._clean_indices_to_labels, **self._noisy_indices_to_labels}
            return self.unified_view_indices

    def record_bookkeeping(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self._bookkeeping, f, protocol=-1)
