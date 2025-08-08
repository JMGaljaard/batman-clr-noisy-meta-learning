import functools
import random
from typing import List

from learn2learn.data import transforms, DataDescription

from nmfw.dataset.noisy import NoisyDataDescription
from nmfw.dataset.noisy.noisy_meta_dataset import NoisyMetaDataset


class RemapNoisyLabels(transforms.TaskTransform):
    """
    Given samples from K classes, maps the labels to 0, ..., K, as well as create a noisy label sample. In addition,
    this allows for getting ground truth samples.
    """

    def __init__(self, dataset: NoisyMetaDataset, shuffle=True, index=False):
        """
        Task Tansformation to remap (potentially) noisy labels to 'provided' labels as well as ground truth labels.
        Args:
            dataset: NoisyMetaDataset object containing the noisy samples.
            shuffle: Indicator for re-ordering the labels for a provided task.
            random: Whether or not samples were drawn randomly, or according to (noisy) labels. Setting this to
                true will assume the problem is unsupervised, but labels will be made consistent to match dataloading,
                effectively creates tasks with a maximum level of underlying noise.
        """
        super(RemapNoisyLabels, self).__init__(dataset)
        self.dataset: NoisyMetaDataset = dataset
        self.shuffle: bool = shuffle
        self.index = index

    def remap(self, data, mapping, label, label_gt):
        data = [d for d in data]
        data[1] = mapping(label, label_gt)
        return data

    def __call__(self, task_description):
        if task_description is None:
            task_description = self.new_task()
        # TODO: Map to -1 instead of a new label. ONly needed for other option.
        # Get noisy labels from unified view, i.e. potentially noisy label
        noisy_labels = set(self.dataset.indices_to_labels[dd.index] for dd in task_description)
        # Get Clean label from the underlying 'clean' dataset.
        labels_gt = set(self.dataset.dataset.indices_to_labels[dd.index] for dd in task_description)

        noisy_labels = list(noisy_labels)
        # Get all GT labels that are not in the 'noisy' samples
        disjoint_gt = list(labels_gt.difference(noisy_labels))
        # Shuffle the two disjoint sets to ensure that no ordering leaks through the learning process.
        if self.shuffle:
            random.shuffle(noisy_labels)
            random.shuffle(disjoint_gt)
        # Merge the two labels with the found result.
        labels_gt = noisy_labels + disjoint_gt

        def mapping(label, label_gt):
            """
            Curried function to map samples to their (random) order. In addition, it assigns a label to the
            noisy samples. Note that the number of labels can exceed the number of N classes that are expected
            during training/testing!

            N.B. the ground-truth part for the return (second argument) may exceed the expected number of classes.
            One-hot encoding may thus not work directly.
            Args:
                label (int): Noisy label of sample of noisy dataset.
                label_gt (int): Ground truth label of the underlying clean dataset.

            Returns:
                Noisy few-shot learning label, in range [0, N-1], i.e., the number of classes in FSL learning.
                Clean few-shot learning label, with numbers that may exceed N-1 (as much as [0, N*K - 1], as each class
                clean label is given a unique index.

            """
            # x is class index
            return noisy_labels.index(label), labels_gt.index(label_gt)

        for indx, dd in enumerate(task_description):
            remap = functools.partial(
                    self.remap,
                    mapping=mapping,
                    label=self.dataset.indices_to_labels[dd.index],                 # Get potentially noisy label
                    label_gt=self.dataset.dataset.indices_to_labels[dd.index]       # Get clean label
            )
            dd.transforms.append(remap)
        return task_description


class RemapNoisyLabelsGT(transforms.TaskTransform):
    """
    Given samples from K classes, maps the labels to 0, ..., K, as well as create a noisy label sample. In addition,
    this allows for getting ground truth samples, in case the support set and/or query set are provided with clean
    samples.

    This Remap Implementation is needed to account for the case where a 'clean' sample is provided to a FSL instance.
    When a provided 'clean' samples' 'dirty' label would lie outside of the FSL instance, this would raise issues when
    re-partitioning a task to query samples, and support samples.
    """

    def __init__(self, dataset: NoisyMetaDataset, shuffle=True):
        super(RemapNoisyLabelsGT, self).__init__(dataset)
        self.dataset: NoisyMetaDataset = dataset
        self.shuffle: bool = shuffle

    def remap(self, data, mapping, supposed, label, label_gt):
        data = [d for d in data]
        data[1] = mapping(supposed, label, label_gt)
        return data

    def __call__(self, task_description: List[NoisyDataDescription]):
        if task_description is None:
            task_description = self.new_task()

        # Get noisy labels from unified view, i.e. potentially noisy label.
        noisy_labels = list(set(dd.supposed for dd in task_description))
        if self.shuffle:
            random.shuffle(noisy_labels)

        def mapping(supposed, label, label_gt):
            """
            Curried function to map samples to their (random) order. In addition, it assigns a label to the
            noisy samples -1 if they lay outside of the 'intended' underlying ground truth class, this is only needed
            for testing or oracle learning. Note

            N.B. tthat the number of classes can thus exceed the number of classes for 'clean' labels by 1 (-1 label).
            As such, one-hot encoding may thus not work directly.

            Args:
                supposed (int): Supposed index in a task, i.e. to which a sample 'ought' to correspond. As potentially
                    the samples of the support/query set are overruled by NoisyNWayKShot sampling, this supposed index
                    is required.
                label (int): Label to which a class corresponds, provided by a 'dirty' dataset.
                label_gt (int): Ground truth label of the underlying clean dataset.

            Returns:
                Noisy few-shot learning label, in range [0, N-1], i.e., the number of classes in FSL learning.
                Clean few-shot learning label, with numbers that may exceed N-1 (as much as [0, N*K - 1], as each class
                    clean label is given a unique index.
            """
            return noisy_labels.index(supposed), noisy_labels.index(label_gt) if supposed in noisy_labels else -1

        for dd in task_description:
            remap = functools.partial(
                    self.remap,
                    mapping=mapping,
                    supposed=dd.supposed,  # Get potentially noisy label
                    label=self.dataset.indices_to_labels[dd.index],
                    label_gt=self.dataset.dataset.indices_to_labels[dd.index]  # Get clean label
            )
            dd.transforms.append(remap)
        return task_description
