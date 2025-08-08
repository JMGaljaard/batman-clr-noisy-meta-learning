import logging
import random
from typing import Optional, List, Any
from learn2learn.data import DataDescription

from learn2learn.data import transforms

from nmfw.dataset.noisy.data_description import NoisyDataDescription
from nmfw.dataset.noisy.noisy_meta_dataset import NoisyMetaDataset


class RandomSamples(transforms.TaskTransform):
    """
    Adaptation from learn2learn FusedNWaykShot transform, to sample random images. Allows for meta-pretraining without
    labels. Allowing for UMTRA style learning,

    Notes:
        To ensure compatibilty with supervised loading/FusedNwayKShot, we accept the shots argument, but do not
        utilize it.
    """

    def __init__(self, dataset: NoisyMetaDataset,
                 n=2,
                 k= None,
                 replacement: bool = False,
                 filter_labels: Optional[List[Any]] = None):
        logging.info("Only use this FusedNWayKShot approach for evaluation on noise robustness, this will provide"
                     "knowledge to a meta learner about labels that it should not know.")
        super(RandomSamples, self).__init__(dataset)
        # Classes
        self.n = n
        self.k = k
        self.replacement = replacement

    def __reduce__(self):
        return RandomSamples, (self.dataset,
                               self.n,
                               self.k,
                               self.replacement)

    def new_task(self):
        """
        Create virtual new task, by sampling n*k random samples.
        Returns:

        """
        task_description = list()
        samples = random.sample(self.dataset.indices_to_labels.keys(), k=self.n)
        for indx in samples:
            task_description.append(NoisyDataDescription(indx, supposed_class=indx))
        return task_description

    def __call__(self, task_description):
        if task_description is None:
            return self.new_task()
        raise Exception('Not implemented')
