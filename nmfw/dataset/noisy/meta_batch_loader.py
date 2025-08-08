import torch.utils.data.dataloader
from torch.utils.data.dataloader import default_collate

from nmfw.dataset.transform.label_noise import NoiseBatchMetaCollate, UniformTargetNoiseFn


class UniformLabelNoiseBatchMetaLoader(torch.utils.data.dataloader.DataLoader):
    """
    Uniform intra-task loader for meta-learning. Meta-Batch loader implementation that allows for generating
    meta-batches that have a specific type of noise on the targets. This allows for creating for example conditionally
    independent samples at sample time.

    Important ot note is that a noisy sample maybe provided is true label in a future batch, as noise is not made
    consistent.
    """

    def __init__(self, dataset, batch_size=1, shuffle=True, sampler=None, num_workers=0,
                 pin_memory=False, drop_last=False, timeout=0, worker_init_fn=None, epsilon: float = None,
                 all_noise=False):
        if epsilon and epsilon > 0.0:
            col_fn = NoiseBatchMetaCollate(default_collate, UniformTargetNoiseFn(epsilon=epsilon), all_noise=all_noise)
        else:
            # Default collate to create coherent collapse
            col_fn = default_collate
        super(UniformLabelNoiseBatchMetaLoader, self).__init__(dataset,
                                                               batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                                                               batch_sampler=None, num_workers=num_workers,
                                                               collate_fn=col_fn, pin_memory=pin_memory,
                                                               drop_last=drop_last,
                                                               timeout=timeout, worker_init_fn=worker_init_fn)
