from torch.utils.data import DataLoader


class _NoCollate:
    def __call__(self, x):
        return x


class MetaDataLoader(DataLoader):
    """
    Augmented version of MetaDataloader provided by PytorchMeta. This version allows for setting the number of workers,
    which allows to significantly speed up contastive dataloading with a FSL dataset.
    """
    def __init__(self, dataset, batch_size=1, shuffle=True, sampler=None,
                 batch_sampler=None, num_workers=1, collate_fn=None,
                 pin_memory=False, drop_last=False, timeout=0,
                 worker_init_fn=None, persistent_workers=False):
        if collate_fn is None:
            collate_fn = _NoCollate()

        super(MetaDataLoader, self).__init__(dataset, batch_size=batch_size,
                                             shuffle=shuffle, sampler=sampler, batch_sampler=batch_sampler,
                                             num_workers=num_workers, collate_fn=collate_fn,
                                             pin_memory=pin_memory, drop_last=drop_last, timeout=timeout,
                                             worker_init_fn=worker_init_fn, persistent_workers=persistent_workers,
                                             prefetch_factor=15)
