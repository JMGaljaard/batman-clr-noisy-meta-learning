from learn2learn.data import DataDescription


class NoisyDataDescription(DataDescription):
    """
    Data description container that extends the functionality of learn2learns DataDescription. This container also
    contains the data/information of a samples 'supposed' class, i.e. the ith class that was sampled for an FSL
    instance. This allows for disseminating between samples that are provided and noisy, and samples that are provided
    by an 'oracle'.

    This implementation is needed to allow for in either the support set or the query set. For experiments with
    completely noisy data, refer to DataDescription and FusedNWayKShot, instead.

    For experiments with 'known' clean data, this functionality is not needed, unless meta-testing requires it.
    """

    def __init__(self, index: int, supposed_class: int):
        super(NoisyDataDescription, self).__init__(index)
        self.supposed = supposed_class

    def __repr__(self):
        return f'NoisyDataDescription(index={self.index}, supposed_class={self.supposed})'