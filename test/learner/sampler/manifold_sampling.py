import numpy as np
import pytest as pytest

from learner.sampler import get_manifold_sampler, get_batched_manifold_sampler


configurations = [(5, 5, 5), (5, 3, 5), (5, 3, 3), (4, 20, 3), (4, 7, 55)]


def manifold_sampler(ways=1, shots=1, views=1):
    return get_manifold_sampler(
            None, sample_views=2, sample_shots=1, sample_ways=None, views=views, shots=shots, ways=ways, steps=1,
            contrastive=True
    )


def get_labels(ways, shots, views):
    return np.arange(ways).repeat(shots)


@pytest.mark.parametrize("ways,shots,views", configurations)
class TestManifoldSampler:

    def test_labels_match(self, ways, shots, views):
        sample_indices, sample_labels = next(manifold_sampler(ways, shots, views)(None, None))
        labels = get_labels(ways, shots, views)
        expected = np.arange(ways)
        assert np.array_equal(labels[sample_labels.flatten()], expected), "Require to b e..."

    def test_shots_match(self, ways, shots, views):
        sample_indices, sample_labels = next(manifold_sampler(ways, shots, views)(None, None))
        shot_1, shot_2 = sample_indices[:ways] % shots, sample_indices[ways:] % shots
        assert np.array_equal(shot_1, shot_2), "Require each shot to match"

    def test_class_match(self, ways, shots, views):
        sample_indices, sample_labels = next(manifold_sampler(ways, shots, views)(None, None))
        bs = ways * shots
        shot_1, shot_2 = sample_indices[:ways] % bs // shots, sample_indices[ways:] % bs // shots
        assert np.array_equal(shot_1, shot_2), "Require classes of each 'shot' to be equal"


def bat_manifold_sampler(ways=1, shots=1, views=1, sample_views=2):
    return get_batched_manifold_sampler(
            None, sample_views=sample_views, sample_shots=1, sample_ways=None, views=views, shots=shots, ways=ways, steps=1,
            contrastive=True
    )


@pytest.mark.parametrize("ways,shots,views", configurations)
class TestBatchManifoldSampler:

    def test_labels_match(self, ways, shots, views):
        sample_indices, sample_labels = next(bat_manifold_sampler(ways, shots, views)(None, None))
        labels = get_labels(ways, shots, views)
        expected = np.tile(np.arange(ways), (1, shots)).flatten()
        assert np.array_equal(labels[sample_labels.flatten()], expected), "Require to b e..."

    def test_shots_match(self, ways, shots, views):
        sample_indices, sample_labels = next(bat_manifold_sampler(ways, shots, views)(None, None))
        shot_1, shot_2 = sample_indices[:, 0, :] % shots, sample_indices[:, 1, :] % shots
        assert np.array_equal(shot_1, shot_2), "Require each shot to match"

    def test_class_match(self, ways, shots, views):
        sample_indices, sample_labels = next(bat_manifold_sampler(ways, shots, views)(None, None))
        bs = ways * shots
        shot_1, shot_2 = sample_indices[:, 0, :] % bs // shots, sample_indices[:, 1, :] % bs // shots
        assert np.array_equal(shot_1, shot_2), "Require classes of each 'shot' to be equal"

    def test_views_dont_match(self, ways, shots, views):
        sample_indices, sample_labels = next(bat_manifold_sampler(ways, shots, views)(None, None))
        bs = ways * shots
        view_1, view_2 = sample_indices[:, 0, :] // bs, sample_indices[:, 1, :] // bs
        assert np.all(view_1 != view_2)

    def test_all_selected_unique(self, ways, shots, views):
        sample_indices, sample_labels = next(bat_manifold_sampler(ways, shots, views, sample_views=views)(None, None))
        assert len(np.unique(sample_indices)) == ways * views * shots