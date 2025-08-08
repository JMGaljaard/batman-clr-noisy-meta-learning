import unittest

from src.dataset.benchmarks import noisy_fc100_taskset
from src.dataset.noisy.noisy_meta_dataset import SymmetricNoiseTransform
from src.util.reproducability.state import init_reproducibility


def get_dataset(epsilon_symmetric: float):
    """
    Helper function to reduce code duplication in fc100 test.
    Args:
        epsilon_symmetric: Epsilon to utilize for instantiating noisy dataset.

    Returns:
        Noisy dataset for FC100.

    """
    return noisy_fc100_taskset(
            train_ways=5,
            train_samples=20,
            test_samples=20,
            root="./data",
            train_noise=SymmetricNoiseTransform(epsilon=epsilon_symmetric),
            test_noise=SymmetricNoiseTransform(epsilon=epsilon_symmetric),
            validation_noise=SymmetricNoiseTransform(epsilon=epsilon_symmetric)
    )


class SharedAsserts:
    """
    Helper class to run shared tests on shared assertions.
    """

    def test_overlap_splits_train(self):
        train, valid, test = self.dataset

        self.assertSetEqual(set(train.labels_to_indices.keys()).intersection(valid.labels_to_indices.keys()), set())
        self.assertSetEqual(set(train.labels_to_indices.keys()).intersection(test.labels_to_indices.keys()), set())

    def test_overlap_splits_test(self):
        train, valid, test = self.dataset

        self.assertSetEqual(set(test.labels_to_indices.keys()).intersection(train.labels_to_indices.keys()), set())
        self.assertSetEqual(set(test.labels_to_indices.keys()).intersection(valid.labels_to_indices.keys()), set())

    def test_overlap_splits_validation(self):
        train, valid, test = self.dataset

        self.assertSetEqual(set(valid.labels_to_indices.keys()).intersection(train.labels_to_indices.keys()), set())
        self.assertSetEqual(set(valid.labels_to_indices.keys()).intersection(test.labels_to_indices.keys()), set())

    def test_replication(self):
        for split in self.dataset:
            self.assertSetEqual(set(split._noisy_labels_to_indices.keys()), set(split.dataset.labels_to_indices.keys()),
                                msg="Label->indices mapping should have same keys (classes) as underlying clean dataset.")


class ZeroNoiseShared(SharedAsserts, unittest.TestCase):
    dataset, _ = get_dataset(0)


class MaxNoiseShared(SharedAsserts, unittest.TestCase):
    dataset, _ = get_dataset(1.0)


class SomeNoiseShared(SharedAsserts, unittest.TestCase):
    dataset, _ = get_dataset(0.5)


class FullyNoisyTestCase(unittest.TestCase):

    COMPLETE_NOISE = 1.0
    datasets, _ = get_dataset(COMPLETE_NOISE)


    def setUp(self):
        init_reproducibility(42, True)

    def test_clean_empty_labels(self):
        train, valid, test = self.datasets

        self.assertEqual(train._clean_indices_to_labels, dict(), msg="Clean indices should be empty")
        self.assertEqual(test._clean_indices_to_labels, dict(), msg="Clean indices should be empty")
        self.assertEqual(valid._clean_indices_to_labels, dict(), msg="Clean indices should be empty")

    def test_same_indices_fc100(self):
        train, valid, test = self.datasets

        self.assertSetEqual(set(train._noisy_indices_to_labels.keys()), set(train.dataset.indices_to_labels.keys()))
        self.assertSetEqual(set(test._noisy_indices_to_labels.keys()), set(test.dataset.indices_to_labels.keys()))
        self.assertSetEqual(set(valid._noisy_indices_to_labels.keys()), set(valid.dataset.indices_to_labels.keys()))


    def test_replication(self):
        train, valid, test = self.datasets
        self.assertSetEqual(set(train._noisy_labels_to_indices.keys()), set(train.dataset.labels_to_indices.keys()),
                            msg="Label->indices mapping should have same keys (classes) as underlying clean dataset.")


class CleanDataLoader(unittest.TestCase):

    NO_NOISE = 0.0

    datasets, _ = get_dataset(NO_NOISE)

    def setUp(self):
        init_reproducibility(42, True)

    def test_clean_empty_labels(self):
        train, valid, test = self.datasets

        shared_message = "Noisy and clean should be equals"
        self.assertEqual(train._clean_indices_to_labels, train._noisy_indices_to_labels, msg=shared_message)
        self.assertEqual(test._clean_indices_to_labels, test._noisy_indices_to_labels, msg=shared_message)
        self.assertEqual(valid._clean_indices_to_labels, valid._noisy_indices_to_labels, msg=shared_message)

    def test_same_indices_fc100(self):
        train, valid, test = self.datasets

        shared_msg = "Dictionary lookup of noisy and clean setup should be equal."
        self.assertDictEqual(train._noisy_indices_to_labels, train.dataset.indices_to_labels, msg=shared_msg)
        self.assertDictEqual(valid._noisy_indices_to_labels, valid.dataset.indices_to_labels, msg=shared_msg)
        self.assertDictEqual(test._noisy_indices_to_labels, test.dataset.indices_to_labels, msg=shared_msg)


class ReproducibleTest(unittest):
    """
    TODO: Implement reproducible dataloader test with stored (on disk/binary) reference mappings.

    """

    pass