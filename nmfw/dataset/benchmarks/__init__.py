"""
The benchmark modules provides unified interface for noisy datasets, following the learn2learn dataset definition.
It provides train/validation/test TaskDatasets and TaskTransforms for pre-defined datasets.
This utility is useful for researchers to compare new algorithms against existing benchmarks, in a noisy setting.
"""
from __future__ import annotations

import learn2learn as l2l
import logging
import pickle as pkl
import torchvision.transforms
import typing
from learn2learn.data.transforms import FusedNWaysKShots, TaskTransform
from learn2learn.data.transforms import FusedNWaysKShots, LoadData, ConsecutiveLabels
from learn2learn.vision.benchmarks import BenchmarkTasksets
from pathlib import Path
from typing import Dict, Callable, List, Union, Optional
from typing import Tuple

from nmfw.dataset.transform import SamplerTransform, NoisyFusedNWayKShotTransform
from nmfw.dataset.benchmarks.noisy_cub import noisy_cub_taskset
from nmfw.dataset.benchmarks.noisy_miniimagenet import noisy_miniimagenet_taskset, _wrap_dataset as wrap_miniimagenet, get_default_miniimagenet_transform as miniimagenet_default_transform
from nmfw.dataset.benchmarks.noisy_cifar_fs import noisy_cifar_fs_taskset, _wrap_dataset as wrap_cifarfs, \
    default_cifar_transform
from nmfw.dataset.benchmarks.noisy_fc100 import noisy_fc100_taskset, _wrap_dataset as wrap_fc100
from nmfw.dataset.benchmarks.noisy_omniglot import noisy_omniglot_taskset, _wrap_dataset as wrap_omniglot, \
    _get_transforms as omniglot_transforms, omniglot_default_transform

from nmfw.dataset.benchmarks.noisy_omniglot import noisy_omniglot_taskset
from nmfw.dataset.noisy.contrastive_transforms import ContrastiveTaskTransform, CifarTranform, OmniglotTransform, \
    ImagenetTransform
from nmfw.dataset.noisy.noisy_meta_dataset import LabelNoiseTransform, NoisyMetaDataset, UnsupervisedNoiseTransform, \
    SymmetricNoiseTransform
from nmfw.dataset.noisy.transformations import RemapNoisyLabels, RemapNoisyLabelsGT

if typing.TYPE_CHECKING:
    from nmfw.util.experiment.config import Config

if typing.TYPE_CHECKING:
    from nmfw.util.experiment import Config

_TASKSET_NOMINAL_SIZE: Dict[str, int] = {
    'omniglot': 28,
    'fc100': 32,
    'cifarfs': 32,
    'miniimagenet': 84,
    'cub': 84
}

_TASKSETS: Dict[str, Callable] = {
    'omniglot': noisy_omniglot_taskset,
    'fc100': noisy_fc100_taskset,
    'cifarfs': noisy_cifar_fs_taskset,
    'miniimagenet': noisy_miniimagenet_taskset,
    'cub': noisy_cub_taskset
}

_CONTRASTIVE_AUGMENTATION_LOOKUP = {
    'cifarfs': CifarTranform,
    'fc100': CifarTranform,
    'omniglot': OmniglotTransform,
    'cub': ImagenetTransform,
    'miniimagenet': ImagenetTransform
}


def _default_transforms(dataset, n, K, augment: Optional[Callable[[typing.Any, ...], TaskTransform]],
                        classes=None) -> List:
    """
    Helper function to get FSL transformation for FC100 dataset.
    Args:
        dataset:
        n:
        K:
        classes: Currenlty not supported, but could allow for creating a Filtered dataset
    Returns:

    """
    default_noisy_fsl = [
        FusedNWaysKShots(dataset, n=n, k=K),
        LoadData(dataset),
        RemapNoisyLabels(dataset),  # TODO: Test if needed (don't think so)
        ConsecutiveLabels(dataset)
    ]
    if augment:
        default_noisy_fsl.append(augment(dataset))
    return default_noisy_fsl


_TASKSETS_LOAD: Dict[str, Tuple[Callable, ...], torchvision.transforms.Compose] = {
    'fc100': (wrap_fc100, _default_transforms, default_cifar_transform),
    'cifarfs': (wrap_cifarfs, _default_transforms, default_cifar_transform),
    'omniglot': (wrap_omniglot, omniglot_transforms, omniglot_default_transform),
    'miniimagenet': (wrap_miniimagenet, _default_transforms, miniimagenet_default_transform)

}


def _get_default_dataset_load_helpers(config: Config, dataset=None):
    """
    Helper function to retreive default wrap, transform, and (load) augmentation helper functions needed for loading
    benchmark datasets.
    Args:
        config: Config
        dataset (str, *, None): Optional datset name in case cross dataset loading is required.

    Returns:
        _wrap_dataset dataset function, to instantiate a MetaDatset instance with correct path, etc.
        dataset_default_transforms, to correctly map the dataset to a FSL instance.
        dataset_default_transforms, to correctly set the loading behavior of a dataset, i.e. resizing, and moving to Tensor.

    """
    dataset = dataset or config.training_config.experiment_config.dataset
    return _TASKSETS_LOAD[dataset]


__BASE_TRANSFORMS: Dict[str,]


def dataset_from_config(
        config: Config,
        root: str,
        dataset_wrapper: Callable,
        task_transform_wrapper: Callable,
        bookkeeping_train,
        bookkeeping_validation,
        bookkeeping_test,
        test_noise_transform: Optional[LabelNoiseTransform] = None,
        contrastive: bool = False,
        resize: Optional[int] = None,
        load_transform: torchvision.transforms.Compose = None
) -> Tuple[Tuple[NoisyMetaDataset, ...], Tuple]:
    """
    Helper function to create re-instantiate a noisy dataset from a pre-defined set of configuration files. Currently,
    only supports the learn2learn datasets with noise.
    Args:
        bookkeeping_train (Dict): Bookkeeping dictionary from a noisy FC100 NoisyMetaDataset.
        bookkeeping_test (Dict): Bookkeeping dictionary from a noisy FC100 NoisyMetaDataset.
        bookkeeping_validation (Dict): Bookkeeping dictionary from a noisy FC100 NoisyMetaDataset.
        test_noise_transform (LabelNoiseTransform, *, None): Optional label noise transform in case a loaded dataset
        wants to do testing with a different label noise than is provided. E.g. useful when testing the performance of
        a meta-learner on its resilience against meta-test time noise after training (i.e. evaluation).
        load_transform: Function to
    Returns:
        Noisy MetaDatasets of FC100 with bookkeeping applied from setting.

    """
    augment_train, augment_test, augment_val = None, None, None
    exp_config = config.training_config.experiment_config
    train_samples, test_samples = exp_config.shots, exp_config.test_samples

    n = exp_config.ways
    K = train_samples + test_samples

    # TODO: Maybe make this kwargs instead
    if contrastive:
        augment_train = augment_test = augment_val = lambda dataset: ContrastiveTaskTransform(dataset, CifarTranform(
                resize=resize))
    # Optionally add resize

    base_transform = load_transform(resize) if load_transform else None

    # Create Datasets
    classes = bookkeeping_train['labels'] + bookkeeping_validation['labels'] + bookkeeping_test['labels']
    train_dataset = dataset_wrapper(root, base_transform, 'train', classes=classes)
    valid_dataset = dataset_wrapper(root, base_transform, 'validation', classes=classes)
    test_dataset = dataset_wrapper(root, base_transform, 'test', classes=classes)

    def _wrap(dataset, bookkeeping, noise_transform: Optional[LabelNoiseTransform] = None):
        return NoisyMetaDataset(
                dataset=dataset,
                noise_transform=noise_transform,
                bookkeeping=bookkeeping if noise_transform is None else None)

    train_dataset = _wrap(train_dataset, bookkeeping_train)
    valid_dataset = _wrap(valid_dataset, bookkeeping_validation)
    test_dataset = _wrap(test_dataset, bookkeeping_test, noise_transform=test_noise_transform)

    train_transforms = task_transform_wrapper(train_dataset, n=n, K=K, augment=augment_train)
    valid_transforms = task_transform_wrapper(valid_dataset, n=n, K=K, augment=augment_val)
    test_transforms = task_transform_wrapper(test_dataset, n=n, K=K, augment=augment_test)

    _datasets = (train_dataset, valid_dataset, test_dataset)
    _transforms = (train_transforms, valid_transforms, test_transforms)
    return _datasets, _transforms


def get_as_benchmark(datasets, transforms, train_tasks, val_tasks, test_tasks):
    train_dataset, validation_dataset, test_dataset = datasets
    train_transforms, validation_transforms, test_transforms = transforms

    # Instantiate the tasksets
    train_tasks = l2l.data.TaskDataset(
            dataset=train_dataset,
            task_transforms=train_transforms,
            num_tasks=train_tasks,
    )
    validation_tasks = l2l.data.TaskDataset(
            dataset=validation_dataset,
            task_transforms=validation_transforms,
            num_tasks=val_tasks,
    )
    test_tasks = l2l.data.TaskDataset(
            dataset=test_dataset,
            task_transforms=test_transforms,
            num_tasks=test_tasks,
    )
    return BenchmarkTasksets(train_tasks, validation_tasks, test_tasks)


def get_noisy_taskset(
        name: str,
        train_ways: int,
        train_support_samples: int,
        train_query_samples: int,
        num_tasks: int,
        train_noise: LabelNoiseTransform,
        validation_noise: Optional[LabelNoiseTransform] = None,
        root='./data',
        validation_samples: int = 100,
        contrastive_views=0,
        resize: int = 28,
        unsupervised=False,
        test_support_samples: Optional[int] = None
) -> BenchmarkTasksets:
    """
    Returns the noisy tasksets for a particular benchmark, using literature standard data and task transformations.
    The returned object is a namedtuple with attributes train, validation, test which correspond to their respective
    TaskDatasets.

    Notes:
        If a clean dataset is required, provide a train transform with zero noise. A future version will remove this
            constraint.

    Args:
        name (str): The name of the benchmark. Full list in list_tasksets().
        train_ways (int, optional, default=5): The number of classes per train tasks.
        train_support_samples (int, optional, default=10): The number of support samples per train tasks.
        train_query_samples (int, optional, default=10): The number of query samples per train tasks.
        num_tasks (int, optional, default=-1): The number of tasks in each TaskDataset.
        train_noise (LabelNoiseTransform): A LabelNoiseTransform object which determines the amount of label noise to
            be added during training.
        validation_noise (LabelNoiseTransform, optional, default=None): A LabelNoiseTransform object which determines
            the amount of label noise to be added during validation.
        root (str, optional, default='./data'): Where the data is stored.
        validation_samples (int, optional, default=100): The number of samples per validation and test tasks.
        contrastive_views (int, optional, default=0): Whether or not a Contrastive Augmentation must be used.
            Will default to 2.
        resize (int, optional, default=28): The size of the images. Allows for creating scaled versions of meta-dataset.
        unsupervised (bool, optional, default=False): Whether to return unsupervised tasksets or not.
        test_support_samples (Optional[int], optional, default=None): The number of support samples per test tasks.
            If None, defaults to train_support_samples.
    Returns:
        BenchmarkTasksets: A namedtuple with attributes train, validation, test which correspond to their respective
            TaskDatasets.
    """
    # Load task-specific data and transforms
    if test_support_samples is None:
        test_support_samples = train_support_samples
    datasets, transforms = _TASKSETS[name](
            train_ways=train_ways,
            train_samples=train_support_samples,
            test_samples=train_query_samples,
            root=root,
            train_noise=train_noise,
            validation_noise=validation_noise,
            contrastive_views=contrastive_views,
            resize=resize,
            unsupervised=unsupervised,
            test_support_samples=test_support_samples
   )
    return get_as_benchmark(
            datasets,
            transforms,
            train_tasks=num_tasks,
            val_tasks=validation_samples,
            test_tasks=num_tasks
    )


def get_config_splits(
        config: Config,
        alt_path: Optional[Path] = None,
) -> Dict[str, Union[Dict[int, int], Dict[int, List[int]]]]:
    """
    Helper function to load pickled dataset splits from disk to dictionary.
    Args:
        config (Config): Experiment configuration object to extract checkpointing directory from.
        alt_path (Path, *, default=None): Alternative path to load pickled checkpoints from.

    Returns:
        Dictionary containing loaded pre-generated dataset splits with noise included (if configured during generation).
    """
    path = alt_path
    if not alt_path:
        # Retrieve logging path for some arbitrary epoch, and get the parent directory
        # Which stores the
        path = Path(config.checkpoint_path(-1)).parent

    return {
        split: pkl.load(open(path.joinpath(f'{split}.pkl'), 'rb'))
        for split in ['train', 'test', 'validation']
    }


def get_config_noisy_taskset(
        config: Config,
        alt_path: Optional[Path] = None,
        test_samples: int = 1000,
        test_noise_transform: Optional[LabelNoiseTransform] = None,
        contrastive=False,
        resize: Optional[int] = None,
        evaluation_mode=False,
        load_transform=None
) -> BenchmarkTasksets:
    """
    Helper function to get TEST and VALIDATION set of a previously generated dataset.

    Alternatively, (manually) setting the seed using pytorch lightning, you can create a consistent dataset to be loaded.
    Examples:

        import pytorch_lightning as pl

        pl.seed_everything(42)

        ....
    Args:
        config (Config): Configuration object of experiment.
        alt_path (Path, *, None):
        test_samples (int): Number of testing samples in a pre-generated dataset.
        resize (int, *, None): Optional indicator whether to resize input for specific model.
        evaluation_mode: Evaluation mode (currently) makes that noise added to a dataset is generated s.t. no class will
            have a majority of other classes (in the expectation). This will be changed in a future implementation.

    Returns:
        BenchmarkTasksets wrapping pre-configured/generated noisy datasets.

    """
    name = str.lower(config.training_config.experiment_config.dataset)
    root = config.runtime_config.data
    experiment_config = config.training_config.experiment_config

    train_h_config = config.training_config.hyper_param_config

    splits = get_config_splits(config, alt_path)
    if load_transform is None:
        data_wrap, transform_wrap, load_transform = _get_default_dataset_load_helpers(config)
    else:
        data_wrap, transform_wrap, _ = _get_default_dataset_load_helpers(config)

    datasets, transforms = dataset_from_config(
            config=config,
            root=root,
            dataset_wrapper=data_wrap,
            task_transform_wrapper=transform_wrap,
            bookkeeping_train=splits['train'],
            bookkeeping_validation=splits['validation'],
            bookkeeping_test=splits['test'],
            test_noise_transform=test_noise_transform,
            contrastive=contrastive,
            resize=resize,
            load_transform=load_transform
    )

    logging.warning(f"Currently does not provide a dataloader with samples for train time.")
    return get_as_benchmark(
            datasets,
            transforms,
            train_tasks=experiment_config.meta_batches * train_h_config.meta_bs,
            val_tasks=test_samples,
            test_tasks=test_samples
    )


def get_config_noisy_taskset_with_evaluation_noise(
        config: Config,
        alt_path: Optional[Path] = None,
        test_samples: int = 1000,
        support_transform: SamplerTransform = None,
        noise_level: float = 0.0,
        resize: Optional[int] = None,
        load_transform=None,
        alt_root=None
) -> BenchmarkTasksets:
    """
    Helper function to get TEST and VALIDATION set of a previous experiment, with additional testing noise.

    Args:
        config (Config): Configuration object of experiment.
        alt_path (Path, *, None):
        test_samples (int): Number of testing samples in a pre-generated dataset.
        resize (int, *, None): Optional indicator whether to resize input for specific model.
        evaluation_mode: Evaluation mode (currently) makes that noise added to a dataset is generated s.t. no class will
            have a majority of other classes (in the expectation). This will be changed in a future implementation.

    Returns:
        BenchmarkTasksets wrapping pre-configured/generated noisy datasets.

    """
    root = alt_root or config.runtime_config.data
    experiment_config = config.training_config.experiment_config
    train_h_config = config.training_config.hyper_param_config
    # Omniglot mostly
    splits = get_config_splits(config, alt_path)

    if load_transform is None:
        data_wrap, _, load_transform = _get_default_dataset_load_helpers(config)
    else:
        data_wrap, _, _ = _get_default_dataset_load_helpers(config)

    def __transform_wrap(
            dataset: NoisyMetaDataset,
            n: int,
            K: int,
            augment=None,
            replacement=False):
        noisy_fls_task_composition = [
            NoisyFusedNWayKShotTransform(
                    dataset,
                    n=experiment_config.ways,
                    k_support=experiment_config.test_shots,
                    noise=noise_level,
                    k_query=experiment_config.test_samples,
                    transform=support_transform
            ),
            LoadData(dataset),
            RemapNoisyLabelsGT(dataset)
        ]
        return noisy_fls_task_composition

    datasets, transforms = dataset_from_config(
            config=config,
            root=root,
            dataset_wrapper=data_wrap,
            task_transform_wrapper=__transform_wrap,
            bookkeeping_train=splits['train'],
            bookkeeping_validation=splits['validation'],
            bookkeeping_test=splits['test'],
            test_noise_transform=SymmetricNoiseTransform(0.0),
            contrastive=False,
            resize=resize,
            load_transform=load_transform
    )

    logging.warning(f"Currently does not provide a dataloader with samples for train time.")
    return get_as_benchmark(
            datasets,
            transforms,
            train_tasks=experiment_config.meta_batches * train_h_config.meta_bs,
            val_tasks=test_samples,
            test_tasks=test_samples
    )


def get_dataset_size(config: Optional[Config] = None, dataset: Optional[str] = None):
    """
    Helper function to retrieve dataset size (utilizing original dataset). For different learners, this default value
    should be overwritten (using kwargs) to match input.
    Args:
        config (Config): Configuration object to retrieve size for corresponding dataset.

    Returns:

    """
    if not dataset:
        return _TASKSET_NOMINAL_SIZE[config.training_config.experiment_config.dataset]
    return _TASKSET_NOMINAL_SIZE[dataset]
