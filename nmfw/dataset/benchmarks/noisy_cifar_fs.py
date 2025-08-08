from typing import Optional, Tuple, List, Callable, Any

import learn2learn as l2l
import torchvision as tv
from learn2learn.data.transforms import TaskTransform
from learn2learn.data.transforms import FusedNWaysKShots, LoadData, ConsecutiveLabels

from nmfw.dataset.transform.random_fused_transform import RandomSamples
from nmfw.dataset.noisy.contrastive_transforms import CifarTranform, ContrastiveTaskTransform
from nmfw.dataset.noisy.noisy_meta_dataset import NoisyMetaDataset, LabelNoiseTransform, SymmetricNoiseTransform
from nmfw.dataset.noisy.transformations import RemapNoisyLabels, RemapNoisyLabelsGT


def _get_transforms(dataset, n, K, augment: Optional[Callable[[Any,...], TaskTransform]],
                    unsupervised = False) -> List:
    """
    Helper private function that provides functionality to create TaskTransofrms that are compatible with learn2learn
    MetaDatasets.

    Note that in case of label noise, replacement is by defautl set to True, as the label noise may result in some classes
    having less than 20 samples in total. This would result in Errors being raised during training in
    (5, 5)-FSL learning with 15 samples.
    Args:
        dataset (NoisyMetaDataset): NoisyMetaDataset containing a split of the Omniglot Dataset.
        n (int): Number of ways to do FSL in.
        K (int): Total number of samples (ways_sup + ways_query) to create for each FSL sample (needs to be split into
        support and query by the dataloader).
        augment (object): Augmentation TaskTransform applier, to allow for creating a FSL  contstarive learning dataset.
        replacement (bool): Whether or not the replacement in case of label noise must be overridden.

    Returns:

    """
    default_noisy_fsl = [
        (RandomSamples(dataset, n=n, k=K) if unsupervised else FusedNWaysKShots(dataset, n=n, k=K)),
        LoadData(dataset),
        (RemapNoisyLabelsGT(dataset) if unsupervised else RemapNoisyLabels(dataset))
    ]
    if augment:
        default_noisy_fsl.append(augment(dataset))
    return default_noisy_fsl


def _wrap_dataset(root, transform, mode, classes: List[int] = None):
    """
    Helper function to wrap FC100 dataset (vision) to a MetaDataset.
    Args:
        root:
        transform:
        mode:
        classes: Not supported, but could allow for creating a filtered datset.

    Returns:

    """
    meta_dataset = l2l.data.MetaDataset(
            l2l.vision.datasets.CIFARFS(
                    root=root,
                    transform=transform,
                    mode=mode,
                    download=True
            )
    )
    return meta_dataset


def default_cifar_transform(resize):
    """
    Default transform for CifarDataset, note that no normalization is done.
    Args:
        resize: To which dimension to reduce the dataset.

    Returns:

    """
    return tv.transforms.Compose([
        tv.transforms.Resize(resize),
        tv.transforms.ToTensor()
    ])



def noisy_cifar_fs_taskset(
        train_ways: int,
        train_samples: int,
        test_samples: int,
        root: str,
        train_noise: LabelNoiseTransform,
        test_noise: Optional[LabelNoiseTransform] = SymmetricNoiseTransform(epsilon=0.0),
        validation_noise: Optional[LabelNoiseTransform] = SymmetricNoiseTransform(epsilon=0.0),
        augment_train: List = None,
        augment_val: List = None,
        augment_test: List = None,
        contrastive_views: int = 0,
        resize: int = 32,
        unsupervised: bool = False,
        **kwargs,
):
    """
    Benchmark definition for FC100 with underlying dataset noise through bookkeeping. Allowing for reproducible,
    and scalable noisy few-shot learning experiments.

    Args:
        train_samples:
        train_ways:
        test_samples:
        root:
        train_noise:
        test_noise:
        validation_noise:

    Returns:
        Datasets and transformations for noisy few-shot learning with FC100.
    """
    # Support + Query set in one.
    K = train_samples + test_samples
    # TODO: Make configurable for model.
    transform = default_cifar_transform(resize)

    if contrastive_views > 0:
        augment_train = augment_test = augment_val = lambda dataset: ContrastiveTaskTransform(dataset, CifarTranform(resize=resize, views=contrastive_views))
    # Create Datasets
    train_dataset = _wrap_dataset(root, transform, 'train')
    valid_dataset = _wrap_dataset(root, transform, 'validation')
    test_dataset = _wrap_dataset(root, transform, 'test')

    train_dataset = NoisyMetaDataset(dataset=train_dataset,
                                     noise_transform=train_noise)
    if validation_noise:
        valid_dataset = NoisyMetaDataset(dataset=valid_dataset,
                                         noise_transform=validation_noise)
    if test_noise:
        test_dataset = NoisyMetaDataset(dataset=test_dataset,
                                        noise_transform=test_noise)

    train_transforms = _get_transforms(train_dataset, n=train_ways, K=K, augment=augment_train, unsupervised=unsupervised)
    valid_transforms = _get_transforms(valid_dataset, n=train_ways, K=K, augment=augment_val, unsupervised=unsupervised)
    test_transforms = _get_transforms(test_dataset, n=train_ways, K=K, augment=augment_test, unsupervised=unsupervised)

    _datasets = (train_dataset, valid_dataset, test_dataset)
    _transforms = (train_transforms, valid_transforms, test_transforms)
    return _datasets, _transforms
