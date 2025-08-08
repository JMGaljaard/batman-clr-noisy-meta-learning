from typing import Optional, List, Callable, Any

import learn2learn as l2l
import torchvision as tv
from learn2learn.data import transforms
from learn2learn.data.transforms import FusedNWaysKShots, LoadData, ConsecutiveLabels

from nmfw.dataset.noisy.contrastive_transforms import CifarTranform, ContrastiveTaskTransform
from nmfw.dataset.noisy.noisy_meta_dataset import NoisyMetaDataset, LabelNoiseTransform, SymmetricNoiseTransform
from nmfw.dataset.noisy.transformations import RemapNoisyLabels


def _get_transforms(dataset, n, K, augment: Optional[Callable[[Any, ...], transforms.TaskTransform]]) -> List:
    """
    Helper function to get FSL transformation for FC100 dataset.
    Args:
        dataset:
        n:
        K:

    Returns:

    """
    default_noisy_fsl = [
        FusedNWaysKShots(dataset, n=n, k=K),
        LoadData(dataset),
        RemapNoisyLabels(dataset)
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
            l2l.vision.datasets.FC100(
                    root=root,
                    transform=transform,
                    mode=mode,
                    download=True
            )
    )
    return meta_dataset


def noisy_fc100_taskset(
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
        contrastive_views (int, *, 0): Optional argument to set the number of views to generate during training.

    Returns:
        Datasets and transformations for noisy few-shot learning with FC100.
    """
    # Support + Query set in one.
    K = train_samples + test_samples
    # TODO: Make configurable for model.
    transform = tv.transforms.Compose([
        tv.transforms.Resize(resize),
        tv.transforms.ToTensor()
    ])

    if contrastive_views > 0:
        augment_train = augment_test = augment_val = lambda dataset: ContrastiveTaskTransform(dataset, CifarTranform(
                resize=resize, views=contrastive_views))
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

    train_transforms = _get_transforms(train_dataset, n=train_ways, K=K, augment=augment_train)
    valid_transforms = _get_transforms(valid_dataset, n=train_ways, K=K, augment=augment_val)
    test_transforms = _get_transforms(test_dataset, n=train_ways, K=K, augment=augment_test)

    _datasets = (train_dataset, valid_dataset, test_dataset)
    _transforms = (train_transforms, valid_transforms, test_transforms)
    return _datasets, _transforms
