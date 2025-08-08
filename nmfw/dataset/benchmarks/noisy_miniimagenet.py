import torch.nn
from typing import Optional, List, Callable, Any

import learn2learn as l2l
from learn2learn.data import transforms
from learn2learn.data.transforms import FusedNWaysKShots, LoadData

from nmfw.dataset.transform.random_fused_transform import RandomSamples
from nmfw.dataset.noisy.contrastive_transforms import ContrastiveTaskTransform, ImagenetTransform
from nmfw.dataset.noisy.noisy_meta_dataset import NoisyMetaDataset, LabelNoiseTransform, SymmetricNoiseTransform
from nmfw.dataset.noisy.transformations import RemapNoisyLabels, RemapNoisyLabelsGT
from torchvision.transforms import transforms as TF

def _get_transforms(dataset, n, K, augment: Optional[Callable[[Any, ...], transforms.TaskTransform]],
                    unsupervised = False) -> List:
    """
    Helper function to get FSL transformation for FC100 dataset.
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
            l2l.vision.datasets.MiniImagenet(
                    root=root,
                    transform=transform,
                    mode=mode,
                    download=True
            )
    )
    return meta_dataset


def noise_or_default(noise: Optional[torch.nn.Module]):
    if noise is None:
        noise = SymmetricNoiseTransform(epsilon=0.0)
    return noise


def get_default_miniimagenet_transform(resize):
    """
    Mini image net is loaded from Pickled file, so Resizing cannot be directly applied by learner.
    Args:
        resize: MiniImagenet

    Returns:

    """
    return TF.Compose([
        TF.Resize(resize),
        TF.Lambda(lambda X: X / 255.0)
    ])


def noisy_miniimagenet_taskset(
        train_ways: int,
        train_samples: int,
        test_samples: int,
        root: str,
        train_noise: LabelNoiseTransform,
        test_noise: Optional[LabelNoiseTransform] = None,
        validation_noise: Optional[LabelNoiseTransform] = None,
        augment_train: List = None,
        augment_val: List = None,
        augment_test: List = None,
        contrastive_views: int = 0,
        resize: int = 84,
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
        contrastive_views (int, *, 0): Optional argument to set the number of views to generate during training.

    Returns:
        Datasets and transformations for noisy few-shot learning with FC100.
    """
    test_noise = noise_or_default(test_noise)
    validation_noise = noise_or_default(validation_noise)
    # Support + Query set in one, for Reptile this differs.
    train_K = train_samples + test_samples
    # If test_support_samples is provided, overwrite
    test_K = (test_support if (test_support := kwargs.get('test_support_samples')) else train_samples) + test_samples
    transform = get_default_miniimagenet_transform(resize)

    if contrastive_views > 0:
        augment_train = augment_test = augment_val = lambda dataset: ContrastiveTaskTransform(
                dataset,
                ImagenetTransform(resize=resize, views=contrastive_views)
        )
    # Create Datasets
    train_dataset = _wrap_dataset(root, transform, 'train')
    valid_dataset = _wrap_dataset(root, transform, 'validation')
    test_dataset = _wrap_dataset(root, transform, 'test')

    train_dataset = NoisyMetaDataset(dataset=train_dataset,
                                     noise_transform=train_noise)

    valid_dataset = NoisyMetaDataset(dataset=valid_dataset,
                                     noise_transform=validation_noise)

    test_dataset = NoisyMetaDataset(dataset=test_dataset,
                                    noise_transform=test_noise)

    train_transforms = _get_transforms(train_dataset, n=train_ways, K=train_K, augment=augment_train, unsupervised=unsupervised)
    valid_transforms = _get_transforms(valid_dataset, n=train_ways, K=test_K, augment=augment_val, unsupervised=unsupervised)
    test_transforms = _get_transforms(test_dataset, n=train_ways, K=test_K, augment=augment_test, unsupervised=unsupervised)

    _datasets = (train_dataset, valid_dataset, test_dataset)
    _transforms = (train_transforms, valid_transforms, test_transforms)
    return _datasets, _transforms
