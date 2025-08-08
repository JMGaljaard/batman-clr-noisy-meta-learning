from random import shuffle
from typing import Optional, List, Callable, Any

from frozenlist import FrozenList
import learn2learn as l2l
from learn2learn.vision.transforms import RandomClassRotation
from learn2learn.data.meta_dataset import FilteredMetaDataset, MetaDataset
import torchvision as tv
from PIL.Image import LANCZOS

from learn2learn.data import transforms
from learn2learn.data.transforms import FusedNWaysKShots, LoadData

from nmfw.dataset.transform.random_fused_transform import RandomSamples
from nmfw.dataset.noisy.contrastive_transforms import ContrastiveTaskTransform, OmniglotTransform
from nmfw.dataset.transform.transforms import Invert
from nmfw.dataset.noisy.noisy_meta_dataset import NoisyMetaDataset, LabelNoiseTransform, SymmetricNoiseTransform
from nmfw.dataset.noisy.transformations import RemapNoisyLabels, RemapNoisyLabelsGT

ROTATIONS = FrozenList([0.0, 90.0, 180.0, 270.0])

def omniglot_default_transform(resize):
    """
    Helper function to retrieve default configuration and augmentations for Omniglot Dataset.
    Args:
        resize: Integer indicating how the inputs should be resized.

    Returns:
        Torch vision transform which applies the required transforms required for training on omniglot.

    """
    return tv.transforms.Compose([
        tv.transforms.Resize(resize, interpolation=LANCZOS),
        tv.transforms.ToTensor(),
        Invert(),
    ])

def _wrap_dataset(root, transform, mode: str, classes: List[int]):
    meta_dataset = MetaDataset(
            l2l.vision.datasets.FullOmniglot(
                    root=root,
                    transform=transform,
                    download=True,
            )
    )
    if mode == 'train':
        meta_dataset = FilteredMetaDataset(meta_dataset, labels=classes[:1100])
    elif mode == 'validation':
        meta_dataset = FilteredMetaDataset(meta_dataset, labels=classes[1100:1200])
    elif mode == 'test':
        meta_dataset = FilteredMetaDataset(meta_dataset, labels=classes[1200:])

    return meta_dataset


def _get_transforms(dataset: NoisyMetaDataset,
                    n: int,
                    K: int,
                    augment: Optional[Callable[[Any,...], transforms.TaskTransform]] = None,
                    replacement: bool = True,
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
        (RandomSamples(dataset, n=n, k=K) if unsupervised else FusedNWaysKShots(dataset,
                         n=n,
                         k=K,
                         replacement=replacement)),  # Needed for noise
        LoadData(dataset),
        (RemapNoisyLabelsGT(dataset) if unsupervised else RemapNoisyLabels(dataset)),
        RandomClassRotation(dataset, ROTATIONS)
    ]
    if augment:
        default_noisy_fsl.append(augment(dataset))
    return default_noisy_fsl


def noisy_omniglot_taskset(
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
        resize: int = 28,
        unsupervised: bool = False,
        **kwargs,
):
    """
    Benchmark definition for Omniglot with underlying dataset noise through bookkeeping. Allowing for reproducible,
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

    transform = omniglot_default_transform(resize)
    # Splits are randomly made with 1100 for training, 100 for validation, 423 for testing/
    classes = list(range(1623))
    shuffle(classes)

    if contrastive_views > 0:
        augment_train = augment_test = augment_val = lambda dataset: ContrastiveTaskTransform(dataset, OmniglotTransform(resize=resize, views=contrastive_views))
    # Create Datasets
    train_dataset = _wrap_dataset(root, transform, 'train', classes=classes)
    valid_dataset = _wrap_dataset(root, transform, 'validation', classes=classes)
    test_dataset = _wrap_dataset(root, transform, 'test', classes=classes)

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
