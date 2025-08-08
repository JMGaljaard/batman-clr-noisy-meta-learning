from typing import Callable, Sequence, Union
import torchvision.transforms as TF

import torch
from frozendict import frozendict
from learn2learn.data.transforms import TaskTransform
from learn2learn.data.meta_dataset import MetaDataset
from learn2learn.data.task_dataset import DataDescription


class ContrastiveTransform(torch.nn.Module):
    """
    Generalized module implementing transform behavior for Contrastive Augmentation. Note that applying to a batch of
    images, is not equivalent to applying it per sample in the batch.

    Future releases of functorch's vmap with control flow support could make this unnecessary, but currently this
    is best applied through a TaskTransform. See the ContrastiveTaskTransform as an example.
    """

    def __init__(self, transforms: Callable[[torch.Tensor], torch.Tensor], views=2):
        """
        Generalized Tran
        Args:
            transforms:
            views:
        """
        super(ContrastiveTransform, self).__init__()
        self.transforms = transforms
        self.views = views

    def __call__(self, X, views=None):
        """
        Transform sample or batch to transformed views. N.B. that applying to a batch will make that all the views
        will share the same parameterization of randomized transforms that were provided. As a result make sure to
        check that you want the different views to share the transformations, or that you want them to be independently
        transformed.
        Args:
            X: Sample or batch to be transformed.
            views (int, *, None): Optionally, allow to overwrite the number of views that you want to generate for an
            instance, or task.

        Returns:

        """
        assert isinstance(X, torch.Tensor), "Input must be a tensor, if not this object was passed as a 'Task Transform'"
        if not views:
            views = self.views
        return torch.stack([self.transforms(X) for _ in range(views)])


imagenet_normalize = frozendict({
    'mean': [0.485, 0.456, 0.406],
    'std': [0.229, 0.224, 0.225]
})


class CifarTranform(ContrastiveTransform):
    """
    Contrastive implementation for Cifar based datasets (CIFARFS, FC100), following augmentations commonly found in
    reference implementations on GitHub.
    """
    def __init__(self, views: int = 2, resize: int = 32):
        """
        Args:
            views (int, 2): Numbers of views to generate for the image.
            resize (int, 32): Output size of the image ot generate
        """
        transforms = TF.Compose([
            TF.RandomResizedCrop(size=resize, scale=(0.2, 1.0)),
            TF.RandomHorizontalFlip(p=0.5),
            TF.RandomApply([TF.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.1)],
                    p=0.8),
            TF.RandomGrayscale(p=0.2),
            TF.RandomApply([TF.GaussianBlur(kernel_size=3)], p=0.5),
            TF.Normalize(mean=imagenet_normalize['mean'], std=imagenet_normalize['std'])]
        )
        super(CifarTranform, self).__init__(transforms, views)


class OmniglotTransform(ContrastiveTransform):
    """
    Special transform for Task learning with contrastive objective without having to specify each time how to apply.
    Adapted from Diversity vs. Recognizability: Human-like generalization in one-shot generative models.
    """
    def __init__(self, views=2, resize: int = 28):
        """
        Contrastive augmentation for Omniglot specific dataset. Will set a normal amount of augmentation with a
        a randomly sampled ResizedCrop, Affine transform or Perspective distortion.

        Args:
            views (int): Number of views to generate for each FSL instance.
            resize (Union[int, Sequence[int]): Output size (one dimension), or sequence describing the ouput dimension
            required.
        """
        transforms = TF.Compose([
                TF.RandomChoice([
                    TF.RandomResizedCrop(size=resize, scale=(0.75, 1.33), ratio=(0.8, 1.2)),
                    TF.RandomAffine((-15, 15), scale=(0.75, 1.33), translate=(0.1, 0.1), shear=(-10, 10),
                                            fillcolor=0.0),
                    TF.RandomPerspective(distortion_scale=0.5, p=0.5, fill=0.0)
            ]),
            TF.Lambda(torch.nan_to_num) # It seems AMD cpu's have some issues, for now set to zero
        ])
        super(OmniglotTransform, self).__init__(transforms, views)




class ImagenetTransform(ContrastiveTransform):
    """
    Contrastive implementation for Cifar based datasets (CIFARFS, FC100), following augmentations commonly found in
    reference implementations on GitHub.
    """
    def __init__(self, views: int = 2, resize: int = 84):
        """
        Args:
            views (int, 2): Numbers of views to generate for the image.
            resize (int, 32): Output size of the image ot generate
        """
        transforms = TF.Compose([
            TF.RandomResizedCrop(size=resize),
            TF.RandomHorizontalFlip(p=0.5),
            TF.RandomApply([TF.ColorJitter(
                    brightness=0.8,
                    contrast=0.8,
                    saturation=0.8,
                    hue=0.2)],
                    p=0.8),
            TF.RandomGrayscale(p=0.2),
            TF.RandomApply([TF.GaussianBlur(kernel_size=3)], p=0.5)
            ])
        super(ImagenetTransform, self).__init__(transforms, views)

class ContrastiveTaskTransform(TaskTransform):
    """
    Given samples from K classes, maps the samples within a Few-shot learning instance to a contrastive instance. This
    will introduce a new dimension to a collated tensor, corresponding to the number of views generated for the
    instance (2 by default).

    Examples:
        # To create an (ordered) view of a collated instance.
        support_X, support_Y, query_X, query_y = get_splits(dataloader.sample())
        # (ways*samples, n_views, channels, height, width)
        support_X.shape
        # This will create a tensor with the views 'stacked' ontop of eachother.
        support_X.view(-1, support_X.shape[-3:])
        # Equivalent to below
        torch.cat(list(sample for sample in support_X))
    """

    def __init__(self, dataset: MetaDataset, transforms: ContrastiveTransform):
        super(ContrastiveTaskTransform, self).__init__(dataset)
        self.dataset = dataset
        self.transforms = transforms

    def remap(self, data):
        """
        Helper function to apply mapping to data entries. This will introduce an additional dimension to a torch.Tensor
        after applying and collating. The original data will not be accessible after applying to a sample.
        Args:
            data: Data description, being either (X, Y) or a multi-label instance.

        Returns:
            Views of the original sample (X), determined by the transformation that was passed durign construction.
            Label(s) of the data. Note that these labels are not augmented, and are left to the callee to be handled
            accordingly.

        """
        data = [d for d in data]
        # Create views
        data[0] = self.transforms(data[0])

        return data

    def __call__(self, task_description: DataDescription):
        """
        Apply contrastive transform per-sample.

        Examples:
            Utiliz
        Args:
            task_description:

        Returns:

        """
        if task_description is None:
            task_description = self.new_task()

        for dd in task_description:
            dd.transforms.append(self.remap)
        return task_description
