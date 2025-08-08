import torch
import torchvision.transforms.functional as F


class Invert(torch.nn.Module):
    """Convert a ``PIL Image`` or ``torch.Tensor`` to an inverted representation.

    .. note::
        Because the input image is scaled to [0.0, 1.0], this transformation should not be used when
        transforming target image masks. See the `references`_ for implementing the transforms for image masks.

    .. _references: https://github.com/pytorch/vision/tree/main/references/segmentation
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(img):
        """
        Args:
            img (PIL Image or torch.Tensor): Image to invert.

        Returns:
            PIL Image or Tensor: Inverted image.
        """
        return F.invert(img)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
