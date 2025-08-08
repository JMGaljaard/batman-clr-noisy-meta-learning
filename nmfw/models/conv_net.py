from collections import OrderedDict
from typing import Optional

import torch.nn
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Traditional Convolutional Block for ConvNets, consisting of Convolutional layer, batch norm, ReLU non-linearity
    and MaxPool.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=(3, 3), padding=1)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x, bn_weight: Optional[torch.Tensor] = None, bn_bias: Optional[torch.Tensor] = None):
        """
        Forward implementation of convoluational block.
        """
        x = self.conv(x)
        if bn_weight and bn_bias:
            raise NotImplementedError("Not yet implemented custom BN running")
        else:
            # TODO: Disable TBN
            x = self.bn(x)
        x = self.relu(x)
        x = self.max_pool(x)
        return x

    def functional_forward(self, x, weights):
        raise NotImplementedError("Not yet implemented functional forward of ConvBlock")


class ConvNet(nn.Module):
    """
    ConvNet implementation, following description of Finn, et al. Meant for repreduction purposes, i.e.
    checking the implementation of the different learner. For paper results, a larger network, i.e.
    ResNet-10 is used, more representative of the current SOTA.
    """

    def __init__(self, dim_in, dim_out, dim_hidden=64):
        super(ConvNet, self).__init__()
        self._in_channels = dim_in
        self._out_dimension = dim_out
        self._hidden_dimension = dim_hidden

        # Convolutional section, refered to as the 'feature extractor', maps the input to an abstract
        # learned space.
        self.conv = nn.Sequential(
            OrderedDict([
                ('conv_1', ConvBlock(in_dim=self._in_channels, out_dim=dim_hidden)),
                ('conv_2', ConvBlock(in_dim=self._hidden_dimension, out_dim=self._hidden_dimension)),
                ('conv_3', ConvBlock(in_dim=self._hidden_dimension, out_dim=self._hidden_dimension)),
                ('conv_4', ConvBlock(in_dim=self._hidden_dimension, out_dim=self._hidden_dimension))
             ])
        )
        # Flatten the [Batch size, channels, x, y] to [Batch size, channels * x * y]
        self.flatten = nn.Flatten()
        # Head of the network, maps the hidden features to a decision.
        self.fc = nn.Sequential(
                OrderedDict([
                    ('linear_1', nn.Linear(self._hidden_dimension, self._out_dimension)),
                ])
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

    def functional_forward(self, x, weights):
        raise NotImplementedError('Not yet implemented functional implementation of ConvNet.')
