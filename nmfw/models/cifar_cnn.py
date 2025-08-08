import torch

import learn2learn as l2l


class CifarCNN(torch.nn.Module):

    def __init__(self, output_size=5, hidden_size=32, layers=4):
        super(CifarCNN, self).__init__()
        self.hidden_size = hidden_size
        features = l2l.vision.models.ConvBase(
            hidden=hidden_size,
            channels=3,
            max_pool=False,
            layers=layers,
            max_pool_factor=0.5,
        )
        self.features = torch.nn.Sequential(
            features,
            l2l.nn.Lambda(lambda x: x.mean(dim=[2, 3])),
            l2l.nn.Flatten(),
        )
        self.linear = torch.nn.Sequential(torch.nn.Linear(self.hidden_size, output_size, bias=True))
        # l2l.vision.models.maml_init_()

    def forward(self, x):
        x = self.features(x)
        x = self.linear(x)
        return x