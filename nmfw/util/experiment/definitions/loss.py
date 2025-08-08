from enum import Enum

class Loss(Enum):
    CrossEntropy = 'CrossEntropy'
    Contrastive = 'Contrastive'
    SupervisedContrastive = 'SupervisedContrastive'
    SimCLR = 'SimCLR'
    WeightedSupervised = 'WeightedSupervised'