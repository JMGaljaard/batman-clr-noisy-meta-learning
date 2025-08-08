"""
Provides helper functions and Modules for specific experiments and calculations.
"""

from .mappings import flatten_data, flatten_grad, unflatten_tensor
from .average_module import AverageModule, EWMAModule
from .grads import scale_gradient
from .training_util import accuracy, contrastive_accuracy
