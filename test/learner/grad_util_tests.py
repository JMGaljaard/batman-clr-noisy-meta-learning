import unittest
from typing import Iterable

import torch.nn

from src.util.module.grads import leap_grad
from src.util.reproducability.state import init_reproducibility


def hook_grads(module: torch.nn.Module, hook):
    hooks = []
    for name, layer in module.named_parameters():
        hooks.append(layer.register_hook(hook))

    return hooks


def garbage_forward(test_layer, param):
    inp = torch.rand(*param, requires_grad=True)
    return test_layer(inp)


def deep_clone(module, to_clone):
    for mod, clone_mod in zip(module.modules(), to_clone.modules()):
        mod.load_state_dict(clone_mod.state_dict())


def closeness(init: Iterable[torch.nn.Module], leaped: Iterable[torch.nn.Module]):
    results = [torch.allclose(init_mod, leaped_mod, atol=0.01) for init_mod, leaped_mod in zip(init, leaped)]
    return sum(results) == len(results)


class GradUtilTest(unittest.TestCase):

    def setUp(self):
        init_reproducibility(42, True)

    def test_leap_grad(self):
        """
        Test case to establish that the calculation of the 'leap gradient' is calculated correctly.
        Suppose a module theta and task-specific module phi. The gradient should be grad = theta - phi, as
        phi = theta - lr * grad, under the assumption that lr is 1.

        """
        # For registering the gradients
        grads = []

        def simple_hook(grad):
            print("getting grad")
            grads.append(torch.rand_like(grad))
            return grads[-1]

        test_layer = torch.nn.Linear(5, 1)
        test_opt = torch.optim.SGD(test_layer.parameters(), lr=1)
        test_opt.zero_grad()

        init_layer = torch.nn.Linear(5, 1)
        deep_clone(init_layer, test_layer)

        self.assertTrue(closeness(init_layer.parameters(), test_layer.parameters()))

        y = garbage_forward(test_layer, [1, 5])
        hook_grads(test_layer, simple_hook)
        y.backward()  # Get arbitrary gradients
        test_opt.step()
        grads.reverse()
        self.assertFalse(closeness(init_layer.parameters(), test_layer.parameters()))

        calc_grad = leap_grad(init_layer, test_layer)

        self.assertTrue(closeness(calc_grad, grads))
