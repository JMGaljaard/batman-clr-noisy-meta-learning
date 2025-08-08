import unittest

from parameterized import parameterized
import torch

from src.util.module.average_module import ewma_average
from src.util.module import EWMAModule


def initialize_constant(model, constant):
    for parameter in model.parameters():
        parameter.detach().copy_(torch.ones_like(parameter.data) * constant)

    return model


class AveragingFunctionEWMA(unittest.TestCase):

    @parameterized.expand(
            [(theta / 10, 1 - theta / 10) for theta in range(0, 10, 1)]
    )
    def test_simple_parameter_check(self, theta, exp):
        layer_1 = torch.zeros((5, 5))
        layer_2 = torch.ones_like(layer_1)
        expected = exp * torch.ones((5, 5))
        averag_fn = ewma_average(theta)

        result = averag_fn(layer_1, layer_2)
        self.assertTrue(torch.allclose(expected, result))


class EWMAModuleTest(unittest.TestCase):

    @parameterized.expand(
            [(theta / 10, 1 - theta / 10) for theta in range(0, 10, 1)]
    )
    def test_det_linear_model(self, theta, exp):
        init = initialize_constant(torch.nn.Linear(5, 5), 0)
        update = initialize_constant(torch.nn.Linear(5, 5), 1.0)

        module_average = EWMAModule(init, theta)
        module_average.update_module(update)

        expected = initialize_constant(torch.nn.Linear(5, 5), exp)
        for calc, expect in zip(module_average.module.parameters(), expected.parameters()):
            self.assertTrue(torch.allclose(calc, expect))

def suite():
    suite = unittest.TestSuite()
    suite.addTest(AveragingFunctionEWMA('test_ewma_function'))
    suite.addTest(EWMAModuleTest('test_ewma_module'))
    return suite


if __name__ == '__main__':
    runner = unittest.TextTestRunner()
    runner.run(suite())
