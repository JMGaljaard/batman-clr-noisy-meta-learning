import warnings

from torch.optim.lr_scheduler import LambdaLR



class LinearDecreaseLR(LambdaLR):
    """
    Linear decreasing learning rate, as implemented in REPTILE.
    """

    def __init__(self, optimizer, last_epoch=-1, verbose=False, minimum = 0.0, max_epoch = None,
                 init_lr: float = 1.0):
        l_e = max_epoch
        m_v = minimum
        def linear_decrease(epoch, base_lr):
            frac = epoch / l_e
            return ((1.0 - frac) * init_lr + frac * m_v)
        super(LinearDecreaseLR, self).__init__(optimizer, [linear_decrease], last_epoch=last_epoch, verbose=verbose)

    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn("To get the last learning rate computed by the scheduler, "
                          "please use `get_last_lr()`.")
        return [lmbda(self.last_epoch, base_lr) for lmbda, base_lr in zip(self.lr_lambdas, self.base_lrs)]