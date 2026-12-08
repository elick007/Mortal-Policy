# coding=utf-8
import math
from torch.optim.lr_scheduler import LambdaLR


class LinearWarmUpCosineAnnealingLR(LambdaLR):
    def __init__(
        self,
        optimizer,
        *,
        peak: float,
        final: float,
        warm_up_steps: int,
        max_steps: int,
        init: float = 1e-8,
        offset: int = 0,
        epoch_size: int = 0,
        **kwargs,
    ):
        init = min(init, final, peak)
        assert peak >= final >= init >= 0
        assert max_steps >= warm_up_steps >= 0
        self.init = init
        self.peak = peak
        self.final = final
        self.warm_up_steps = warm_up_steps
        self.max_steps = max_steps
        self.offset = offset
        self.epoch_size = epoch_size
        kwargs["optimizer"] = optimizer
        kwargs["lr_lambda"] = self._step_inner
        super().__init__(**kwargs)

    def _step_inner(self, steps: int) -> float:
        steps += self.offset
        if self.epoch_size > 0:
            steps %= self.epoch_size
        if self.warm_up_steps > 0 and steps < self.warm_up_steps:
            return self.init + (self.peak - self.init) / self.warm_up_steps * steps
        if steps < self.max_steps and self.max_steps > self.warm_up_steps:
            cos_steps = steps - self.warm_up_steps
            cos_max_steps = self.max_steps - self.warm_up_steps
            return self.final + 0.5 * (self.peak - self.final) * (
                1.0 + math.cos(cos_steps / cos_max_steps * math.pi)
            )
        return self.final
