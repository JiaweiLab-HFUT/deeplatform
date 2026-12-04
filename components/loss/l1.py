from torch import nn

from core.register.registryhub import R


@R.loss.register("l1")
class L1(nn.L1Loss):
    def __init__(self):
        super().__init__(reduction="none")
