from core.register.registryhub import R
from torch import optim
from .baseOptimizerBuilder import OptimizerBuilder

@R.optimizers.register('adamBuilder')
class AdamBuilder(OptimizerBuilder):
    def __init__(self,model, lr, used_parameters: list[str] | str | None = None, weight_decay = 0):
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        super().__init__(used_parameters)

    def get_opt(self):
        return optim.Adam(self.trained_parameters, lr=self.lr, weight_decay=self.weight_decay)