from core.register.registryhub import R
from torch import optim
from abc import ABC, abstractmethod

class OptimizerBuilder(ABC):
    def __init__(self, used_parameters: list[str] | str | None = None):
        self.used_parameters = used_parameters
        self.trained_parameters = []

    @abstractmethod
    def get_opt(self):
        ...

    def build(self):
        self.trained_parameters = []
        if  self.used_parameters is None:
            self.trained_parameters = filter(lambda p: p.requires_grad, self.model.parameters())
        elif isinstance(self.used_parameters, str) and self.used_parameters.upper() == 'ALL':
            for name, p in self.model.named_parameters():
                p.requires_grad = True
            self.trained_parameters = list(self.model.parameters()) 
        else:
            for name, p in self.model.named_parameters():
                p.requires_grad = any(used_name in name for used_name in self.used_parameters)
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    self.trained_parameters.append(p)
        return self.get_opt()

