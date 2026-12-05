import torch
from torch import nn
from core.register.registryhub import R
from pathlib import Path
import copy
from safetensors.torch import load_file

@R.loss.register('L2SP')
class L2SP:
    def __init__(self, pretrain_path, model, lambda_sp):
        self.lambda_sp = lambda_sp
        self.new_model = model
        self.old_model = copy.deepcopy(model)
        weights_path = Path(pretrain_path) / "model.safetensors"
        self.old_model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
        self.old_model.requires_grad_(False)
        self.criterion = nn.MSELoss(reduction='none')

    def get_L2SP_loss(self, new_model, old_model):
        """计算可训练参数相对预训练参数的偏移：1/2 * sum((w - w0)^2)。"""
        parameters = dict(new_model.named_parameters())
        if not parameters:
            raise ValueError('new_model 没有可用于 L2-SP 的参数')
        first_parameter = next(iter(parameters.values()))
        old_model.to(device=first_parameter.device)
        reference_parameters = dict(old_model.named_parameters())
        loss = first_parameter.new_zeros(())
        for name, parameter in parameters.items():
            if not parameter.requires_grad:
                continue
            reference = reference_parameters[name].detach()
            if parameter.shape != reference.shape:
                raise ValueError(f'L2-SP 参数 {name!r} 与预训练参数的形状不一致')
            difference = parameter - reference
            if difference.dtype in (torch.float16, torch.bfloat16):
                difference = difference.float()
            loss = loss + difference.square().sum()
        return 0.5 * loss
    
    def __call__(self, y_pred, y_true):
        L2SP_loss = self.get_L2SP_loss(self.new_model, self.old_model)
        return  self.lambda_sp * L2SP_loss + self.criterion(y_pred, y_true)
