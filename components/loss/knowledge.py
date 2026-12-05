import math

import torch
from torch import nn

from core.register.registryhub import R

@R.loss.register
class KDRegularization:
    """回归 MSE + lambda_kd * 特征 MSE；保留 batch 维度供 task 加权。"""

    def __init__(self, teacher_capture, model=None, lambda_kd=1.0):
        self.teacher_capture = teacher_capture
        self.model = model
        self.lambda_kd = float(lambda_kd)

        self.student_layers = list(teacher_capture.feature_layers)
        layers = [(name, self.model.get_submodule(name)) for name in self.student_layers]
        self.student_features = {}
        student_features = self.student_features

        def clear_features(module, inputs):
            student_features.clear()

        # 在学生前向开始时清空，避免条件分支未执行时残留上一批特征。
        self._feature_handles = [self.model.register_forward_pre_hook(clear_features)]
        self._feature_handles.extend(
            layer.register_forward_hook(
                teacher_capture._capture_feature(student_features, name, detach=False)
            )
            for name, layer in layers
        )
        self.criterion = nn.MSELoss(reduction='none')

    def get_KD_loss(self, batch_size):
        """每层对非 batch 维度求均值，再对实际捕获的层求均值，返回 [B]。"""
        teacher_features = self.teacher_capture.teacher_features
        if teacher_features.keys() != self.student_features.keys():
            missing = sorted(teacher_features.keys() - self.student_features.keys())
            extra = sorted(self.student_features.keys() - teacher_features.keys())
            raise RuntimeError(f'教师和学生实际执行的特征层不一致：学生缺少 {missing}，多出 {extra}')

        losses = []
        for name, teacher_feature in teacher_features.items():
            student_feature = self.student_features[name]
            if student_feature.shape != teacher_feature.shape:
                raise ValueError(f'层 {name!r} 的教师和学生特征形状不一致')
            if student_feature.ndim == 0 or student_feature.shape[0] != batch_size:
                raise ValueError(f'层 {name!r} 的特征首维必须等于 batch_size={batch_size}')
            difference = student_feature - teacher_feature.detach()
            if difference.dtype in (torch.float16, torch.bfloat16):
                difference = difference.float()
            losses.append(difference.square().reshape(batch_size, -1).mean(dim=1))
        return torch.stack(losses).mean(dim=0)

    def __call__(self, y_pred, y_true):
        try:
            task_loss = self.criterion(y_pred, y_true)
            if self.lambda_kd == 0 or not self.model.training:
                return task_loss
            kd_loss = self.get_KD_loss(task_loss.shape[0])
            kd_loss = kd_loss.reshape((-1,) + (1,) * (task_loss.ndim - 1))
            return task_loss + self.lambda_kd * kd_loss
        finally:
            # loss 的计算图仍保留梯度所需的张量，不在缓存中持有旧计算图。
            self.student_features.clear()

    def close(self):
        """不再使用 loss 时，移除学生特征 hook。教师由 teacher_capture 管理。"""
        for handle in self._feature_handles:
            handle.remove()
        self._feature_handles.clear()
        self.student_features.clear()
