from core.hook.hook import Hook
from core.register.registryhub import R
import copy
from pathlib import Path
from safetensors.torch import load_file
import torch

@R.hook.register
class teacher_capture(Hook):
    """按 feature_layers 中的子字符串匹配层名，保存教师前向的中间特征。"""
    event = 'before_iter'
    def __init__(self, model, pretrain_path, priority = 1, event = 'before_iter',
                 feature_layers=None):
        super().__init__(priority)
        self.event = event
        self.model = model
        self.teacher = copy.deepcopy(model)
        weights_path = Path(pretrain_path) / "model.safetensors"
        self.teacher.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
        self.teacher.requires_grad_(False)
        self.teacher.eval()

        if isinstance(feature_layers, str):
            feature_layers = [feature_layers]
        if (not isinstance(feature_layers, (list, tuple)) or not feature_layers
                or any(not isinstance(pattern, str) or not pattern for pattern in feature_layers)):
            raise ValueError('feature_layers 必须提供非空的层名字符串或字符串列表')
        self.feature_patterns = list(dict.fromkeys(feature_layers))
        # 跳过 ModuleList 等没有实现 forward 的容器。
        layers = [
            (name, layer) for name, layer in self.teacher.named_modules()
            if name and type(layer).forward is not torch.nn.Module.forward
            and any(pattern in name for pattern in self.feature_patterns)
        ]
        missing = [pattern for pattern in self.feature_patterns
                   if not any(pattern in name for name, _ in layers)]
        if missing:
            raise ValueError(f'feature_layers 中这些字符串没有匹配到可执行的层：{missing}')
        self.feature_layers = [name for name, _ in layers]
        self.teacher_features = {}
        self.teacher_outputs = None
        self._feature_handles = [
            layer.register_forward_hook(self._capture_feature(self.teacher_features, name))
            for name, layer in layers
        ]

    @staticmethod
    def _capture_feature(features, name, detach=True):
        def capture(module, inputs, output):
            # Transformer 块可能返回 (features, attention)，取其中的特征张量。
            if isinstance(output, (tuple, list)) and output:
                output = output[0]
            if not isinstance(output, torch.Tensor):
                raise TypeError(f'教师层 {name!r} 的输出不是特征张量')
            features[name] = (output.detach() if detach else output).clone()
        return capture

    def run(self, context, i, inputs):
        cycle_curve_data, curve_attn_mask, labels, life_class, scaled_life_class, weights, seen_unseen_ids, file_names = inputs
        # 保持字典对象不变，供外部持有引用；每批只保留当前特征。
        self.teacher_features.clear()
        self.teacher_outputs = None
        context.teacher_features = self.teacher_features
        context.teacher_outputs = None
        device = next(self.model.parameters()).device
        self.teacher.to(device)
        self.teacher.eval()
        cycle_curve_data = cycle_curve_data.float().to(device)
        curve_attn_mask = curve_attn_mask.float().to(device)
        with torch.no_grad():
            self.teacher_outputs = self.teacher(cycle_curve_data, curve_attn_mask)
        # 部分父模块或条件分支可能未被调用，每个关键词至少应捕获一层。
        missing = [pattern for pattern in self.feature_patterns
                   if not any(pattern in name for name in self.teacher_features)]
        if missing:
            raise RuntimeError(f'教师前向没有捕获到匹配这些字符串的特征：{missing}')
        context.teacher_outputs = self.teacher_outputs

    def close(self):
        """不再使用教师时，移除层级 hook 并清理缓存。"""
        for handle in self._feature_handles:
            handle.remove()
        self._feature_handles.clear()
        self.teacher_features.clear()
        self.teacher_outputs = None
