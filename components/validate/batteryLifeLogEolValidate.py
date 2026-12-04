import numpy as np
import torch

from core.register.registryhub import R


@R.validate.register("batteryLifeLogEolValidate")
class BatteryLifeLogEolValidate:
    """将标准化的 log(EOL) 还原为圈数，再统计电池寿命指标。"""

    def __init__(self, used_metric):
        self.metrics = used_metric

    @torch.no_grad()
    def validate(self, accelerator, model, vali_data, vali_loader, compute_seen_unseen=False,
                 return_predictions=False):
        scaler = vali_data.label_scaler
        if not getattr(scaler, "xq_log_eol_", False):
            raise ValueError("batteryLifeLogEolValidate requires a scaler fitted on log(EOL)")
        mean, scale = float(scaler.mean_[0]), float(scaler.scale_[0])
        targets, predictions, seen_flags, records = [], [], [], []
        was_training = model.training
        model.eval()
        for curves, mask, labels, _, _, _, seen, names in vali_loader:
            mask = mask.to(accelerator.device)
            outputs = model(curves.to(accelerator.device, dtype=torch.float32), mask)
            predicted_cycles = (outputs.reshape(-1).float() * scale + mean).exp()
            true_cycles = (labels.to(accelerator.device).reshape(-1).float() * scale + mean).exp()
            values = (predicted_cycles, true_cycles, seen.to(accelerator.device))
            if return_predictions:
                values += (mask.ne(0).sum(dim=1),)
            gathered = accelerator.gather_for_metrics(values)
            batch_preds, batch_targets, batch_seen = [v.cpu().tolist() for v in gathered[:3]]
            predictions.extend(batch_preds)
            targets.extend(batch_targets)
            if compute_seen_unseen:
                seen_flags.extend(batch_seen)
            if return_predictions:
                names = accelerator.gather_for_metrics(list(names), use_gather_object=True)
                records.extend(
                    dict(file_name=name, observed_cycles=n, prediction=pred, target=target)
                    for name, n, pred, target in zip(names, gathered[3].cpu().tolist(),
                                                     batch_preds, batch_targets, strict=True)
                )
        model.train(was_training)

        targets, predictions = np.asarray(targets), np.asarray(predictions)
        result = {name: float(metric(targets, predictions)) for name, metric in self.metrics.items()}
        if compute_seen_unseen:
            for prefix, flag in (("seen", 1), ("unseen", 0)):
                group = np.asarray(seen_flags) == flag
                for name, metric in self.metrics.items():
                    result[f"{prefix}_{name}"] = float(metric(targets[group], predictions[group])) if group.any() else None
        return (result, records) if return_predictions else result
