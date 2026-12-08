import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from utils.layers.SelfAttention_Family import FullAttention, AttentionLayer
from utils.layers.Embed import DataEmbedding, PositionalEmbedding
from core.register.registryhub import R



class DoRALayer(nn.Module):





    def __init__(self, original_linear, rank=4, lora_alpha=1):
        super().__init__()
        self.original = original_linear
        self.rank = rank
        self.scaling = lora_alpha / rank

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        
        for param in self.original.parameters():
            param.requires_grad = False

        
        
        with torch.no_grad():
            W = original_linear.weight.data
            
            
            
            init_m = torch.norm(W, dim=1, p=2)

        self.m = nn.Parameter(init_m)

        
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x):
        
        delta_w = self.lora_B @ self.lora_A.t()

        
        W_combined = self.original.weight + delta_w * self.scaling

        
        norm = torch.norm(W_combined, dim=1, keepdim=True) + 1e-8
        W_dir = W_combined / norm

        
        W_scaled = self.m.unsqueeze(1) * W_dir

        
        return F.linear(x, W_scaled, self.original.bias)


class LinearWithDoRA(nn.Module):


    def __init__(self, original_linear, rank=4, lora_alpha=1):
        super().__init__()
        self.original = original_linear
        self.dora = DoRALayer(original_linear, rank, lora_alpha)

        
        for param in self.original.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.dora(x)



class MLPBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, drop_rate):
        super(MLPBlock, self).__init__()
        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)
        self.out_linear = nn.Linear(hidden_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x):
        out = self.in_linear(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.out_linear(out)
        out = self.ln(self.dropout(out) + x)
        return out


@R.model.register('CPTransformer_DoRA')
class Model(nn.Module):
    def __init__(self, d_ff, d_model, charge_discharge_length, early_cycle_threshold,
                 dropout, e_layers, d_layers, factor, n_heads, activation, output_num,
                 enable_lora=False,
                 lora_rank=4,
                 lora_alpha=1,
                 lora_target_modules=None,
                 freeze_base_model=True):
        super(Model, self).__init__()

        self.d_ff = d_ff
        self.d_model = d_model
        self.charge_discharge_length = charge_discharge_length
        self.early_cycle_threshold = early_cycle_threshold
        self.drop_rate = dropout
        self.e_layers = e_layers
        self.enable_lora = enable_lora

        self.intra_flatten = nn.Flatten(start_dim=2)
        self.intra_embed = nn.Linear(self.charge_discharge_length * 3, self.d_model)
        self.intra_MLP = nn.ModuleList([
            MLPBlock(self.d_model, self.d_ff, self.d_model, self.drop_rate)
            for _ in range(e_layers)
        ])

        self.pe = PositionalEmbedding(self.d_model)

        
        self.inter_TransformerEncoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(True, factor, attention_dropout=dropout,
                                      output_attention=False), d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(d_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(d_model * self.early_cycle_threshold, output_num)

        
        if enable_lora:
            target_modules = lora_target_modules or ["query_projection", "value_projection", "key_projection"]
            self._inject_dora(lora_rank, lora_alpha, target_modules)

            if freeze_base_model:
                self._freeze_non_dora_parameters()

            
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"[DoRA] 可训练参数: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    def _inject_dora(self, rank, alpha, target_modules):

        if isinstance(target_modules, str):
            target_modules = [m.strip() for m in target_modules.split(',')]

        
        name_mapping = {
            'q_proj': 'query_projection',
            'k_proj': 'key_projection',
            'v_proj': 'value_projection',
            'o_proj': 'out_projection'
        }

        actual_targets = []
        for name in target_modules:
            if name in name_mapping:
                actual_targets.append(name_mapping[name])
            elif name in name_mapping.values():
                actual_targets.append(name)
            else:
                print(f"[DoRA警告] 未知模块名: {name}，跳过")

        print(f"[DoRA] 实际目标模块: {actual_targets}")

        injected_count = 0

        for name, module in self.named_modules():
            if 'attention' in name.lower() and 'inner_attention' not in name.lower() and 'dropout' not in name.lower():

                for proj_name in actual_targets:
                    if hasattr(module, proj_name):
                        original_layer = getattr(module, proj_name)
                        if isinstance(original_layer, nn.Linear) and not isinstance(original_layer, LinearWithDoRA):
                            dora_layer = LinearWithDoRA(original_layer, rank, alpha)
                            setattr(module, proj_name, dora_layer)
                            injected_count += 1
                            print(f"[DoRA] ✓ 注入成功: {name}.{proj_name}")

        print(f"[DoRA] 总计注入: {injected_count} 个投影层")
        return injected_count

    def _freeze_non_dora_parameters(self):

        for name, param in self.named_parameters():
            
            
            is_dora_param = 'dora' in name.lower() or 'lora' in name.lower()

            if not is_dora_param:
                param.requires_grad = False

    def forward(self, cycle_curve_data, curve_attn_mask, return_embedding=False):
        cycle_curve_data = self.intra_flatten(cycle_curve_data)
        cycle_curve_data = self.intra_embed(cycle_curve_data)

        for i in range(self.e_layers):
            cycle_curve_data = self.intra_MLP[i](cycle_curve_data)

        cycle_curve_data = self.pe(cycle_curve_data) + cycle_curve_data

        curve_attn_mask = curve_attn_mask.unsqueeze(1)
        curve_attn_mask = torch.repeat_interleave(curve_attn_mask, curve_attn_mask.shape[-1], dim=1)
        curve_attn_mask = curve_attn_mask.unsqueeze(1)
        curve_attn_mask = curve_attn_mask == 0

        output, attns = self.inter_TransformerEncoder(cycle_curve_data, attn_mask=curve_attn_mask)

        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        preds = self.projection(output)

        if return_embedding:
            return preds, output
        return preds

    def save_lora_weights(self, path):

        
        dora_state = {k: v for k, v in self.state_dict().items() if 'dora' in k.lower()}
        torch.save(dora_state, path)
        print(f"[DoRA] 权重已保存: {path} (包含 {len(dora_state)} 个参数)")

    def load_lora_weights(self, path):

        state_dict = torch.load(path, map_location='cpu')
        self.load_state_dict(state_dict, strict=False)
        print(f"[DoRA] 权重已加载: {path}")