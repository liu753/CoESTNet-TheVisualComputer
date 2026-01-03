import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class MultiScaleFeatureEnhancement(nn.Module):
    """创新点1：多尺度特征增强模块（MSFE）"""

    def __init__(self, in_channels=512, reduction_ratio=16):  #16
        super().__init__()
        self.in_channels = in_channels

        # 多尺度卷积分支
        self.branch1 = nn.Conv2d(in_channels, in_channels // 4, 1)
        self.branch2 = nn.Conv2d(in_channels, in_channels // 4, 3, padding=1)
        self.branch3 = nn.Conv2d(in_channels, in_channels // 4, 3, padding=2, dilation=2)
        self.branch4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1)
        )

        # 特征融合与校准
        self.fusion = nn.Conv2d(in_channels, in_channels, 1)
        self.calibration = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        b1 = F.relu(self.branch1(x))
        b2 = F.relu(self.branch2(x))
        b3 = F.relu(self.branch3(x))
        b4 = F.relu(F.interpolate(self.branch4(x), size=x.shape[2:], mode='bilinear'))

        fused = torch.cat([b1, b2, b3, b4], dim=1)
        fused = self.fusion(fused)

        attention = self.calibration(fused)
        return fused * attention + x  # 残差连接


class TemporalFeatureAggregationGate(nn.Module):
    """时序特征聚合门控模块（TFAG）- 优化版"""

    def __init__(self, feature_dim=512, num_frames=16, reduction_ratio=8):  #16
        super().__init__()
        self.feature_dim = feature_dim
        self.num_frames = num_frames

        # 轻量级帧重要性学习
        self.frame_importance = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feature_dim // reduction_ratio, 1),
            nn.Sigmoid()
        )

        # 简化版特征变换
        self.feature_transform = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feature_dim // 2, feature_dim)
        )

        # 轻量级门控机制
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // reduction_ratio, feature_dim),
            nn.Sigmoid()
        )

        # 参数量统计
        total_params = sum(p.numel() for p in self.parameters())


    def forward(self, frame_features):
        # frame_features: [batch_size, num_frames, feature_dim]
        batch_size, num_frames, feature_dim = frame_features.shape

        # 1. 学习每帧的重要性权重
        importance_weights = self.frame_importance(frame_features)  # [B, T, 1]

        # 2. 重要性加权特征
        weighted_features = frame_features * importance_weights  # [B, T, D]

        # 3. 时序聚合（加权平均而非简单求和）
        aggregated = torch.sum(weighted_features, dim=1) / (torch.sum(importance_weights, dim=1) + 1e-8)  # [B, D]
        aggregated = self.feature_transform(aggregated)  # [B, D]

        # 4. 门控融合（增强重要帧的特征）
        aggregated_expanded = aggregated.unsqueeze(1).expand(-1, num_frames, -1)  # [B, T, D]
        gate_input = torch.cat([frame_features, aggregated_expanded], dim=-1)  # [B, T, 2D]
        gate_weights = self.gate(gate_input)  # [B, T, D]

        # 5. 输出增强的时序特征
        enhanced_features = frame_features * gate_weights  # [B, T, D]

        # 返回聚合特征和重要性权重（用于可视化）
        # final_aggregated = torch.mean(enhanced_features, dim=1)  # [B, D]

        # return final_aggregated, importance_weights.squeeze(-1)
        return enhanced_features, importance_weights.squeeze(-1)  # [B,16,512], [B,16]


class EssentialTransformer(nn.Module):
    """必需组件Transformer """

    def __init__(self, feature_dim=512, num_frames=16): #16
        super().__init__()

        #真正能优化的FFN部分
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )

        self.pos_encoding = nn.Parameter(torch.randn(1, num_frames, feature_dim) * 0.02)
        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)

        #真正优化：使用更激进的Bottleneck
        bottleneck_dim = feature_dim // 4  # 512→128 (大幅降维)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, bottleneck_dim),  # 512→128
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(bottleneck_dim, feature_dim)  # 128→512
        )
        # 新参数量: 512×128 + 128×512 = 131,072 (减少50%!)

        self.alpha = 0.3

        params = sum(p.numel() for p in self.parameters())
        original_ffn_params = 262912
        new_ffn_params = 131072
        reduction = (original_ffn_params - new_ffn_params) / original_ffn_params * 100

        print(f"真正优化Transformer参数量: {params:,}")
        print(f"   - 注意力: {sum(p.numel() for p in self.multihead_attn.parameters()):,} (固定)")
        print(f"   - FFN: {new_ffn_params:,} (原{original_ffn_params:,}, 减少{reduction:.1f}%)")
        print(f"   - 总减少: {(1323776 - params) / 1323776 * 100:.1f}%")

    def forward(self, temporal_features, importance_weights):
        x = temporal_features + self.pos_encoding
        attn_output, _ = self.multihead_attn(x, x, x)
        x = self.norm1(x + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        output = temporal_features + x * self.alpha
        return output

class OptimizedTransformerModel(nn.Module):
    """优化后的Transformer模型 - 精准削减"""

    def __init__(self, num_classes=7, weights_path=None, dropout_rate=0.5, freeze_until_layer=2):
        super().__init__()

        # 基础结构（完全不变）
        self.cnn_backbone = models.resnet18(pretrained=False)
        if weights_path:
            state_dict = torch.load(weights_path)
            if 'state_dict' in state_dict:
                state_dict = state_dict['state_dict']
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            self.cnn_backbone.load_state_dict(state_dict, strict=False)

        # 冻结层（补上这个方法）
        self._freeze_layers(freeze_until_layer)

        self.feature_extractor = nn.Sequential(
            self.cnn_backbone.conv1,
            self.cnn_backbone.bn1,
            self.cnn_backbone.relu,
            self.cnn_backbone.maxpool,
            self.cnn_backbone.layer1,
            self.cnn_backbone.layer2,
            self.cnn_backbone.layer3,
            self.cnn_backbone.layer4
        )

        # 创新模块（完全不变）
        self.msfe = MultiScaleFeatureEnhancement(512)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.tfag = TemporalFeatureAggregationGate(512, 16)  #16

        # 选择精准优化的Transformer版本
        self.transformer = EssentialTransformer(512, 16) #16

        # 分类头（完全不变）
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(256, num_classes)
        )

        self._print_parameters()

    def _freeze_layers(self, freeze_until_layer):
        """冻结前N层 - 补上这个方法"""
        if freeze_until_layer >= 1:
            for p in self.cnn_backbone.conv1.parameters():
                p.requires_grad = False
            for p in self.cnn_backbone.bn1.parameters():
                p.requires_grad = False
            for p in self.cnn_backbone.layer1.parameters():
                p.requires_grad = False
            print("冻结 conv1, bn1, layer1")

        if freeze_until_layer >= 2:
            for p in self.cnn_backbone.layer2.parameters():
                p.requires_grad = False
            print("冻结 layer2")

    def _print_parameters(self):
        """打印参数量统计"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        print(f"\n精准优化模型参数量统计:")
        print(f"总参数量: {total_params:,}")
        print(f"可训练参数量: {trainable_params:,}")
        print(f"MSFE: {sum(p.numel() for p in self.msfe.parameters()):,}")
        print(f"TFAG: {sum(p.numel() for p in self.tfag.parameters()):,}")
        print(f"Transformer: {sum(p.numel() for p in self.transformer.parameters()):,}")
        print(f"   - 保留了多头注意力、位置编码、层归一化等核心组件")

    def forward(self, x, return_analysis=False):
        # 前向传播完全不变
        batch_size, num_frames, C, H, W = x.shape

        # 1. 空间特征提取 + MSFE增强
        x = x.view(-1, C, H, W)
        features = self.feature_extractor(x)
        enhanced_features = self.msfe(features)

        # 全局池化
        global_features = self.global_pool(enhanced_features)
        global_features = self.flatten(global_features)
        temporal_features = global_features.view(batch_size, num_frames, -1)

        # 2. TFAG特征增强
        enhanced_temporal_features, importance_weights = self.tfag(temporal_features)

        # 3. Transformer处理（核心功能完全保留）
        transformer_output = self.transformer(enhanced_temporal_features, importance_weights)

        # 4. 加权聚合
        weights = importance_weights.unsqueeze(-1)
        weighted_sum = torch.sum(transformer_output * weights, dim=1)
        total_weights = torch.sum(weights, dim=1) + 1e-8
        final_features = weighted_sum / total_weights

        # 5. 分类
        output = self.classifier(final_features)

        if return_analysis:
            analysis_info = {
                'importance_weights': importance_weights,
                'transformer_type': self.transformer.__class__.__name__
            }
            return output, analysis_info
        else:
            return output