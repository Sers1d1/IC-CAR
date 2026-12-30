"""
HLFA: Hierarchical Layer Feature Aggregation Module
层次化特征聚合模块

核心创新点:
1. 动态门控机制 (Dynamic Gating) - 根据输入自适应调整层权重
2. 通道注意力校准 (Channel Attention Calibration) - 增强重要通道
3. 渐进式特征增强 (Progressive Feature Enhancement) - 跨阶段信息流动
4. 语义对齐约束 (Semantic Alignment) - 保持与CLIP语义空间对齐
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class QuickGELU(nn.Module):
    """Fast GELU approximation"""
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ChannelAttention(nn.Module):
    """
    通道注意力模块 - 学习每个通道的重要性
    类似 SE-Net (Squeeze-and-Excitation)
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, C] 输入特征
        Returns:
            [B, N, C] 通道加权后的特征
        """
        B, N, C = x.shape
        # Squeeze: [B, N, C] -> [B, C, N] -> [B, C, 1] -> [B, C]
        y = x.permute(0, 2, 1)  # [B, C, N]
        y = self.avg_pool(y).squeeze(-1)  # [B, C]
        # Excitation: [B, C] -> channel weights
        y = self.fc(y)  # [B, C]
        # Scale: broadcast multiply
        return x * y.unsqueeze(1)  # [B, N, C]


class DynamicGatingUnit(nn.Module):
    """
    动态门控单元 - 根据输入内容自适应生成层权重
    比固定的可学习权重更灵活
    """
    def __init__(self, hidden_dim: int, num_layers: int = 3):
        super().__init__()
        self.num_layers = num_layers
        
        # 全局特征提取
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # 门控网络：根据全局特征生成层权重
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 4, num_layers),
        )
        
        # 温度参数，控制softmax的锐利程度
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(self, features_list: list) -> torch.Tensor:
        """
        Args:
            features_list: list of [B, N, C] tensors, length = num_layers
        Returns:
            weights: [B, num_layers] 动态权重
        """
        # Stack features: [B, num_layers, N, C]
        stacked = torch.stack(features_list, dim=1)
        B, L, N, C = stacked.shape
        
        # 全局平均特征: [B, num_layers, C]
        global_feats = stacked.mean(dim=2)
        
        # 聚合所有层的全局特征: [B, C]
        aggregated = global_feats.mean(dim=1)
        
        # 生成门控权重: [B, num_layers]
        gate_logits = self.gate_net(aggregated)
        weights = F.softmax(gate_logits / self.temperature.clamp(min=0.1), dim=-1)
        
        return weights


class LayerAggregationBlock(nn.Module):
    """
    单阶段的层聚合块
    包含: 动态门控 + 通道注意力 + 特征投影
    """
    def __init__(self, hidden_dim: int, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_layers = num_layers
        
        # 动态门控
        self.gating = DynamicGatingUnit(hidden_dim, num_layers)
        
        # 通道注意力
        self.channel_attn = ChannelAttention(hidden_dim, reduction=16)
        
        # 特征投影（带残差）
        self.proj = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(hidden_dim, hidden_dim)),
            ("gelu", QuickGELU()),
            ("dropout1", nn.Dropout(dropout)),
            ("fc2", nn.Linear(hidden_dim, hidden_dim)),
            ("dropout2", nn.Dropout(dropout)),
        ]))
        
        # 层归一化
        self.norm = nn.LayerNorm(hidden_dim)
        
        # 残差缩放因子
        self.scale = nn.Parameter(torch.ones(1) * 0.1)
    
    def forward(self, features_list: list) -> tuple:
        """
        Args:
            features_list: list of [B, N, C] tensors
        Returns:
            output: [B, N, C] 聚合后的特征
            weights: [B, num_layers] 使用的权重（用于可视化/分析）
        """
        # 动态门控权重
        weights = self.gating(features_list)  # [B, num_layers]
        
        # 加权聚合
        stacked = torch.stack(features_list, dim=1)  # [B, L, N, C]
        # weights: [B, L] -> [B, L, 1, 1] for broadcasting
        weighted = (stacked * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [B, N, C]
        
        # 通道注意力校准
        calibrated = self.channel_attn(weighted)
        
        # 特征投影（带残差连接）
        output = calibrated + self.scale * self.proj(self.norm(calibrated))
        
        return output, weights


class CrossStageEnhancement(nn.Module):
    """
    跨阶段增强模块 - 让粗粒度指导细粒度，细粒度补充粗粒度
    使用轻量级的交叉注意力
    """
    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            QuickGELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(0.1),
        )
        self.scale = nn.Parameter(torch.ones(1) * 0.1)
    
    def forward(self, query_feat: torch.Tensor, context_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query_feat: [B, N, C] 要增强的特征
            context_feat: [B, N, C] 提供上下文的特征
        Returns:
            [B, N, C] 增强后的特征
        """
        # Cross-attention
        q = self.norm1(query_feat)
        k = v = self.norm2(context_feat)
        attn_out, _ = self.cross_attn(q, k, v)
        
        # Residual connection with small scale
        enhanced = query_feat + self.scale * attn_out
        
        # FFN with residual
        enhanced = enhanced + self.scale * self.ffn(self.norm1(enhanced))
        
        return enhanced


class HLFAModule(nn.Module):
    """
    HLFA: Hierarchical Layer Feature Aggregation
    层次化特征聚合模块
    
    主要组件:
    1. 三个LayerAggregationBlock分别处理浅/中/深层特征
    2. CrossStageEnhancement实现跨阶段信息流动
    3. 最终的自适应融合
    
    与GSA的主要区别:
    - 动态门控 vs 静态权重
    - 通道注意力校准
    - 跨阶段增强
    - 更深层的特征交互
    """
    
    def __init__(
        self, 
        hidden_dim: int = 768,
        num_stages: int = 3,
        layers_per_stage: list = [3, 3, 1],  # 每个阶段包含多少层
        dropout: float = 0.1,
        enable_cross_stage: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.layers_per_stage = layers_per_stage
        self.enable_cross_stage = enable_cross_stage
        
        # 三个阶段的聚合块
        self.stage_blocks = nn.ModuleList([
            LayerAggregationBlock(hidden_dim, num_layers=n, dropout=dropout)
            for n in layers_per_stage
        ])
        
        # 跨阶段增强（可选）
        if enable_cross_stage:
            # 粗粒度增强细粒度
            self.coarse_to_fine = CrossStageEnhancement(hidden_dim)
            # 细粒度补充粗粒度（双向）
            self.fine_to_coarse = CrossStageEnhancement(hidden_dim)
        
        # 最终融合的动态门控
        self.final_gating = DynamicGatingUnit(hidden_dim, num_stages)
        
        # 最终投影
        self.final_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            QuickGELU(),
            nn.Dropout(dropout),
        )
        
        # 残差连接的缩放
        self.output_scale = nn.Parameter(torch.ones(1) * 0.5)
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(
        self, 
        multi_layer_features: list,
        return_stage_weights: bool = False
    ) -> dict:
        """
        Args:
            multi_layer_features: list of 7 tensors, each [B, N, C]
                                  对应 Layer 5,6,7,8,9,10,11 的特征
            return_stage_weights: 是否返回各阶段的权重（用于可视化）
        
        Returns:
            dict containing:
                - 'fused_features': [B, N, C] 最终融合特征
                - 'stage_features': list of [B, N, C] 各阶段特征（可选）
                - 'stage_weights': 各阶段使用的权重（可选）
        """
        assert len(multi_layer_features) == 7, f"Expected 7 layers, got {len(multi_layer_features)}"
        
        # 分配到三个阶段
        # Stage 0 (Fine): Layer 5,6,7 -> indices 0,1,2
        # Stage 1 (Medium): Layer 8,9,10 -> indices 3,4,5
        # Stage 2 (Coarse): Layer 11 -> index 6
        stage_inputs = [
            multi_layer_features[0:3],   # Fine-grained
            multi_layer_features[3:6],   # Medium-grained
            [multi_layer_features[6]],   # Coarse-grained (single layer)
        ]
        
        # 各阶段独立聚合
        stage_features = []
        stage_weights = []
        for i, (block, inputs) in enumerate(zip(self.stage_blocks, stage_inputs)):
            feat, weights = block(inputs)
            stage_features.append(feat)
            stage_weights.append(weights)
        
        # 跨阶段增强
        if self.enable_cross_stage:
            fine_feat, medium_feat, coarse_feat = stage_features
            
            # 粗粒度 -> 增强细粒度（提供语义指导）
            fine_enhanced = self.coarse_to_fine(fine_feat, coarse_feat)
            
            # 细粒度 -> 补充粗粒度（提供细节信息）
            coarse_enhanced = self.fine_to_coarse(coarse_feat, fine_feat)
            
            # 更新特征
            stage_features = [fine_enhanced, medium_feat, coarse_enhanced]
        
        # 最终融合
        final_weights = self.final_gating(stage_features)  # [B, 3]
        stacked = torch.stack(stage_features, dim=1)  # [B, 3, N, C]
        fused = (stacked * final_weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # [B, N, C]
        
        # 最终投影
        output = self.final_proj(fused)
        
        result = {
            'fused_features': output,
            'stage_features': stage_features,
        }
        
        if return_stage_weights:
            result['stage_weights'] = {
                'fine_weights': stage_weights[0],      # [B, 3] for layers 5,6,7
                'medium_weights': stage_weights[1],    # [B, 3] for layers 8,9,10
                'coarse_weights': stage_weights[2],    # [B, 1] for layer 11
                'fusion_weights': final_weights,       # [B, 3] for stage fusion
            }
        
        return result


# ============ 辅助函数 ============

def build_hlfa_module(config: dict = None) -> HLFAModule:
    """
    构建HLFA模块的工厂函数
    
    Args:
        config: 配置字典，包含:
            - hidden_dim: 特征维度 (default: 768)
            - dropout: dropout率 (default: 0.1)
            - enable_cross_stage: 是否启用跨阶段增强 (default: True)
    """
    default_config = {
        'hidden_dim': 768,
        'num_stages': 3,
        'layers_per_stage': [3, 3, 1],
        'dropout': 0.1,
        'enable_cross_stage': True,
    }
    
    if config is not None:
        default_config.update(config)
    
    return HLFAModule(**default_config)


if __name__ == "__main__":
    # 测试代码
    print("Testing HLFA Module...")
    
    # 模拟输入：7层特征，每层 [B=2, N=196, C=768]
    B, N, C = 2, 196, 768
    multi_layer_features = [torch.randn(B, N, C) for _ in range(7)]
    
    # 创建模块
    hlfa = HLFAModule(hidden_dim=C)
    
    # 前向传播
    output = hlfa(multi_layer_features, return_stage_weights=True)
    
    print(f"Input: 7 layers of shape [{B}, {N}, {C}]")
    print(f"Output fused_features: {output['fused_features'].shape}")
    print(f"Stage features: {[f.shape for f in output['stage_features']]}")
    print(f"Fusion weights: {output['stage_weights']['fusion_weights']}")
    
    # 参数量统计
    total_params = sum(p.numel() for p in hlfa.parameters())
    trainable_params = sum(p.numel() for p in hlfa.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\nHLFA Module test passed!")
