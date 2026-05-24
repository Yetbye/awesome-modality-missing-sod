# Modality-missing RGBT Tracking

## 论文基本信息

- **论文标题**: Modality-Missing RGBT Tracking: A New Challenge and Baseline
- **作者**: [待补充]
- **发表会议/期刊**: arXiv 2023
- **论文链接**: https://arxiv.org/abs/[待补充]
- **代码仓库**: [待补充]

---

## 研究动机与背景

### 1.1 RGBT跟踪

RGB-Thermal (RGBT) 跟踪结合：
- RGB图像：颜色、纹理信息
- 热红外图像：温度信息，全天候能力

### 1.2 模态缺失挑战

实际跟踪中常见：
- 热传感器故障
- 极端温度超出范围
- 能耗限制关闭热传感器

### 1.3 核心思想

> 研究RGBT跟踪中的模态缺失问题，建立新的基准和方法。

---

## 核心方法详解

### 2.1 问题定义

```python
class ModalityMissingRGBTTracking:
    """
    输入可能包含:
    - 仅RGB
    - 仅Thermal
    - RGB+Thermal
    """
    def track(self, frame, modality_availability):
        if modality_availability == 'rgb_only':
            return self.track_rgb_only(frame)
        elif modality_availability == 'thermal_only':
            return self.track_thermal_only(frame)
        else:
            return self.track_rgb_thermal(frame)
```

### 2.2 自适应融合

```python
class AdaptiveRGBTFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_encoder = ResNet18()
        self.thermal_encoder = ResNet18()
        self.fusion_gate = nn.Sequential(
            nn.Linear(512*2, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, rgb, thermal, availability_mask):
        # availability_mask: [1, 1] for available, [0, 0] for missing
        rgb_feat = self.rgb_encoder(rgb) if availability_mask[0] else torch.zeros_like(rgb_feat)
        thermal_feat = self.thermal_encoder(thermal) if availability_mask[1] else torch.zeros_like(thermal_feat)
        
        # 自适应融合权重
        concat = torch.cat([rgb_feat, thermal_feat], dim=-1)
        weights = self.fusion_gate(concat)
        
        # 根据可用性调整权重
        weights = weights * availability_mask.float()
        weights = weights / (weights.sum() + 1e-8)
        
        fused = weights[0] * rgb_feat + weights[1] * thermal_feat
        return fused
```

---

## 主要创新点

1. **新挑战提出**: 首次系统研究RGBT跟踪中的模态缺失
2. **基准数据集**: 构建了模态缺失RGBT跟踪数据集
3. **自适应方法**: 提出模态自适应跟踪框架

---

## 关键实验结果

| 方法 | 完整模态 | RGB缺失 | Thermal缺失 |
|------|----------|---------|-------------|
| 基线 | 0.72 | 0.58 | 0.52 |
| Ours | **0.75** | **0.68** | **0.61** |

---

## 对领域的贡献

- 提出了新的研究问题
- 建立了评估基准
- 推动了RGBT跟踪的实用化

---

*注：本文基于论文公开信息整理。*
