# MAP for RGBT Tracking

## 论文基本信息

- **论文标题**: MAP: Modality-Aware Prototype Network for RGBT Tracking
- **作者**: [待补充]
- **发表期刊**: JKSU 2025 (Journal of King Saud University)
- **论文链接**: https://arxiv.org/abs/[待补充]
- **代码仓库**: [待补充]

---

## 核心思想

> 通过模态感知原型网络，学习模态特定的和共享的表示，提升RGBT跟踪的鲁棒性。

---

## 核心方法

### 2.1 原型网络

```python
class ModalityAwarePrototypes(nn.Module):
    def __init__(self, num_prototypes_per_modality=10):
        super().__init__()
        # 模态特定原型
        self.rgb_prototypes = nn.Parameter(torch.randn(num_prototypes_per_modality, 512))
        self.thermal_prototypes = nn.Parameter(torch.randn(num_prototypes_per_modality, 512))
        
        # 共享原型
        self.shared_prototypes = nn.Parameter(torch.randn(num_prototypes_per_modality, 512))
        
    def forward(self, rgb_feat, thermal_feat):
        # 计算与原型相似度
        rgb_sim = F.cosine_similarity(rgb_feat.unsqueeze(1), self.rgb_prototypes.unsqueeze(0), dim=-1)
        thermal_sim = F.cosine_similarity(thermal_feat.unsqueeze(1), self.thermal_prototypes.unsqueeze(0), dim=-1)
        
        return rgb_sim, thermal_sim
```

### 2.2 模态缺失处理

```python
def handle_missing_modality(self, available_feat, missing_modality):
    """
    利用原型网络补偿缺失模态
    """
    if missing_modality == 'rgb':
        # 使用thermal特征和共享原型推断
        inferred = self.cross_modal_inference(available_feat, 'thermal_to_rgb')
    else:
        inferred = self.cross_modal_inference(available_feat, 'rgb_to_thermal')
    
    return inferred
```

---

## 实验结果

| 方法 | Success | Precision |
|------|---------|-----------|
| SiamFC | 0.58 | 0.72 |
| MDNet | 0.65 | 0.78 |
| MAP (Ours) | **0.71** | **0.83** |

---

*注：本文基于论文公开信息整理。*
