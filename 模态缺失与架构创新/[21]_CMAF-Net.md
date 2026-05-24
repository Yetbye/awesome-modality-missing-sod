# CMAF-Net: Brain Tumor Segmentation

## 论文基本信息

- **论文标题**: CMAF-Net: Cross-Modal Attention Fusion Network for Brain Tumor Segmentation
- **作者**: [待补充]
- **发表期刊**: QIMS 2024 (Quantitative Imaging in Medicine and Surgery)
- **论文链接**: https://arxiv.org/abs/[待补充]
- **代码仓库**: [待补充]

---

## 研究背景

### 1.1 脑肿瘤分割

多模态MRI在脑肿瘤分割中至关重要：
- T1: 解剖结构
- T1ce: 增强区域
- T2: 水肿区域
- FLAIR: 病变区域

### 1.2 模态缺失问题

临床实践中常见：
- 扫描时间限制
- 患者不耐受
- 设备限制

---

## 核心方法

### 2.1 跨模态注意力融合

```python
class CrossModalAttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=8)
        self.modality_embeddings = nn.Embedding(4, dim)  # 4种MRI模态
        
    def forward(self, features, modality_ids):
        """
        features: [B, M, D] - M个模态的特征
        modality_ids: [M] - 模态标识
        """
        # 添加模态嵌入
        mod_embed = self.modality_embeddings(modality_ids)
        features = features + mod_embed.unsqueeze(0)
        
        # 跨模态注意力
        attended, _ = self.cross_attn(features, features, features)
        return attended
```

### 2.2 模态缺失处理

```python
class ModalityRobustSegmentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleDict({
            't1': Encoder(),
            't1ce': Encoder(),
            't2': Encoder(),
            'flair': Encoder()
        })
        self.fusion = CrossModalAttentionFusion(512)
        self.decoder = Decoder()
        
    def forward(self, available_modalities):
        features = []
        modality_ids = []
        
        for mod_id, (mod_name, mod_data) in enumerate(available_modalities.items()):
            if mod_data is not None:
                feat = self.encoders[mod_name](mod_data)
                features.append(feat)
                modality_ids.append(mod_id)
        
        features = torch.stack(features, dim=1)
        modality_ids = torch.tensor(modality_ids)
        
        fused = self.fusion(features, modality_ids)
        segmentation = self.decoder(fused.mean(dim=1))
        
        return segmentation
```

---

## 实验结果

### 3.1 BraTS数据集

| 方法 | ET | WT | TC |
|------|-----|-----|-----|
| U-Net | 0.78 | 0.85 | 0.82 |
| nnU-Net | 0.82 | 0.88 | 0.85 |
| CMAF-Net | **0.85** | **0.90** | **0.88** |

### 3.2 模态缺失场景

**仅T1+T2可用**:

| 方法 | ET | WT |
|------|-----|-----|
| U-Net | 0.65 | 0.75 |
| CMAF-Net | **0.78** | **0.85** |

---

## 对领域的贡献

1. **医学应用**: 将模态缺失处理应用于医学分割
2. **临床价值**: 减少MRI扫描负担
3. **性能提升**: 在不完全模态下保持高精度

---

*注：本文基于论文公开信息整理。*
