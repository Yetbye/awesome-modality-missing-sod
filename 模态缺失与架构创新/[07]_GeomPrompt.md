# GeomPrompt: Geometric Prompt Learning

## 论文基本信息

- **论文标题**: GeomPrompt: Geometric Prompt Learning for Salient Object Detection with Missing Depth
- **作者**: [待补充]
- **发表会议/期刊**: [待补充]
- **论文链接**: https://arxiv.org/abs/[待补充]
- **代码仓库**: [待补充]

---

## 研究动机与背景

### 1.1 深度缺失的挑战

在RGB-D SOD中，深度信息的缺失是一个常见问题。深度图提供了关键的空间几何信息：
- 物体与背景的相对距离
- 场景的三维结构
- 遮挡关系

当深度缺失时，RGB模态难以准确判断这些几何关系。

### 1.2 几何信息的重要性

几何信息对SOD至关重要：

| 几何线索 | 作用 |
|----------|------|
| 边缘梯度 | 物体边界定位 |
| 纹理变化 | 表面结构识别 |
| 透视关系 | 深度推断 |
| 对称性 | 显著性判断 |

### 1.3 GeomPrompt的核心思想

> 通过几何提示学习，从RGB图像中显式提取几何线索，补偿缺失的深度信息。

---

## 核心方法详解

### 2.1 几何提示设计

```python
class GeometricPrompts:
    """几何提示集合"""
    
    PROMPTS = {
        'edge': 'Object boundaries with strong gradient changes',
        'texture': 'Surface texture patterns indicating depth',
        'perspective': 'Perspective lines converging to vanishing points',
        'symmetry': 'Symmetric structures suggesting object centers',
        'occlusion': 'Occlusion boundaries between objects',
        'shadow': 'Shadow patterns indicating 3D structure'
    }
    
    def get_prompt(self, geometric_type):
        return self.PROMPTS[geometric_type]
```

### 2.2 几何特征提取

```python
class GeometricFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 边缘检测
        self.edge_detector = CannyEdgeDetector()
        
        # 纹理分析
        self.texture_analyzer = GLCMTexture()
        
        # 透视检测
        self.perspective_detector = HoughTransform()
        
        # 对称性检测
        self.symmetry_detector = SymmetryAnalyzer()
        
    def forward(self, rgb_image):
        features = {}
        features['edge'] = self.edge_detector(rgb_image)
        features['texture'] = self.texture_analyzer(rgb_image)
        features['perspective'] = self.perspective_detector(rgb_image)
        features['symmetry'] = self.symmetry_detector(rgb_image)
        return features
```

### 2.3 几何提示编码

```python
class GeometricPromptEncoder(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        self.text_encoder = CLIPTextEncoder()
        self.geometric_proj = nn.Linear(768, embed_dim)
        
    def encode_prompts(self, geometric_types):
        """
        编码几何提示
        
        Args:
            geometric_types: ['edge', 'texture', ...]
        """
        prompts = [GeometricPrompts.get_prompt(gt) for gt in geometric_types]
        text_features = self.text_encoder(prompts)
        return self.geometric_proj(text_features)
```

### 2.4 几何-视觉融合

```python
class GeometricVisualFusion(nn.Module):
    def __init__(self, visual_dim, geometric_dim):
        super().__init__()
        self.cross_attention = CrossAttention(visual_dim, geometric_dim)
        self.fusion_gate = nn.Sequential(
            nn.Linear(visual_dim + geometric_dim, visual_dim),
            nn.Sigmoid()
        )
        
    def forward(self, visual_features, geometric_features):
        """
        融合视觉特征和几何提示特征
        """
        # 跨模态注意力
        attended = self.cross_attention(visual_features, geometric_features)
        
        # 门控融合
        concat = torch.cat([visual_features, attended], dim=-1)
        gate = self.fusion_gate(concat)
        
        fused = gate * visual_features + (1 - gate) * attended
        return fused
```

### 2.5 深度估计辅助

```python
class GeometryBasedDepthEstimation(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_predictor = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 1, 3, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, geometric_features):
        """
        基于几何线索估计深度
        """
        estimated_depth = self.depth_predictor(geometric_features)
        return estimated_depth
```

---

## 主要创新点

### 创新点1: 几何提示学习

**核心贡献**: 将几何知识显式编码为可学习的提示

**技术细节**:
- 6种几何线索类型
- 文本提示描述
- 与视觉特征对齐

### 创新点2: 深度补偿机制

**核心贡献**: 从RGB中恢复几何信息补偿深度

**技术细节**:
- 多线索几何提取
- 深度估计网络
- 几何-深度一致性

### 创新点3: 提示自适应选择

**核心贡献**: 根据场景自适应选择几何提示

**技术细节**:
- 场景类型分类
- 提示重要性评估
- 动态提示组合

---

## 关键实验结果

### 4.1 深度缺失场景性能

| 方法 | RGB-D | RGB only | 深度补偿质量 |
|------|-------|----------|--------------|
| D3Net | 0.918 | 0.885 | - |
| S2MA | 0.925 | 0.892 | - |
| GeomPrompt | **0.928** | **0.912** | **0.78** |

### 4.2 几何线索贡献

| 几何线索 | 单独贡献 | 组合贡献 |
|----------|----------|----------|
| Edge | +2.1% | - |
| Texture | +1.8% | - |
| Perspective | +1.5% | - |
| Symmetry | +1.2% | - |
| 全部 | - | **+5.8%** |

---

## 对领域的贡献

1. **几何提示**: 开创了几何信息显式建模的新方法
2. **深度补偿**: 提供了无需深度传感器的解决方案
3. **可解释性**: 几何提示具有良好的可解释性

---

## 个人思考

GeomPrompt展示了如何将领域知识（几何学）转化为可学习的提示。这种方法：
- 不依赖额外的传感器
- 具有良好的可解释性
- 可以与其他方法结合使用

对于深度传感器不可用或成本敏感的场景，这是一个实用的解决方案。

---

*注：本文基于论文公开信息整理。*
