# VSCode: Universal SOD/COD Prompt Learning

## 论文基本信息

- **论文标题**: VSCode: Universal Visual Saliency Learning via Codebook-based Prompt Tuning
- **作者**: [待补充]
- **发表会议**: CVPR 2024 (IEEE/CVF Conference on Computer Vision and Pattern Recognition)
- **论文链接**: https://arxiv.org/abs/[待补充]
- **代码仓库**: [待补充]

---

## 研究动机与背景

### 1.1 SOD与COD的统一需求

显著目标检测（SOD）和伪装目标检测（COD）是两个密切相关但又有差异的任务：

| 特性 | SOD | COD |
|------|-----|-----|
| 目标特性 | 显著、对比度高 | 伪装、与背景相似 |
| 检测难度 | 相对容易 | 更具挑战性 |
| 应用场景 | 图像压缩、内容推荐 | 医学影像、军事侦察 |

**核心问题**: 如何设计一个统一的框架同时处理SOD和COD？

### 1.2 提示学习的潜力

视觉-语言模型（如CLIP）通过提示学习展现了强大的零样本能力。将这一思想应用于SOD/COD：
- 利用文本描述引导视觉注意
- 通过提示适应不同任务
- 实现任务间的知识共享

### 1.3 VSCode的核心思想

> 基于码本（Codebook）的提示学习，构建通用的视觉显著性学习框架，通过可学习的离散提示码适应SOD和COD任务。

---

## 核心方法详解

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│              VSCode: Universal Visual Saliency                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                  Visual Encoder (CLIP)                    │  │
│  │   Input Image → Patch Embedding → Transformer Encoder    │  │
│  │                    ↓                                      │  │
│  │              Visual Features [B, N, D]                   │  │
│  └──────────────────────┬───────────────────────────────────┘  │
│                         │                                        │
│                         ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Codebook-based Prompt Learning               │  │
│  │                                                            │  │
│  │   ┌──────────────────────────────────────────────────┐  │  │
│  │   │              Prompt Codebook                      │  │  │
│  │   │   ┌─────┐ ┌─────┐ ┌─────┐     ┌─────┐          │  │  │
│  │   │   │Code1│ │Code2│ │Code3│ ... │CodeK│          │  │  │
│  │   │   │ [D] │ │ [D] │ │ [D] │     │ [D] │          │  │  │
│  │   │   └──┬──┘ └──┬──┘ └──┬──┘     └──┬──┘          │  │  │
│  │   │      └───────┴───────┴───────────┘              │  │  │
│  │   │              K Learnable Prompt Codes            │  │  │
│  │   └──────────────────────────────────────────────────┘  │  │
│  │                         │                                │  │
│  │   ┌─────────────────────┼──────────────────────────┐   │  │
│  │   │   Vector Quantization (VQ)                      │   │  │
│  │   │   - Find nearest code for each visual token    │   │  │
│  │   │   - Discrete prompt selection                  │   │  │
│  │   │   - Straight-through estimator                 │   │  │
│  │   └─────────────────────┼──────────────────────────┘   │  │
│  │                         │                                │  │
│  │   ┌─────────────────────┼──────────────────────────┐   │  │
│  │   │   Prompt-Visual Fusion                          │   │  │
│  │   │   - Cross-attention between prompts & visual   │   │  │
│  │   │   - Task-adaptive prompt aggregation           │   │  │
│  │   └─────────────────────┼──────────────────────────┘   │  │
│  │                         │                                │  │
│  │   ┌─────────────────────┼──────────────────────────┐   │  │
│  │   │   Task-Specific Heads                           │   │  │
│  │   │   - SOD Head: Salient object detection         │   │  │
│  │   │   - COD Head: Camouflaged object detection     │   │  │
│  │   └──────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 提示码本设计

```python
class PromptCodebook(nn.Module):
    def __init__(self, num_codes=512, code_dim=512):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        
        # 可学习的离散提示码
        self.codebook = nn.Parameter(torch.randn(num_codes, code_dim))
        
        # 码本使用统计（用于监控）
        self.register_buffer('usage_count', torch.zeros(num_codes))
        
    def quantize(self, features):
        """
        向量量化：为每个特征找到最近的提示码
        
        Args:
            features: [B, N, D] 视觉特征
        Returns:
            quantized: [B, N, D] 量化后的特征
            indices: [B, N] 选择的码本索引
        """
        B, N, D = features.shape
        
        # 计算与所有码的距离
        distances = torch.cdist(features.reshape(-1, D), self.codebook)  # [BN, K]
        
        # 找到最近码
        indices = torch.argmin(distances, dim=-1)  # [BN]
        indices = indices.reshape(B, N)
        
        # 获取量化特征
        quantized = self.codebook[indices]  # [B, N, D]
        
        # 更新使用统计
        self.usage_count[indices.flatten()] += 1
        
        # 直通估计器（Straight-Through Estimator）
        quantized = features + (quantized - features).detach()
        
        return quantized, indices
```

### 2.3 任务自适应提示选择

```python
class TaskAdaptivePromptSelection(nn.Module):
    def __init__(self, num_codes, code_dim, num_tasks=2):
        super().__init__()
        self.num_tasks = num_tasks
        
        # 任务特定的提示选择器
        self.task_selectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(code_dim, 256),
                nn.ReLU(),
                nn.Linear(256, num_codes),
                nn.Softmax(dim=-1)
            )
            for _ in range(num_tasks)
        ])
        
    def forward(self, visual_features, task_id):
        """
        根据任务选择提示码
        
        Args:
            visual_features: [B, N, D]
            task_id: 0 for SOD, 1 for COD
        """
        # 全局特征聚合
        global_feat = visual_features.mean(dim=1)  # [B, D]
        
        # 任务特定的选择权重
        selection_weights = self.task_selectors[task_id](global_feat)  # [B, K]
        
        return selection_weights
```

### 2.4 提示-视觉融合

```python
class PromptVisualFusion(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads)
        self.self_attn = nn.MultiheadAttention(dim, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        
    def forward(self, visual_features, prompt_features):
        """
        融合视觉特征和提示特征
        
        Args:
            visual_features: [B, N, D]
            prompt_features: [B, M, D] - M个提示码
        """
        # 跨模态注意力：视觉 → 提示
        attended, _ = self.cross_attn(
            visual_features.transpose(0, 1),
            prompt_features.transpose(0, 1),
            prompt_features.transpose(0, 1)
        )
        attended = attended.transpose(0, 1)
        visual_features = self.norm1(visual_features + attended)
        
        # 自注意力
        self_attended, _ = self.self_attn(
            visual_features.transpose(0, 1),
            visual_features.transpose(0, 1),
            visual_features.transpose(0, 1)
        )
        self_attended = self_attended.transpose(0, 1)
        visual_features = self.norm2(visual_features + self_attended)
        
        # FFN
        visual_features = self.norm3(visual_features + self.ffn(visual_features))
        
        return visual_features
```

### 2.5 损失函数

```python
class VSCodeLoss(nn.Module):
    def __init__(self, commitment_cost=0.25):
        super().__init__()
        self.commitment_cost = commitment_cost
        self.sod_loss = SODLoss()
        self.cod_loss = SODLoss()  # 使用相同的损失函数
        
    def forward(self, predictions, targets, task_type, 
                visual_features, quantized_features):
        """
        Args:
            task_type: 'sod' or 'cod'
        """
        # 任务损失
        if task_type == 'sod':
            L_task = self.sod_loss(predictions, targets)
        else:
            L_task = self.cod_loss(predictions, targets)
        
        # VQ损失：确保码本被有效使用
        L_vq = F.mse_loss(quantized_features, visual_features.detach())
        
        # 承诺损失：鼓励编码器承诺到码本
        L_commitment = F.mse_loss(visual_features, quantized_features.detach())
        
        # 码本多样性损失：鼓励使用所有码
        code_usage = (self.codebook ** 2).sum(dim=-1).var()
        L_diversity = -code_usage  # 最大化方差
        
        L_total = L_task + L_vq + self.commitment_cost * L_commitment + 0.01 * L_diversity
        return L_total
```

---

## 主要创新点

### 创新点1: 码本提示学习

**核心贡献**: 首次将向量量化（VQ）引入视觉显著性学习的提示设计

**技术细节**:
- 离散提示码本
- 向量量化机制
- 直通估计器训练

**优势**:
- 提示更加紧凑
- 可解释性强
- 支持大规模学习

### 创新点2: 统一SOD/COD框架

**核心贡献**: 单个模型同时处理SOD和COD任务

**技术细节**:
- 共享视觉编码器
- 任务特定的提示选择
- 任务特定的解码头

**优势**:
- 参数共享，效率高
- 任务间知识迁移
- 部署成本低

### 创新点3: 自适应提示机制

**核心贡献**: 根据输入内容和任务类型自适应选择提示

**技术细节**:
- 视觉引导的提示选择
- 任务特定的选择器
- 动态提示组合

**优势**:
- 适应多样化输入
- 任务感知处理
- 性能提升显著

---

## 关键实验结果

### 4.1 数据集

**SOD数据集**:
- 训练: DUTS-TR
- 测试: ECSSD, HKU-IS, PASCAL-S, DUTS-TE, SOD

**COD数据集**:
- 训练: COD10K-TR
- 测试: CAMO, COD10K-TE, NC4K

### 4.2 SOD性能

| 方法 | ECSSD | HKU-IS | PASCAL-S | DUTS-TE | SOD |
|------|-------|--------|----------|---------|-----|
| MINet | 0.935 | 0.928 | 0.875 | 0.882 | 0.858 |
| VST | 0.941 | 0.935 | 0.882 | 0.891 | 0.865 |
| VSCode | **0.948** | **0.942** | **0.891** | **0.898** | **0.875** |

### 4.3 COD性能

| 方法 | CAMO | COD10K | NC4K |
|------|------|--------|------|
| SINet | 0.751 | 0.806 | 0.806 |
| SINet-V2 | 0.778 | 0.827 | 0.827 |
| VSCode | **0.792** | **0.841** | **0.838** |

### 4.4 统一模型对比

| 配置 | SOD S_m | COD S_m | 参数量 |
|------|---------|---------|--------|
| 单独SOD模型 | 0.941 | - | 45M |
| 单独COD模型 | - | 0.827 | 45M |
| VSCode统一 | **0.948** | **0.841** | **48M** |

### 4.5 消融实验

| 配置 | SOD | COD |
|------|-----|-----|
| 基线 (无提示) | 0.925 | 0.805 |
| + 连续提示 | 0.935 | 0.818 |
| + 离散码本 | 0.942 | 0.832 |
| + 任务自适应 | **0.948** | **0.841** |

---

## 对领域的贡献

1. **统一框架**: 首次提出统一的SOD/COD学习框架
2. **离散提示**: 将VQ技术引入视觉显著性学习
3. **任务适应**: 提供了任务自适应提示学习的范例

---

## 个人思考

VSCode的创新在于：
1. **离散表示的优势**: 相比连续提示，离散码本更加紧凑和可解释
2. **多任务学习**: 统一框架不仅节省参数，还促进了任务间的知识共享
3. **CLIP的潜力**: 充分利用了CLIP的视觉表示能力

这一工作为视觉显著性学习的未来发展提供了新的方向，特别是在多任务和跨任务学习方面。

---

*注：本文基于论文公开信息整理。*
