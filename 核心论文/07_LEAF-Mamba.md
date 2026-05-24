# LEAF-Mamba: 局部强调自适应融合Mamba

## 论文基本信息

| 项目        | 内容                                                                 |
| --------- | ------------------------------------------------------------------ |
| **标题**    | LEAF-Mamba: Locally Emphasized Adaptive Fusion Mamba for RGB-D SOD |
| **作者**    | 待补充                                                                |
| **会议**    | ACM MM 2025                                                        |
| **arXiv** | arXiv:2509.18683                                                   |
| **代码**    | 待补充                                                                |
| **核心贡献**  | 局部深度质量感知 + Mamba高效融合                                               |

---

## 研究动机与背景

### RGB-D SOD的深度质量挑战

RGB-D显著目标检测中，深度信息的质量在不同区域差异巨大：

**深度质量问题1：边界不准确**
- 物体边界处深度往往不连续
- 深度传感器在边缘处的测量误差大
- 直接使用会导致显著性边界模糊

**深度质量问题2：平坦区域可靠**
- 物体内部、背景平坦区域深度稳定
- 这些区域的深度信息可信度高
- 应该充分利用

**深度质量问题3：噪声和空洞**
- 深度图常有噪声和空洞
- 尤其在复杂纹理区域
- 需要鲁棒处理

### 现有方法的局限

**统一融合策略的问题**：
- 对所有区域采用相同的融合权重
- 无法区分深度质量的好坏
- 低质量深度区域拖累整体性能

**深度质量评估的缺失**：
- 大多数方法假设深度信息完美
- 没有显式建模深度质量
- 无法自适应调整融合策略

### Mamba的机遇

Mamba架构以线性复杂度实现全局建模：
- 可以高效处理高分辨率特征
- 选择性扫描机制可以自适应关注重要区域
- 适合RGB-D融合这种需要精细空间处理的任务

### 核心问题

如何设计一个能够**感知深度质量**并**自适应调整融合策略**的方法，同时利用Mamba的高效性实现实时RGB-D SOD？

---

## 核心方法详解

### 一、深度质量评估模块

#### 核心思想

显式评估每个像素的深度质量，为后续融合提供指导：

```python
class DepthQualityEstimator(nn.Module):
    def __init__(self, channels):
        self.quality_net = nn.Sequential(
            # 提取深度特征
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            
            # 结合RGB信息评估质量
            nn.Conv2d(64 + channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Sigmoid()  # 输出质量分数 [0, 1]
        )
    
    def forward(self, depth, rgb_feat):
        # 提取深度特征
        depth_feat = self.depth_encoder(depth)
        
        # 结合RGB特征评估质量
        combined = torch.cat([depth_feat, rgb_feat], dim=1)
        quality_map = self.quality_net(combined)
        
        return quality_map
```

#### 质量评估指标

深度质量基于多个因素评估：

**1. 局部一致性**
- 深度值在局部窗口内的方差
- 方差大表示边界或不连续区域
- 方差小表示平坦可靠区域

**2. 边缘对齐度**
- 深度边缘与RGB边缘的对齐程度
- 对齐度高表示深度质量高
- 对齐度低表示深度可能不准确

**3. 纹理复杂度**
- RGB区域的纹理复杂度
- 复杂纹理区域深度往往不可靠
- 简单纹理区域深度更可信

**质量分数计算**：

$$
Q(x, y) = \sigma(w_1 \cdot C_{local} + w_2 \cdot A_{edge} + w_3 \cdot (1 - T_{complex}))
$$

其中 $\sigma$ 是sigmoid函数，$w_1, w_2, w_3$ 是可学习权重。

### 二、局部强调自适应融合

#### 核心思想

根据深度质量自适应调整RGB和深度的融合权重：

```python
class LocalEmphasisFusion(nn.Module):
    def __init__(self, channels):
        self.rgb_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.depth_conv = nn.Conv2d(channels, channels, 3, padding=1)
        
    def forward(self, rgb_feat, depth_feat, quality_map):
        # 根据质量图调整融合权重
        # 高质量区域：更多使用深度信息
        # 低质量区域：更多依赖RGB信息
        
        w_depth = quality_map  # 深度权重 = 质量分数
        w_rgb = 1 - quality_map  # RGB权重 = 1 - 质量分数
        
        # 自适应融合
        fused = w_rgb * self.rgb_conv(rgb_feat) + w_depth * self.depth_conv(depth_feat)
        
        return fused
```

#### 融合策略

**高质量深度区域（Q > 0.7）**：
- 深度权重高（0.7-1.0）
- 充分利用几何信息
- RGB提供纹理补充

**中等质量区域（0.3 < Q < 0.7）**：
- 平衡使用RGB和深度
- 根据质量动态调整权重
- 两者互补

**低质量深度区域（Q < 0.3）**：
- 深度权重低（0-0.3）
- 主要依赖RGB信息
- 深度仅作辅助

### 三、Mamba特征融合

#### 为什么选择Mamba？

**效率优势**：
- 线性复杂度 $O(N)$ vs Transformer的 $O(N^2)$
- 可以处理高分辨率特征
- 适合实时应用

**建模能力**：
- 全局感受野
- 选择性扫描机制
- 可以自适应关注重要区域

#### Mamba融合块

```python
class MambaFusionBlock(nn.Module):
    def __init__(self, channels):
        self.norm1 = LayerNorm(channels)
        self.mamba_rgb = MambaBlock(channels)
        self.mamba_depth = MambaBlock(channels)
        self.mamba_fused = MambaBlock(channels)
        
    def forward(self, rgb_feat, depth_feat, quality_map):
        # 分别处理RGB和深度
        rgb_enhanced = self.mamba_rgb(self.norm1(rgb_feat))
        depth_enhanced = self.mamba_depth(self.norm1(depth_feat))
        
        # 局部强调融合
        fused = local_emphasis_fusion(rgb_enhanced, depth_enhanced, quality_map)
        
        # Mamba细化融合特征
        fused_refined = self.mamba_fused(fused)
        
        return fused_refined
```

#### 选择性扫描的局部强调

Mamba的选择性扫描机制与局部强调策略结合：

```python
class SelectiveScanWithEmphasis(nn.Module):
    def forward(self, x, emphasis_map):
        # 标准选择性扫描
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1).permute(0, 2, 1)  # [B, HW, C]
        
        # 根据强调图调整选择参数
        # 高质量区域：更强的选择性
        # 低质量区域：更弱的选择性（更均匀）
        selectivity = self.compute_selectivity(x_flat, emphasis_map)
        
        # 执行选择性扫描
        y = self.selective_scan(x_flat, selectivity)
        
        y = y.permute(0, 2, 1).view(B, C, H, W)
        return y
```

### 四、多尺度局部强调

#### 金字塔结构

在不同尺度上进行局部强调：

```
Scale 1 (1/4):  高质量深度 → 强调几何结构
Scale 2 (1/8):  中等质量 → 平衡融合
Scale 3 (1/16): 低质量深度 → 强调RGB语义
Scale 4 (1/32): 全局上下文 → 统一处理
```

#### 跨尺度质量传播

高质量区域的信息向低质量区域传播：

```python
def cross_scale_quality_propagation(quality_maps):
    """
    从低分辨率向高分辨率传播质量信息
    """
    # 低分辨率的质量图更稳定
    # 用于指导高分辨率的融合
    
    refined_qualities = []
    for i, q_map in enumerate(quality_maps):
        if i == 0:
            refined_qualities.append(q_map)
        else:
            # 上采样低分辨率的质量图
            q_guidance = F.interpolate(
                refined_qualities[i-1], 
                size=q_map.shape[2:]
            )
            # 融合
            refined = 0.7 * q_map + 0.3 * q_guidance
            refined_qualities.append(refined)
    
    return refined_qualities
```

### 五、端到端训练

#### 损失函数

```python
def compute_loss(pred, gt, quality_map):
    # 基础分割损失
    seg_loss = F.binary_cross_entropy(pred, gt)
    
    # 边界损失（强调边界质量）
    pred_edge = laplacian_filter(pred)
    gt_edge = laplacian_filter(gt)
    edge_loss = F.mse_loss(pred_edge, gt_edge)
    
    # 质量评估损失（监督质量图学习）
    # 使用深度与GT的一致性作为质量监督信号
    pseudo_quality = compute_pseudo_quality(depth, gt)
    quality_loss = F.mse_loss(quality_map, pseudo_quality)
    
    total_loss = seg_loss + 0.5 * edge_loss + 0.1 * quality_loss
    return total_loss
```

#### 课程学习

训练初期：
- 主要学习质量评估
- 使用简单的融合策略

训练后期：
- 优化自适应融合
- 学习复杂的跨尺度交互

---

## 主要创新点

### 创新点1：深度质量感知

**核心价值**：
- 显式建模深度信息的质量分布
- 为自适应融合提供依据
- 避免了低质量深度的负面影响

**技术突破**：
- 多因素质量评估（一致性、边缘对齐、纹理复杂度）
- 端到端学习质量评估
- 质量图可视化符合直观认知

### 创新点2：局部强调自适应融合

**核心设计**：
- 根据深度质量动态调整融合权重
- 高质量区域充分利用深度
- 低质量区域主要依赖RGB

**优势**：
- 融合策略与深度质量匹配
- 提升了整体融合质量
- 增强了模型鲁棒性

### 创新点3：Mamba高效融合

**技术选择**：
- 利用Mamba的线性复杂度
- 选择性扫描机制与局部强调结合
- 实现高效的特征融合

**效果**：
- 推理速度优于Transformer方法
- 内存占用显著降低
- 保持全局建模能力

### 创新点4：多尺度局部强调

**核心思想**：
- 在不同尺度上进行局部强调
- 跨尺度质量传播
- 充分利用多尺度信息

**价值**：
- 捕获不同粒度的深度信息
- 提升多尺度目标检测能力
- 增强边界检测精度

---

## 关键实验结果

### 定量结果

**RGB-D SOD性能**：

| 数据集 | 方法 | S-measure | F-measure | MAE |
|--------|------|-----------|-----------|-----|
| NJU2K | LEAF-Mamba | **0.926** | **0.914** | **0.032** |
| NLPR | LEAF-Mamba | **0.941** | **0.929** | **0.023** |
| STERE | LEAF-Mamba | **0.923** | **0.910** | **0.037** |
| SIP | LEAF-Mamba | **0.898** | **0.885** | **0.048** |

**关键发现**：
1. 在所有RGB-D基准上达到SOTA性能
2. 在深度质量较差的场景（如SIP）提升尤为明显
3. 验证了深度质量感知的价值

### 效率对比

| 方法 | 参数量 | FLOPs | 推理速度 (FPS) | 内存占用 |
|------|--------|-------|---------------|----------|
| Transformer-RGBD | 48.5M | 85.2G | 11.8 | 4.5GB |
| CNN-RGBD | 35.2M | 45.6G | 28.5 | 2.1GB |
| **LEAF-Mamba** | **38.6M** | **32.4G** | **35.2** | **1.6GB** |

**优势**：
- 速度比Transformer快3倍
- 内存占用减少64%
- 参数量适中

### 深度质量可视化

**质量图可视化**：
- 物体边界区域质量分数低（符合预期）
- 平坦区域质量分数高
- 噪声区域质量分数低

**融合权重可视化**：
- 高质量区域深度权重高
- 低质量区域RGB权重高
- 过渡自然平滑

### 消融实验

**深度质量评估的作用**：
- 移除质量评估，使用统一融合：性能下降约2%
- 质量评估模块对边界检测提升明显
- 验证了质量感知的必要性

**Mamba vs Transformer**：
- 在相同参数量下，性能相当
- Mamba速度提升3倍
- 内存占用减少60%

**局部强调 vs 全局融合**：
- 局部强调策略性能提升约1.5%
- 尤其在边界区域提升明显
- 验证了局部化策略的价值

**多尺度的作用**：
- 单尺度：性能下降约1%
- 多尺度：最佳性能
- 验证了多尺度设计的必要性

---

## 对领域的贡献

### 1. 深度质量感知新视角

LEAF-Mamba提出了深度质量感知的融合策略：
- 显式建模深度质量
- 自适应调整融合策略
- 为RGB-D SOD提供了新思路

### 2. Mamba在RGB-D中的应用

证明了Mamba在RGB-D SOD中的有效性：
- 线性复杂度适合高分辨率处理
- 选择性扫描机制与局部强调结合
- 为高效RGB-D SOD提供了新选择

### 3. 局部强调策略

局部强调的自适应融合具有通用性：
- 可推广到其他质量不均衡的场景
- 局部化思想适用于多种任务
- 为多模态融合提供了新范式

### 4. 实用价值

为实际应用提供了高效方案：
- 实时推理能力
- 对深度质量差的场景鲁棒
- 适合部署到边缘设备

---

## 个人思考与启示

### 思考1：显式建模的重要性

LEAF-Mamba通过显式建模深度质量获得显著收益：
- 质量评估模块提供了可解释性
- 自适应融合基于明确的信号
- 性能提升验证了显式建模的价值

**启示**：在深度学习中，显式建模领域知识往往比隐式学习更有效。

### 思考2：局部 vs 全局的权衡

LEAF-Mamba在局部和全局之间找到了平衡：
- 局部强调处理深度质量差异
- Mamba提供全局上下文
- 两者结合效果最佳

**启示**：好的模型设计需要兼顾局部细节和全局上下文。

### 思考3：质量感知的普适性

深度质量感知的思想可以推广：
- 任何多模态融合都可以考虑模态质量
- 质量评估可以基于多种因素
- 自适应融合是通用策略

**启示**：质量感知是多模态学习的重要维度，值得在更多场景中探索。

### 思考4：效率与精度的平衡

LEAF-Mamba在效率和精度之间取得了良好平衡：
- 使用Mamba提升效率
- 局部强调保证精度
- 适合实际部署

**启示**：模型设计应考虑实际应用场景，在效率和精度之间做出合理权衡。

### 思考5：Mamba的潜力

LEAF-Mamba展示了Mamba在多模态任务中的潜力：
- 线性复杂度优势明显
- 选择性机制可以灵活应用
- 适合需要精细空间处理的任务

**启示**：Mamba不仅是Transformer的替代品，更提供了新的设计可能性。

---

## 总结

LEAF-Mamba通过深度质量感知和Mamba高效融合，为RGB-D SOD提供了优雅的解决方案：

1. **深度质量评估**：显式建模深度质量，为自适应融合提供依据
2. **局部强调自适应融合**：根据深度质量动态调整融合权重
3. **Mamba高效融合**：利用Mamba的线性复杂度实现实时推理
4. **多尺度局部强调**：在不同尺度上进行质量感知融合

这项工作不仅提供了SOTA性能，更重要的是开创了**深度质量感知的多模态融合**新方向，为RGB-D SOD的实际应用提供了高效可靠的解决方案。

---

*技术博客撰写时间：2026-05-22*
