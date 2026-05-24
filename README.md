# Awesome Modality-Missing Multi-Modal SOD (2023-2026) [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

> 收集近三年基于RGB-T/RGB-D的显著目标检测论文，特别关注模态缺失/不完整场景

## Table of Contents

- [Research Trends & Overview](#research-trends--overview)
- [Survey Papers](#survey-papers)
- [Modality-Missing Specific Methods](#modality-missing-specific-methods)
- [RGB-T SOD](#rgb-t-sod)
- [RGB-D SOD](#rgb-d-sod)
- [Unified Multi-Modal SOD](#unified-multi-modal-sod)
- [Transformer-based Methods](#transformer-based-methods)
- [Mamba/SSM-based Methods](#mambassm-based-methods)
- [Diffusion-based Methods](#diffusion-based-methods)
- [Lightweight/Efficient Methods](#lightweightefficient-methods)
- [Video SOD](#video-sod)
- [Cross-Domain Applications](#cross-domain-applications)
- [Related Cross-Domain Methods](#related-cross-domain-methods)
- [Datasets](#datasets)


---

## Research Trends & Overview

多模态显著目标检测(SOD)领域近年来呈现以下研究趋势：

1. **模态缺失鲁棒性**：从早期的模态对齐转向处理真实场景中的模态缺失/不完整问题
2. **统一框架**：单一模型处理RGB/RGB-D/RGB-T等多种输入配置
3. **Mamba/SSM架构**：2024-2025年兴起的状态空间模型替代Transformer
4. **扩散模型应用**：利用扩散先验进行特征补全和显著性生成
5. **训练自由方法**：无需重新训练的模态补全和适应技术
6. **轻量化设计**：面向边缘设备和实时应用的效率优化

---

## Survey Papers

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| RGB-T SOD Survey | 红外技术 2025 | 系统综述RGB-T显著目标检测发展历程、数据集、评价指标和未来方向 | - |
| Deep Learning SOD Review | ACM Computing Surveys 2025 | 全面回顾深度学习时代显著目标检测的技术演进，涵盖单模态与多模态方法 | - |

> **重点说明**：ACM Computing Surveys的综述提供了SOD领域最全面的技术分类和趋势分析，是入门该领域的必读文献。

---

## Modality-Missing Specific Methods

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| CMoE (Cascaded Mixture of Experts) | AAAI 2025 | 级联混合专家处理模态缺失 | - |
| CoLA (Conditional Dropout + Language-driven Quality Assessment) | ECCV 2024 / arXiv:2407.06780 | 条件Dropout+语言驱动质量评估 | - |
| DiMSOD (Diffusion Model for Multi-modal SOD) | AAAI 2025 | 扩散模型多模态SOD | - |
| SimpleDiffusion | AAAI 2025 | 轻量级扩散模型 | - |
| Knowledge Bridger | CVPR 2025 / arXiv:2502.19834 | 训练自由模态补全 | - |
| CMPTs (Cross-Modal Proxy Tokens) | TMLR 2025 / arXiv:2501.17823 | 跨模态代理令牌 | - |
| C-MAMs (Cross-Modal Association Models) | ACM TIST 2025 | 跨模态关联模型 | - |
| ADMC (Attention Diffusion Model Completion) | J.ACM 2025 / arXiv:2507.05624 | 注意力扩散模型特征补全 | - |
| RAGPT (Retrieval-Augmented Dynamic Prompting) | AAAI 2025 / arXiv:2501.01120 | 检索增强动态提示 | - |
| MCE (Modality Capability Enhancement) | Pattern Recognition 2025 / arXiv:2510.10534 | 模态能力增强 | - |
| GeomPrompt (Geometric Prompt Learning) | - | 几何提示学习处理深度缺失 | - |
| DPONet (Frequency Filtering Prompts) | - | 频率过滤提示医学分割 | - |

> **重点说明**：
> - **CMoE** 通过级联混合专家架构，针对不同模态缺失场景动态选择专家网络，实现鲁棒的模态补偿。
> - **Knowledge Bridger** 提出训练自由的模态补全方法，无需额外训练即可处理缺失模态，具有极高的实用价值。
> - **ADMC** 利用扩散模型的生成能力进行特征补全，在模态严重缺失时仍能生成高质量的显著性预测。

---

## RGB-T SOD

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| PCNet (Progressive Correlation Network) | AAAI 2025 / arXiv:2412.14576 | UVT20K数据集+渐进相关网络 | - |
| SACNet (Semantic-guided Asymmetric Correlation) | IEEE TMM 2024 / arXiv:2406.00917 | 语义引导非对称相关网络 | - |
| FRCPNet | Advanced Engineering Informatics 2025 | UAV未配准RGB-T SOD | - |
| TPS-SCL (Thin Plate Spline Semantic Correlation Learning) | AAAI 2026 / arXiv:2512.21856 | 薄板样条语义相关学习 | - |
| Samba | CVPR 2025 | Mamba统一SOD框架 | - |
| Mamba4SOD | IET CV 2025 | Mamba融合模块 | - |
| SAMSOD | arXiv:2510.03689 | SAM优化RGB-T SOD | - |
| FreqSal / DFENet | arXiv:2411.18409 | 傅里叶嵌入网络 | - |
| MSTNet (Modality-Specific and Shared Transformer) | IET CV 2024 | 模态特定与共享特征 | - |
| EGFF-Net (Edge-Guided Feature Fusion) | Frontiers Neurorobotics 2024 | 边缘引导特征融合 | - |
| TCAINet (Cross-modal Fusion Adaptive Decoding) | Scientific Reports 2025 | 跨模态融合自适应解码 | - |
| SalienTR | Expert Systems 2025 | 多模态Transformer | - |
| ESA-Net (Explicit Semantic Alignment) | Image and Vision Computing 2025 | 显式语义对齐 | - |
| RSONet | arXiv 2026 | 区域引导选择性优化 | - |
| CMIMRNet (Cross-Modal Information Mutual Reinforcement) | Entropy 2024 | 轻量级跨模态信息互增强 | - |
| Mirror Complementary Transformer | IET CV 2024 | 镜像互补结构 | - |

> **重点说明**：
> - **PCNet** 构建了目前最大的RGB-T SOD数据集UVT20K，并提出了渐进式相关学习框架。
> - **Samba** 将Mamba架构引入RGB-T SOD，在保持线性复杂度的同时实现了全局建模能力。
> - **SAMSOD** 利用SAM的强先验知识，通过提示优化实现RGB-T场景的显著目标检测。
> - **TPS-SCL** 使用薄板样条变换处理RGB-T图像对之间的空间不对齐问题。

---

## RGB-D SOD

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| LEAF-Mamba (Locally Emphasized Adaptive Fusion) | ACM MM 2025 / arXiv:2509.18683 | 局部强调自适应融合Mamba | - |
| SSNet (State Space Model + Saliency Prior) | arXiv:2503.02270 | 状态空间模型+显著性先验 | - |
| SATNet | arXiv:2505.04758 | 轻量级415 FPS | - |
| CIGNet (Cross-modal Interaction Global Perception) | PLoS One 2025 | 跨模态交互全局感知 | - |
| MARNet (Multi-Attention Refinement Network) | IET IP 2024 | 多注意力细化网络 | - |
| DPPNet (Depth Pixel-wise Potential Perception) | IEEE TMM 2025 | 深度逐像素潜力感知 | - |
| LCT (Lightweight Cross-modal Transformer) | CVIU 2024 | 轻量级跨模态Transformer | - |
| HCT (Hierarchical Cross-modal Transformer) | arXiv:2302.08052 | 分层跨模态Transformer | - |
| TANet (Transformer Asymmetric Network) | - | Transformer非对称网络 | - |
| STENet (Superpixel Token Enhancement) | IEEE TMM 2026 | 超像素令牌增强 | - |
| SwinNet | Sensors 2023 | Swin Transformer边缘引导 | - |
| SwinSOD | Image and Vision Computing 2024 | - | - |
| GMFNet (Global-Local Multi-scale Fusion) | CVM 2026 | 全局-局部多尺度融合 | - |
| Disentangled Cross-Modal Transformer | IEEE TIP 2024 | 解耦跨模态Transformer | - |

> **重点说明**：
> - **LEAF-Mamba** 将Mamba架构与RGB-D SOD结合，通过局部强调机制增强深度信息的利用效率。
> - **SATNet** 实现了415 FPS的实时检测速度，是RGB-D SOD领域最快的轻量级方法之一。
> - **DPPNet** 提出逐像素深度潜力感知，针对不同深度区域采用差异化的特征处理策略。
> - **Disentangled Cross-Modal Transformer** 通过解耦模态特定和模态共享表示，提升了跨模态融合的质量。

---

## Unified Multi-Modal SOD

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| AiOSOD (All-in-One SOD) | arXiv:2311.14746 | 统一RGB/RGB-D/RGB-T | - |
| VSCode | CVPR 2024 | 通用SOD/COD提示学习 | - |
| FOCUS | AAAI 2025 / arXiv:2501.05238 | 统一前景分割 | - |
| DSU-Net (DINOv2-guided SAM2) | arXiv:2503.21187 | DINOv2引导SAM2 | - |
| RAG-SEG | arXiv:2508.15313 | 训练自由COD/SOD | - |

> **重点说明**：
> - **AiOSOD** 是第一个真正统一处理RGB/RGB-D/RGB-T三种模态配置的SOD框架，实现了"一个模型处理所有模态"。
> - **VSCode** 将视觉提示学习引入SOD/COD任务，通过可学习的提示适应不同模态输入。
> - **FOCUS** 统一了显著目标检测和协同显著性检测等多个前景分割任务。
> - **DSU-Net** 结合DINOv2的特征提取能力和SAM2的分割能力，构建强大的统一分割框架。

---

## Transformer-based Methods

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| HCT (Hierarchical Cross-modal Transformer) | arXiv:2302.08052 | 分层跨模态Transformer | - |
| LCT (Lightweight Cross-modal Transformer) | CVIU 2024 | 轻量级跨模态Transformer | - |
| SalienTR | Expert Systems 2025 | 多模态Transformer | - |
| Disentangled Cross-Modal Transformer | IEEE TIP 2024 | 解耦跨模态Transformer | - |
| Mirror Complementary Transformer | IET CV 2024 | 镜像互补结构 | - |
| MSTNet | IET CV 2024 | 模态特定与共享Transformer | - |

> **重点说明**：
> - **HCT** 构建了分层跨模态Transformer架构，在不同尺度上进行RGB和深度/热红外特征的交互融合。
> - **Disentangled Cross-Modal Transformer** 通过显式解耦模态特定和模态共享组件，提升了特征表示的清晰度。

---

## Mamba/SSM-based Methods

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| Samba | CVPR 2025 | Mamba统一SOD框架 | - |
| Mamba4SOD | IET CV 2025 | Mamba融合模块 | - |
| LEAF-Mamba | ACM MM 2025 / arXiv:2509.18683 | 局部强调自适应融合Mamba | - |
| SSNet | arXiv:2503.02270 | 状态空间模型+显著性先验 | - |

> **重点说明**：
> - **Samba** 开创了Mamba架构在多模态SOD中的应用，以线性复杂度实现全局感受野。
> - **LEAF-Mamba** 针对RGB-D场景设计了局部强调机制，结合Mamba的长程建模能力实现高效融合。
> - **SSNet** 将显著性先验知识融入状态空间模型，引导特征选择过程。

---

## Diffusion-based Methods

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| DiMSOD | AAAI 2025 | 扩散模型多模态SOD | - |
| SimpleDiffusion | AAAI 2025 | 轻量级扩散模型 | - |
| ADMC | J.ACM 2025 / arXiv:2507.05624 | 注意力扩散模型特征补全 | - |

> **重点说明**：
> - **DiMSOD** 首次将扩散模型引入多模态SOD，利用扩散过程的迭代细化特性提升显著性图质量。
> - **SimpleDiffusion** 针对扩散模型的计算开销问题，设计了轻量级架构实现高效推理。
> - **ADMC** 利用扩散模型进行特征层面的补全，在模态缺失场景下生成完整的特征表示。

---

## Lightweight/Efficient Methods

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| SATNet | arXiv:2505.04758 | 轻量级415 FPS | - |
| LCT | CVIU 2024 | 轻量级跨模态Transformer | - |
| CMIMRNet | Entropy 2024 | 轻量级跨模态信息互增强 | - |
| SimpleDiffusion | AAAI 2025 | 轻量级扩散模型 | - |

> **重点说明**：
> - **SATNet** 在保持较高精度的同时实现了415 FPS的推理速度，适合实时应用场景。
> - **CMIMRNet** 通过信息互增强机制，在轻量级架构下实现了有效的跨模态特征融合。

---

## Video SOD

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| DVSOD | NeurIPS 2023 | RGB-D视频SOD数据集 | - |
| Betrayed by Attention | ECCV 2024 / arXiv:2311.17893 | 自监督VOS | - |
| MoSiC (Motion Trajectory Dense Learning) | ICCV 2025 / arXiv:2506.08694 | 运动轨迹密集学习 | - |

> **重点说明**：
> - **DVSOD** 构建了首个大规模RGB-D视频显著目标检测数据集，填补了该领域的空白。
> - **MoSiC** 通过密集运动轨迹学习，有效建模视频序列中的时序一致性和运动线索。

---

## Cross-Domain Applications

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| CAGE | arXiv:2410.14974 | 机器人操作 | - |
| X-Distill | arXiv:2601.11269 | 跨架构视觉蒸馏 | - |
| Aff-Grasp | arXiv:2408.10123 | 自我中心视频抓取 | - |

> **重点说明**：
> - **CAGE** 将显著目标检测应用于机器人操作场景，实现目标感知的抓取规划。
> - **Aff-Grasp** 结合显著性检测和 affordance 学习，从自我中心视频中预测可抓取区域。

---

## Related Cross-Domain Methods

| 论文 | 会议/期刊 | 核心贡献 | 代码 |
|------|----------|---------|------|
| Deep Multimodal Learning with Missing Modality Survey | TMLR 2026 | 深度多模态缺失学习综述 | - |
| Incomplete Multimodal Learning Survey | TSSC 2025 | 不完全多模态学习综述 | - |
| Modality-missing RGBT Tracking | arXiv:2312.16244 | 模态缺失RGB-T跟踪 | - |
| MAP for RGBT Tracking | JKSU 2025 | RGB-T跟踪的多模态适应 | - |
| CMAF-Net for Brain Tumor Segmentation | QIMS 2024 | 脑肿瘤分割跨模态注意力 | - |
| F3-Net for Medical Segmentation | arXiv:2507.08460 | 医学分割特征融合 | - |
| PCD (Prompt-guided Consistency Distillation) | NeurIPS 2024 | 模态缺失鲁棒性 | - |
| Feature Disentanglement Distillation | arXiv:2511.19887 | 特征解耦蒸馏 | - |
| SyP (Synergistic Prompting) for Missing Modalities | ICCV 2025 | 协同提示缺失模态 | - |

> **重点说明**：
> - **Deep Multimodal Learning with Missing Modality Survey** 系统综述了多模态学习中缺失模态问题的解决方案。
> - **PCD** 通过提示引导的一致性蒸馏，提升模型在模态缺失情况下的鲁棒性。
> - **SyP** 提出协同提示机制，在缺失模态时通过提示工程实现有效的特征补偿。

---

## Datasets

| 数据集 | 年份 | 模态 | 规模 | 特点 |
|--------|------|------|------|------|
| UVT20K | 2025 | RGB-T | 20,000 | 目前最大RGB-T SOD数据集 |
| DVSOD | 2023 | RGB-D Video | - | 首个RGB-D视频SOD数据集 |
| VT5000 | 2021 | RGB-T | 5,000 | 经典RGB-T SOD基准 |
| VT1000 | 2021 | RGB-T | 1,000 | VT5000子集 |
| VT821 | 2019 | RGB-T | 821 | 早期RGB-T数据集 |
| NJU2K | 2014 | RGB-D | 1,985 | 经典RGB-D SOD数据集 |
| NLPR | 2014 | RGB-D | 1,000 | 室内场景为主 |
| STERE | 2014 | RGB-D | 1,000 | 立体图像对 |
| RGBD135 | 2014 | RGB-D | 135 | 小规模基准 |
| LFSD | 2014 | RGB-D | 100 | 光场图像 |

> **重点说明**：
> - **UVT20K** 是目前规模最大的RGB-T SOD数据集，涵盖了多样化的场景和光照条件。
> - **DVSOD** 填补了RGB-D视频SOD数据集的空白，支持时序一致性研究。

---

## Contributing

欢迎提交Pull Request补充最新论文！请按以下格式提交：

```markdown
| 论文标题 | 会议/期刊 / arXiv:ID | 核心贡献(1-2句中文) | [Code](链接) |
```

## License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/)

---

*Last Updated: 2026-05-21*
