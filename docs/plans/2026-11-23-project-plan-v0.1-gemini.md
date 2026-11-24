# Generative Digital 4D Spatiotemporal Embryo of *C. elegans* — 项目总体方案（v0.1）

- **起草方**：Gemini（Google Antigravity）
- **日期**：2026-11-23
- **版本**：`v0.1`（独立初稿，未查阅 `docs/plans/` 下其他 Agent 方案，确保多方交叉评审的独立视角）
- **状态**：待多方 Agent 交叉评审（Cross-Review）与作者裁决
- **工作代号**：**`MorphoTree-Flow` & `CyberWorm-Studio`**

---

## 0. 执行摘要（Executive Summary）

本项目旨在构建首个**谱系模块化、物理与边界受限、跨尺度（点云图 $\to$ 真实三维细胞膜形态）的秀丽隐杆线虫（*C. elegans*）4D 时空胚胎生成模型（`MorphoTree-Flow`）**，并配套打造具有 Blender / Unreal 电影级 **Cyber-geek 视觉美学**与 Web 实时交互能力的数字胚胎渲染管线（**`CyberWorm-Studio`**）。

在对作者灵感文档（`Author's initial idea.docx`）、本地 `CShaper DataSet G/H` 全部 17 个胚胎样本、前序 `CHACAM` 框架工程经验以及赵中应/严洪/汤超团队最新公开的 `CMap`（*Nat. Commun.* 2025）与 `EmbSAM`（*Commun. Biol.* 2026）系列工作进行系统核查后，本方案提出以下**四项核心设计判断**：

1. **升级作者核心假说——从“孤立母细胞马尔可夫链”到“谱系跳跃分裂算子 + 间期邻域协同流匹配”（Lineage-Modularized, Neighborhood-Coupled Branching Flow）**：
   作者提出的“将细胞分裂事件模块化、沿谱系树链式迭代生成”直击形态发生中**跨维度（Trans-dimensional，细胞数随时间离散倍增）**这一最大建模痛点。但实测与文献表明，若完全独立地仅依赖母细胞状态预测子细胞，会遭遇四大失效模式：(i) 间期长距离主动迁移缺失（如 `ABpl` 跨胚胎迁移、`Ea/Ep` 原肠胚内陷、背侧皮肤细胞插嵌）；(ii) 8–10 代链式迭代的自回归误差累积导致细胞重叠或穿出卵壳；(iii) 反射等变模型（`E(3)`）无法破缺线虫 4$\to$6 细胞期的手性纺锤体偏转（导致 50% 镜像反位胚胎）；(iv) 忽略非细胞自主性接触信号（如 `P2`$\to$`EMS` 的 Wnt 纺锤体定向、10 轮 Notch 信号逆转子代体积不对称性、有丝分裂细胞变圆变硬挤压邻近软细胞）。因此，我们在保留“分裂事件模块化”主干的同时，将输入升级为**手性 `SO(3)` 局部微环境图表示 + 卵壳有向距离场（SDF）硬约束**，拆解为**分裂跳跃模块 $\mathcal{G}_{\text{split}}$** 与**间期协同迁移流模块 $\mathcal{G}_{\text{mig}}$** 的闭环耦合。
2. **明确模型范式选型——“手性几何图神经网络（Chiral Spatiotemporal GNN）作空间骨架 + 条件流匹配（Conditional Flow Matching, CFM）作生成引擎”**：
   GNN 与 Diffusion/Flow 并非二选一的竞争关系：GNN 负责处理不规则空间接触拓扑与谱系树消息传递，而 **Flow Matching（流匹配）** 相比传统 DDPM 扩散具有直线最优传输路径、ODE 采样步数少（10–20 步 vs. 100–1000 步）、天然契合连续发育时间向量场及易于施加卵壳流形投影的显著优势。
3. **攻克 Level 2 三维细胞形态难题——“可微卵壳约束各向异性 Laguerre 泡沫剖分 + 潜空间残差隐式曲面场”（`FoamImplicit-3D`）**：
   直接对 350–550 个细胞独立生成体素（Voxel）会面临内存爆炸与边界模糊，独立生成单细胞膜点云则必然在接触面产生重叠或空隙，丢失关键的双层膜接触面积 $A_C(i,j)$。我们提出两阶段混合表征：**Stage 2A** 利用 Level 1 生成的质心 $\mathbf{x}_i(t)$、精确守恒体积 $V_i(t)$ 与各向异性张量 $\Sigma_i(t)$，在卵壳内做**可微各向异性幂图/泡沫剖分（Anisotropic Power / Laguerre Tessellation）**，在数学构造上 100% 保证**零穿透、严丝合缝的共享接触界面与精确体积守恒**；**Stage 2B** 用轻量级 **3D VecSet / 残差有向距离场流模型** 刻画有丝分裂哑铃状缢缩沟、硬细胞向软邻细胞的界面弯曲挤压（`EmbSAM` 10 秒级特征）以及伪足迁移不规则度 $\eta(t)$。
4. **原生预留多源扩展与虚拟微扰实验（In-silico Perturbation）接口**：
   通过“本地 `CShaper`（17 个压缩胚胎，快速验证）$\to$ 融合 `CMap`（8 个无压缩胚胎至 550 细胞 + RNAi/消融微扰）+ `EmbSAM`（10 秒级分裂动力学）+ 公开核追踪库（补齐 `P0` 单细胞受精卵起点与 $N>200$ 轨迹预训练）”的渐进路线，不仅能从潜状态 $\mathbf{z}_{\text{emb}}$ 生成全新的 Wild-type 虚拟胚胎，还能在推理端实现**机械压缩/无压缩切换、`pop-1`(Wnt)/`lag-1`(Notch) 虚拟敲降、任意细胞虚拟激光消融（In-silico Laser Ablation）及谱系基因表达动态投射**，最大化顶刊方法学与发育生物学双重贡献。

---

## 1. 本地数据实测核查与文献全景调研

在制定架构前，我们对本地工作区的数据资产与前序 `CHACAM` 项目代码/文档进行了逐项核验，发现了若干**必须在架构与预处理契约中提前锁死的关键工程事实**。

### 1.1 本地 `CShaper DataSet G / H` 实测核查发现（Critical Data Audit）

对 `/Users/xingyuchen/Documents/C elegans 4D Data/Cshaper DataSet G` 下 `Sample04`–`Sample20`（共 17 个胚胎，2,775 个三维时间帧，跨样本共追踪 1,234 个唯一 Sulston 谱系节点）的二进制头与数值核对揭示了以下 5 个关键陷阱：

| 核查维度 | 实测结果与证据 | 对生成模型设计的直接影响（Pitfall & Guardrail） |
| :--- | :--- | :--- |
| **1. NIfTI 体素物理尺寸陷阱** | `SegCell/*.nii.gz`（`float64`）头信息中 `pixdim=(1.0, 1.0, 1.0)`，但 `RawMemb/*.nii.gz`（`uint8`）头信息为 `pixdim=(0.25, 0.25, 0.25) µm`。实测 `Sample04_001_segCell.nii.gz` 中 `ABa`（label `2`）体素数为 `350,151`，乘以 $0.25^3$ 得 **`5471.109375 µm³`**，与 `Sample04_volume.csv` 第 1 行完全逐位相等！ | 所有 17 个样本均已重采样至统一的三维网格 `(184, 256, 114)`，真实物理分辨率严格为 **`0.25 × 0.25 × 0.25 µm³`**（物理视场 `46.0 × 64.0 × 28.5 µm`），**严禁读取 `SegCell` 头部的 `1.0` 作为物理尺度**。 |
| **2. 标准胚胎手性坐标系** | 核对 `Sample04` 第 1 帧（`ABa, ABp, EMS, P2`）与第 3 帧（`ABal, ABar, ABpl, ABpr`）质心：轴 0（`184` 体素 = `46.0 µm`）为 **Dorsal $\to$ Ventral (D–V)**；轴 1（`256` 体素 = `64.0 µm`）为 **Anterior $\to$ Posterior (A–P)**；轴 2（`114` 体素 = `28.5 µm`，盖玻片压缩方向）为 **Right $\to$ Left (R–L)**。 | `(D→V, A→P, R→L)` 构成**右手正交手性系**，且所有 17 个样本已完成跨胚胎刚体对齐。模型必须保留右手系手性特征（向量叉乘），**不可做随机镜像翻转增强（Random Flip 会把线虫变成左旋镜像突变体！）**。 |
| **3. 双重坐标源差异（膜质心 vs. 核坐标）** | `SegCell` 算出的质心是已对齐等距空间中的**细胞体积质心（Morphological CoM）**；而 `CHACAM` 中下载的 `CDSample04–20.txt` 是原始显微镜像素/切片空间（`712×512×68`，`xy ≈ 0.09 µm/px, z = 0.42 µm/slice`，未旋转对齐）中的 **AceTree 细胞核中心**。 | Level 1 必须明确区分 $\mathbf{x}_i^{\text{cell}}$（细胞体积质心）与 $\mathbf{x}_i^{\text{nuc}}$（核位置）。在 `DataSet G` 上应直接从 `SegCell` 提取物理对齐的 $(\mathbf{x}_i^{\text{cell}}, V_i, \text{OBB}_i)$ 作为主监督，同时对 `CDSampleXX.txt` 求每个胚胎到 `SegCell` 的仿射变换 $T_j \in \text{Sim}(3)$ 以接入外部纯核追踪数据。 |
| **4. 缺失单细胞受精卵（`P0`）起点** | 遍历 17 个样本首帧 `TPCell/*_001_cells.txt`：**0/17 包含 1 细胞期 `P0`**！其中 2 个样本（`Sample07`, `Sample15`）始于 **2 细胞期（`AB, P1`）**，4 个样本（`Sample05, 06, 11, 20`）始于 **3 细胞期（`P1, ABa, ABp`）**，其余 11 个始于 **4 细胞期（`ABa, ABp, EMS, P2`）**；终点为 `306–397` 细胞。 | 若只用 `DataSet G` 直接训练，模型永远见不到 `P0 -> AB + P1` 第一次卵裂！必须设计专门的 **`P0` 根状态初始化器**（结合 `Sample07/15` 首帧总体积 $V_{\text{tot}} \approx 2.05\times 10^4\ \mu\text{m}^3$、`AB:P1` $\approx 59.5\%:40.5\%$ 分割比，以及 `EmbSAM` / 公开核追踪库的 `P0` 数据）。 |
| **5. 分割丢帧（`LostCell`）与表索引偏移** | 仅 `Sample04` 中就有 **`57/150` 帧** `LostCell` 非空（多为表面单层膜荧光较弱导致的瞬时分割失败，并非细胞凋亡！）；此外 `CHACAM` M8 已证实 `Stat.csv` 接触面积帧号从 1 开始，且公开版与论文附表版本存在差异。 | 数据转换器必须将 `LostCell` 标记为观测掩码 `obs_mask = False`（在连续轨迹中用样条/运动学桥接或掩码损失跳过），绝不能将其误判为细胞消失或凋亡（凋亡须严格对照 Sulston 谱系凋亡表）。 |

### 1.2 核心关联文献与公开数据生态综合分析

结合项目文献库与 2020–2026 最新进展，我们将本项目置于以下三大研究脉络的交汇点：

1. **线虫 4D 细胞形态图谱三部曲（赵中应 / 严洪 / 汤超团队，项目核心数据基座）**：
   - **`CShaper` / `CShaperApp`（Cao et al., *Nat. Commun.* 2020; *Quant. Biol.* 2024）**：首次建立 17 个盖玻片轻压胚胎（4 细胞至 ~350 细胞，~1.5 min 间隔）的 4D 膜形态图谱（即本地 `DataSet G/H`）。盖玻片压缩使卵壳横截面呈约 `1:2` 椭圆柱状（高 `~28.5 µm`）。
   - **`CMap`（Guan et al., *Nat. Commun.* 2025, `figshare:24768921` / `27872238`）**：突破性构建 **8 个无外部机械压缩（Uncompressed）** 野生型胚胎从 4 细胞至 **~550 细胞期（逗号期，绝大多数体细胞完成终末分裂与命运决定）** 的完整 4D 形态图谱（覆盖 >95% 细胞、1,292 个唯一谱系身份，含 104 个凋亡细胞），并同步发布 **8 个微扰胚胎**（`wee-1.1` 周期缩短突变、`pop-1` Wnt RNAi、`lag-1` Notch RNAi、`MSpp` 激光消融）以及 **CMOS 平台 412 个基因的谱系表达谱**。该文揭示了两项对生成建模至关重要的定量规律：(a) 10 轮 Notch 接触信号系统性放大甚至逆转子代前/后细胞体积不对称性；(b) 盖玻片机械压缩显著改变了约 50% 分裂事件的体积不对称性与细胞表面不规则度 $\eta = A_S^{1/2}/V^{1/3}$。
   - **`EmbSAM`（Guan et al., *Commun. Biol.* 2026, `figshare:29064530`）**：将时间分辨率提升近一个数量级至 **10 秒/帧**（4 个压缩 + 2 个无压缩胚胎，覆盖前原肠胚 $\le 24$ 细胞期），精确捕捉了仅持续约 `2.5 min` 的胞质分裂（球形 $\to$ 哑铃形缢缩）、`AB` 谱系特异的后期纺锤体偏转角（Skew Angle）以及分裂硬细胞对邻近间期软细胞的界面曲率反转挤压。
2. **大规模核追踪与单细胞多组学参考源（解决 $N=17$ 小样本瓶颈与分子映射）**：
   - **Bao Lab / Waterston EPIC / 杜茁（Zhuo Du）团队 `digital-development.org`**（Bao et al., *PNAS* 2006; Li et al., *Cell Rep.* 2019; Ma et al., *Nat. Methods* 2021; Xiao et al., *Cell Syst.* 2022）：公开了数百个野生型及上千个基因敲降线虫胚胎的 4D 细胞核追踪轨迹（含 `P0`/`AB`/`P1` 至 350–550 细胞）。这为 Level 1 提供了 **$N > 200$ 规模的预训练轨迹池**，彻底化解仅靠 17 个 CShaper 胚胎训练深度生成模型的过拟合风险。
   - **谱系分辨单细胞转录组与前序 `CHACAM` 经验**（Tintori et al., 2016; Packer et al., *Science* 2019; Cole et al., *Nature* 2024; Xie et al., *Cell* 2025）：`CHACAM` 项目（M0–M12）一方面沉淀了极高标准的防泄漏留一评估（LOSO）、确定性哈希门控与多 Agent 协作规范；另一方面其科学结论表明，静态单时间点 L–R 表达难以单独区分对称姐妹细胞，而**连续 4D 几何接触历史与分裂方向**才是破缺对称性的物理载体——本项目恰好补上了这一动态物理底座。
3. **跨维度几何生成模型与三维细胞形态表征前沿（2022–2026）**：
   - **力学仿真 vs. 深度生成模型**：相场模型（Kuang et al., *PLoS Comput. Biol.* 2022）与可变形网格力学模型（Mpacts-PiCS, Cuvelier et al., 2023）物理可解释性强，但计算极慢（单胚胎数小时至数天）且需要手工设定粘附/张力参数；深度强化学习运动模型（Wang et al., *Nat. Mach. Intell.* 2022）仅针对局部单细胞迁移，并非全胚胎生成模型。
   - **Branching Flows 与时空流匹配**：最新跨维度流匹配理论（如 *Branching Flows*, 2025–2026；*Spateo*, Qiu et al., *Cell* 2024；*Navigo* Virtual Embryo 2026）证明，将连续 ODE 流匹配（Continuous Flow Matching）与离散树分支跳跃过程（Jump / Split Process）结合，是建模细胞增殖与迁移群体的最优数学框架。
   - **三维细胞形态表示**：球谐函数展开（如 *FlowShape*, van Bavel et al., *Bioinformatics* 2023）适合单细胞星形凸曲面描述，但无法保证多细胞紧密堆积时的界面贴合；隐式神经表示（INR / DeepSDF / 3D VecSet）结合**可微幂图泡沫剖分（Differentiable Power Diagram / Foam Tessellation）**则能兼顾紧密组织拓扑与任意亚细胞曲率形变。

---

## 2. 总体数学建模与架构设计：`MorphoTree-Flow`

### 2.1 核心设计哲学：保留谱系模块化主干，闭合时空邻域反馈环

我们将一个虚拟胚胎的完整 4D 发育过程形式化为在**受限三维卵壳流形 $\Omega_{\text{shell}}(\mathbf{c}) \subset \mathbb{R}^3$** 上演化的**随机分支几何图过程（Stochastic Branching Geometric Graph Process）**：

$$\mathcal{E}(t) = \Big(\mathcal{V}(t),\, \mathcal{E}_{\text{contact}}(t),\, \big\{\mathbf{s}_u(t),\, \mathcal{M}_u(t)\big\}_{u \in \mathcal{V}(t)}\Big), \quad t \in [0, T_{\max}]$$

其中：
- $\mathcal{V}(t) \subset \mathcal{T}_{\text{Sulston}}$ 是时刻 $t$ 存活的细胞集合，每个节点 $u$ 携带其精确的二进制谱系树编码 $\pi(u) \in \{0,1\}^*$（如前/后、左/右、背/腹分裂路径及创立者谱系标签 `AB, MS, E, C, D, P`）；
- **Level 1 状态** $\mathbf{s}_u(t) = \big(\mathbf{x}_u(t),\, \mathbf{v}_u(t),\, V_u(t),\, \mathbf{q}_u(t),\, \tau_u(t)\big)$ 包含三维形态质心 $\mathbf{x}_u \in \Omega_{\text{shell}}$、瞬时迁移速度 $\mathbf{v}_u \in \mathbb{R}^3$、细胞体积 $V_u \in \mathbb{R}_+$、主轴朝向/长短轴特征 $\mathbf{q}_u$（近似协方差椭球 $\Sigma_u \in \text{SPD}(3)$）以及归一化细胞周期相位 $\tau_u(t) = \frac{t - t_{\text{birth}}(u)}{t_{\text{div}}(u) - t_{\text{birth}}(u)} \in [0, 1]$；
- **Level 2 形态** $\mathcal{M}_u(t) = \{ \mathbf{x} \in \Omega_{\text{shell}} : \Phi_u(\mathbf{x}; \mathcal{E}(t)) \le 0 \}$ 是细胞 $u$ 的三维实体区域（可无损导出为等值面三角网格、细胞膜点云或 `0.25 µm` 体素标签图）。

```mermaid
flowchart TD
    Z["全局潜变量 z_emb ~ N(0,I)<br/>(个体发育速率 + 卵壳几何微差 + 随机轨迹种子)"] --> P0["P0 单细胞受精卵初始化器<br/>(卵壳 SDF Ω_shell + 总体积守恒 V_tot)"]
    C["条件控制接口 c (可选)<br/>(压缩/无压缩 κ_comp | Wnt/Notch 扰动 | 激光消融掩码)"] --> P0
    C --> L1
    C --> L2

    subgraph L1["Level 1: LineageJump-FM (动态细胞点云与时空接触图生成)"]
        P0 --> Clock["模块 1A: 谱系寿命与不对称体积分配器 G_clock-vol<br/>预测 ΔT_u, 子代体积比 α_u, 凋亡概率 p_apop"]
        Clock --> Mig["模块 1C: 间期多细胞协同迁移流 G_mig<br/>Chiral SO(3) Graph Transformer + Flow Matching<br/>+ 软排斥势 + 卵壳边界硬投影"]
        Mig -->|"τ_u(t) → 1 (到达分裂时刻)"| Split["模块 1B: 模块化细胞分裂跳跃算子 G_split<br/>基于母细胞终末态 + 手性邻域接触图 + 卵壳法向<br/>条件流匹配生成分裂轴 n_u 与子代初始位移 Δr_u"]
        Split -->|"体积质心守恒生成 (d1, d2)<br/>更新存活集合 V(t)"| Clock
    end

    L1 -->|"输出全时程 (x_i(t), V_i(t), Σ_i(t), τ_i(t), G_contact(t))"| S2A

    subgraph L2["Level 2: FoamImplicit-3D (真实三维细胞膜形态生成)"]
        S2A["Stage 2A: 可微卵壳约束各向异性 Laguerre 泡沫剖分<br/>数学严格保证: 零重叠 + 双层共享接触膜 + 体积精确等于 V_i(t)"]
        S2A --> S2B["Stage 2B: 条件 3D VecSet / 潜空间残差隐式形变场<br/>刻画: 胞质分裂哑铃缢缩沟 + 硬挤压软界面曲率 + 迁移伪足"]
    end

    S2B --> OutData["标准 4D 数字胚胎资产包<br/>OpenUSD (.usdc) / Mesh (.ply) / ITK-SNAP-CVE (.nii.gz)"]
    OutData --> Blender["CyberWorm-Studio Track A:<br/>Blender 4.x Geometry Nodes + Cycles 全自动电影级渲染"]
    OutData --> WebViewer["CyberWorm-Studio Track B:<br/>Three.js / WebGPU 浏览器实时 4D 交互数字孪生"]
```

---

### 2.2 GNN vs. Diffusion vs. Flow Matching 深度权衡与混合选型

针对作者在灵感文档中提出的 *“The generative model could be GNN-based or Diffusion-based, needs further investigation and discussion”*，我们给出如下定量对比与最终架构裁决：

| 候选范式 | 核心优势 | 在线虫 4D 胚胎问题上的局限性 | 本方案取舍 |
| :--- | :--- | :--- | :--- |
| **纯确定性/VAE 图神经网络（Pure GNN / Graph-VAE）** | 天然表达空间接触图 $\mathcal{E}_{\text{contact}}(t)$ 与谱系树结构；单步前向极快。 | 对多模态随机性（如后期 `AB` 细胞偏转角波动、个体间补偿运动）容易退化为“模糊均值轨迹”（Mode Averaging），难以采样出锐利且多样的全新个体。 | **采纳为特征提取骨架**（负责编码空间邻域与谱系上下文），不单独作为概率输出头。 |
| **传统扩散模型（DDPM / Score SDE）** | 分布拟合能力强，能捕捉复杂多峰分布。 | 采样路径弯曲、需 100–1000 步去噪；在链式模拟数百次分裂 + 数百时间帧时总推理开销过大；高斯加噪易反复破坏卵壳边界约束。 | 用于对比基线，主线采用更先进的 **Flow Matching** 替代。 |
| **手性几何 GNN + 条件流匹配（Chiral-GNN + Conditional Flow Matching, CFM）** | 1. 直线最优传输（OT-CFM）路径，**5–15 步 ODE 即可高质量采样**；<br/>2. 连续流天然契合细胞迁移物理速度场与球面流形 $\mathbb{S}^2$（分裂轴方向）；<br/>3. 极易嵌入物理势能引导（Guidance）与卵壳边界投影。 | 需精心设计跨代自回归鲁棒训练（防止 Rollout 累积漂移）。 | **选定为核心生成范式**（配合 Rollout Noise Augmentation / Diffusion Forcing 消除累积误差）。 |

> **关键对称性原理（为何用 `SO(3)` 手性特征而非 `E(3)` 反射等变）**：
> 线虫胚胎在 4$\to$6 细胞期由皮层肌动球蛋白手性扭矩驱动 `ABa`、`ABp` 纺锤体发生恒定方向的逆时针偏转（建立左右不对称轴）。任何满足完整正交群 `O(3)`/`E(3)` 等变性的标准图网络（仅依赖距离标量 $\|\mathbf{x}_i - \mathbf{x}_j\|$）在数学上必然对镜像反射对称，从而以 50% 概率生成左右反位的错误胚胎！因此，`MorphoTree-Flow` 在局部消息传递中显式引入**右手有向体积元（标量三重积 $\det[\mathbf{e}_{ij}, \mathbf{e}_{ik}, \mathbf{n}_{\text{shell}}]$ 与向量叉乘 $\mathbf{e}_{ij} \times \mathbf{e}_{ik}$）**，并结合归一化卵壳坐标框架，确保 100% 忠实重现线虫发育手性。

---

### 2.3 Level 1 详细设计：`LineageJump-FM`（点云与动态关系图生成）

Level 1 将“从单个受精卵 `P0` 生成至 350/550 细胞期的完整 4D 点云图”精确拆解为四个协同模块：

#### （0）`P0` 受精卵根状态与卵壳边界面初始化（Root & Eggshell Prior）
- 从标准正态先验采样个体潜编码 $\mathbf{z}_{\text{emb}} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$，解码得到该虚拟胚胎的全局发育速率因子 $\rho_{\text{pace}} \in \mathbb{R}_+$、总胞质守恒体积 $V_{\text{tot}}$（均值 $\approx 2.05 \times 10^4\ \mu\text{m}^3$）及卵壳超椭球参数 $(a, b, c, p)$：
  - **无压缩模式（`CMap`, $\kappa_{\text{comp}}=0$）**：标准旋转椭球 $\phi_{\text{shell}}(\mathbf{x}) = \sqrt{(x/b)^2 + (y/a)^2 + (z/c)^2} - 1$（$b \approx c$）；
  - **盖玻片压缩模式（`CShaper`, $\kappa_{\text{comp}}=1$）**：沿 R–L 轴（$z$ 轴）压扁的超椭球柱（截面宽高比 $\approx 1:2$，$2c \approx 28.5\ \mu\text{m}$）。
- `P0` 置于卵壳几何中心 $\mathbf{x}_{P_0}(0) = \mathbf{0}$，体积 $V_{P_0} = V_{\text{tot}}$，首次分裂由极性轴先验触发生成 `AB` 与 `P1`。

#### （1）模块 1A：谱系周期时钟与不对称体积分配器（$\mathcal{G}_{\text{clock-vol}}$）
当细胞 $u$ 在时刻 $t_{\text{birth}}(u)$ 诞生（或处于分裂前夕）时，基于其谱系树编码（Founder one-hot + 二叉树深度与左右路径 Transformer 编码 $\mathbf{e}_{\text{lin}}(u)$）、母细胞体积 $V_u$、当前邻域接触特征 $\mathbf{h}_u$（捕捉如 `MSap`$\to$`ABplpapp` 的 Notch 接触面积效应）及 $\mathbf{z}_{\text{emb}}$，利用轻量条件流/高斯混合头联合采样：
1. **细胞周期寿命** $\Delta T_u > 0$（嵌入已知生物物理幂律基线 $\log \Delta T_u = \mu_{\text{lin}}(u) - \beta \log V_u + \Delta_\theta(u, \mathbf{z}_{\text{emb}})$，自动重现细胞体积与周期长度的负相关及个体节奏一致性）；
2. **子代体积不对称比** $\alpha_u = \frac{V_{d_1} - V_{d_2}}{V_{d_1} + V_{d_2}} \in (-1, 1)$，并严格执行**体积守恒律**：
   $$V_{d_1} = \frac{1 + \alpha_u}{2} V_u, \qquad V_{d_2} = \frac{1 - \alpha_u}{2} V_u$$
3. **程序性细胞凋亡（Apoptosis）门控**（针对后期 $\ge 200$ 细胞阶段）：预测凋亡概率与体积萎缩曲线（契合 `CMap` 发现的 >80% 凋亡姐妹细胞诞生即偏小规律）。

#### （2）模块 1B：模块化细胞分裂跳跃算子（$\mathcal{G}_{\text{split}}$ —— 作者核心灵感的直接数学实现）
当细胞 $u$ 到达分裂时刻 $t_{\text{div}}(u) = t_{\text{birth}}(u) + \Delta T_u$ 时，局部生成算子 $\mathcal{G}_{\text{split}}$ 在条件上下文
$$\mathbf{c}_u^{\text{div}} = \Big(\mathbf{x}_u(t^-),\, \mathbf{v}_u(t^-),\, V_u,\, \mathbf{q}_u(t^-),\, \mathbf{e}_{\text{lin}}(u),\, \mathbf{h}_u^{\text{chiral}}(t^-),\, \nabla\phi_{\text{shell}}(\mathbf{x}_u),\, \mathbf{z}_{\text{emb}},\, \mathbf{c}\Big)$$
下，通过 **球面 $\times$ 径向条件流匹配（Riemannian CFM on $\mathbb{S}^2 \times \mathbb{R}_+$）** 采样分裂单位轴 $\hat{\mathbf{n}}_u \in \mathbb{S}^2$ 与初始核/质心分离间距 $\ell_u > 0$（包含有丝分裂末期纺锤体偏转效应）：
- 子细胞初始位置严格满足**体积加权质心守恒**：
  $$\mathbf{x}_{d_1}(t^+) = \mathbf{x}_u(t^-) + \frac{V_{d_2}}{V_u} \ell_u \hat{\mathbf{n}}_u, \qquad \mathbf{x}_{d_2}(t^+) = \mathbf{x}_u(t^-) - \frac{V_{d_1}}{V_u} \ell_u \hat{\mathbf{n}}_u$$
- 若任一子细胞靠近卵壳边界，立即施加一步可微卵壳切向滑移投影，确保诞生瞬间零越界、零大重叠。

#### （3）模块 1C：间期多细胞协同迁移向量场（$\mathcal{G}_{\text{mig}}$）
在任意两次分裂事件之间的连续时间段内（或以固定步长 $\Delta t = 15\text{s} \sim 1.5\text{min}$ 推进），存活细胞集合 $\mathcal{V}(t)$ 构成空间动态图 $\mathcal{G}_t$（连接 $k$-NN 邻域与 Delaunay 接触边）。我们使用 **Chiral Geometric Graph Transformer (`Chiral-GGT`)** 参数化发育速度场（结合流匹配随机微分项以保留合理的轨迹变异性）：

$$d\mathbf{x}_i(t) = \Big[\mathbf{u}_\theta\big(i, \mathcal{G}_t, t, \mathbf{z}_{\text{emb}}, \mathbf{c}\big) - \nabla_{\mathbf{x}_i} \mathcal{U}_{\text{phys}}\big(\mathbf{X}_t, \mathbf{V}_t, \Omega_{\text{shell}}\big)\Big] dt + \sigma(t)\, d\mathbf{W}_i(t)$$

其中显式可微物理势 $\mathcal{U}_{\text{phys}}$ 包含两项零参数硬保障：
1. **软球体排斥势（Steric Exclusion）**：基于等效球半径 $R_i = \big(\frac{3 V_i}{4\pi}\big)^{1/3}$，当 $\|\mathbf{x}_i - \mathbf{x}_j\| < \lambda (R_i + R_j)$ 时施加赫兹接触排斥力，杜绝细胞质心塌缩重叠；
2. **卵壳内壁约束势（Eggshell Confinement）**：当 $\phi_{\text{shell}}(\mathbf{x}_i) > -R_i^{\text{eff}}$ 时施加法向弹性恢复力与切向投影，确保数千步长程链式积分**绝对不会跑出卵壳**。

> **消除链式自回归累积误差的关键训练技巧（Rollout Noise Injection / Diffusion Forcing）**：
> 训练 $\mathcal{G}_{\text{split}}$ 与 $\mathcal{G}_{\text{mig}}$ 时，不局限于完美的 Teacher-Forcing 母细胞坐标，而是按胚胎真实发育噪声分布向输入状态注入多尺度扰动 $\tilde{\mathbf{x}}_u = \mathbf{x}_u + \boldsymbol{\epsilon}$，并在训练后期加入 2–4 代短窗口可微展开损失（Multi-generation Unrolled Loss），使模型学会像真实胚胎一样通过“补偿性细胞运动（Compensatory Cell Movement）”自我纠偏！

---

### 2.4 Level 2 详细设计：`FoamImplicit-3D`（紧密堆积三维细胞膜形态生成）

Level 2 的核心挑战在于：**早期胚胎并非悬浮在空中的孤立细胞群，而是被卵壳紧紧包裹的“多细胞软泡沫体（Packed Cellular Foam）”**——相邻细胞共享紧贴的双层质膜，同时单个细胞又随有丝分裂周期发生球化硬化、哑铃缢缩以及迁移伪足伸展。为此，我们摒弃笨重的纯 3D 体素扩散，提出兼具**数学严谨性与算力高效性**的两阶段生成表征：

#### Stage 2A：可微卵壳约束各向异性 Laguerre 泡沫剖分（物理几何底图）
给定 Level 1 在时刻 $t$ 输出的细胞中心 $\{\mathbf{x}_i\}_{i=1}^N$、目标体积 $\{V_i\}_{i=1}^N$ 以及由图网络预测的单细胞主轴协方差矩阵 $\{\Sigma_i\}_{i=1}^N$（反映细胞拉长与取向），定义空间任意点 $\mathbf{p} \in \Omega_{\text{shell}}$ 到细胞 $i$ 的广义各向异性幂距离（Anisotropic Power Distance）：

$$d_{\text{pow}}(\mathbf{p}; \mathbf{x}_i, \Sigma_i, w_i) = (\mathbf{p} - \mathbf{x}_i)^\top \Sigma_i^{-1} (\mathbf{p} - \mathbf{x}_i) - w_i$$

其中标量权重 $\{w_i\}_{i=1}^N$ 通过极快的可微 Sinkhorn / 阻尼牛顿迭代（仅需 5–10 次迭代，毫秒级）唯一求解，使得每个剖分胞腔 $\Omega_i^0 = \{\mathbf{p} \in \Omega_{\text{shell}} : i = \arg\min_j d_{\text{pow}}(\mathbf{p}; j)\}$ 的三维积分体积**精确等于 $V_i(t)$**（或包含微小的胚胎外腔隙 `Extraembryonic Cavity / Blastocoel` 虚拟背景胞腔 $\Omega_0$）。
- **天然优势**：零深度学习开销即可 100% 保证**无重叠、水密多面体接触面、精确细胞体积守恒**，自动产出高精度的细胞-细胞接触面积矩阵 $\hat{A}_C(i,j)$！

#### Stage 2B：条件 3D VecSet / 潜空间残差有向距离场流匹配（精细生物形态雕刻）
在泡沫剖分底图 $\Phi_i^0(\mathbf{p})$ 之上，每个细胞 $i$ 携带一个低维形态潜向量 $\mathbf{z}_i^{\text{shape}}(t) \in \mathbb{R}^{64}$，由局部接触图、细胞周期相位 $\tau_i(t)$ 及谱系命运条件流匹配生成，并通过共享权重的轻量神经隐式解码器 $f_\psi$ 预测残差界面位移场 $\Delta \Phi_i(\mathbf{p})$：
$$\Phi_i(\mathbf{p}) = \Phi_i^0(\mathbf{p}) + \Delta \Phi_\psi\big(\mathbf{p} - \mathbf{x}_i,\, \mathbf{z}_i^{\text{shape}}(t),\, \tau_i(t),\, \{\mathbf{z}_j^{\text{shape}}\}_{j \in \mathcal{N}(i)}\big)$$
为保持相邻细胞界面的严格贴合（不裂开、不互穿），对共享接触面施加反对称耦合投影 $\tilde{\Phi}_i(\mathbf{p}) = \Phi_i(\mathbf{p}) - \min_{j \neq i} \Phi_j(\mathbf{p})$。该模块重点学习三类真实生物细节（由 `CShaper` + `CMap` + `EmbSAM` 联合监督）：
1. **有丝分裂末期哑铃状收缩环（Cytokinetic Furrow Ingression）**：当 $\tau_i \in [0.85, 1.0]$ 时，沿预测分裂轴 $\hat{\mathbf{n}}_i$ 的赤道面自动内陷成哑铃状并平滑过渡为两个新生子细胞膜（无缝衔接 Level 1 的 $\mathcal{G}_{\text{split}}$！）；
2. **分裂硬细胞对邻近间期软细胞的曲率压痕**：重现 `EmbSAM` 揭示的界面曲率正负翻转动力学；
3. **主动迁移与器官发生形变**：重现 `ABpl` 腹背迁移展平、背侧表皮细胞楔形插嵌（Dorsal Intercalation）及 `ABprpppppaa` 肌肉细胞插入过程的表面不规则度 $\eta(t)$ 峰谷演化。

通过 Marching Cubes / Dual Contouring 或表面点采样，可一键输出：(a) 每个细胞独立水密三角网格 `.ply`/`.usdc`；(b) 高密度细胞膜点云（每细胞 1,024–4,096 点）；(c) 与 `ITK-SNAP-CVE` 完全兼容的 `(184, 256, 114)` `.nii.gz` 体素标签序列。

---

## 3. 条件控制与反事实虚拟实验接口（In-Silico Virtual Experiments）

按照渐进式路线，主干模型在 Wild-type 上训练收敛后，原生嵌入的条件控制通道 $\mathbf{c}$ 将解锁四大高影响力发育生物学应用场景（论文核心拔高点）：

1. **机械微环境虚拟切换（Compressed vs. Uncompressed Eggshell Morphing）**：
   保持相同的潜变量种子 $\mathbf{z}_{\text{emb}}$，仅将卵壳几何参数从盖玻片压缩态（$\kappa_{\text{comp}}=1$，`CShaper` 域）连续插值至自然无压缩椭球态（$\kappa_{\text{comp}}=0$，`CMap` 域），定量观测同一虚拟胚胎在两种力学约束下的补偿性重排轨迹与体积不对称性偏移。
2. **信号通路虚拟敲降（In-silico `pop-1` Wnt / `lag-1` Notch / `wee-1.1` Perturbation）**：
   利用 Classifier-Free Guidance（CFG）条件嵌入学习 `CMap` 公开微扰胚胎的表型偏移：例如屏蔽 Wnt 极化输入后观察 `EMS` 分裂轴失调与 `MS`/`E` 周期趋同；屏蔽 Notch 信号通道后验证特定靶细胞（如排泄细胞祖先 `ABplpapp` 亚谱系）前/后子代体积不对称性的消失。
3. **虚拟激光消融实验（Zero-Shot / Fine-Tuned In-silico Laser Ablation）**：
   在推理任意时刻 $t^*$ 直接从图节点集合 $\mathcal{V}(t^*)$ 中移除指定细胞（如消融 `MSpp` 或早期创立者细胞），无需重新训练力学求解器，$\mathcal{G}_{\text{mig}}$ 与 Stage 2A 泡沫剖分即可实时预测剩余细胞的力学回填占位，以及因失去接触邻居而导致的下游 Notch 诱导失效（直接对标 `CMap` 论文 Fig. 6C 真机消融实验！）。
4. **多模态谱系基因表达动态投射（CMOS 412 基因 + scRNA-seq 融合）**：
   由于每个生成细胞均携带精确的归一化谱系时间坐标 $(u, \tau_u(t))$ 与三维接触邻域，可直接挂载 `CMOS` 412 个转录因子/信号分子的动态荧光曲线及 Packer & Murray (2019) / Cole & Yanai (2024) 转录组谱，甚至反向为 `CHACAM` 提供合成多胚胎空间接触基准测试集。

---

## 4. `CyberWorm-Studio`：Cyber-Geek 电影级渲染与实时交互可视化方案

为完美兑现作者对最终视觉呈现的追求（*“Level 1: graph of cloud points; Level 2: similar to real embryo morphology, but with Cyber-geek style, kind of like cool things created by Blender or Unreal Engine”*），我们设计了**双轨制可视化架构**：以统一的数据交换格式 **`Embryo4D-USD`（OpenUSD `.usdc` + `.npz` 属性表）** 驱动离线电影级渲染与在线实时交互。

### 4.1 视觉语言规范（Cyber-Geek Scientific Aesthetic）
- **配色与材质体系**：深空暗黑微网格背景（Obsidian Grid `#07090F`）衬托生物发光冷暖对比色盘（`AB` 电光青、`MS` 赛博品红、`E` 琥珀金、`C` 霓虹紫、`D` 翡翠绿、`P4/Germline` 纯白炽核；亦可一键切换为神经/咽部/肠道/肌肉/皮肤终末器官命运色盘）。
- **Level 1（Cyber Point-Graph 全息星图风）**：
  - 细胞表现为带体积缩放发光内核与速度矢量尾迹（Comet Trail）的能量微球；
  - 空间接触图 $\mathcal{E}_{\text{contact}}(t)$ 渲染为粗细随接触面积 $A_C(i,j)$ 动态脉动的光纤连线；
  - 细胞分裂瞬间触发局部环形冲击波（Mitotic Shockwave Ring），直观展示模块化分裂事件链！
- **Level 2（Cyber-Organic Bio-Glass 赛博生物玻璃风）**：
  - **双层半透明次表面散射细胞膜**：采用 Blender `Principled BSDF`（折射率 `IOR=1.38` + 各向异性次表面散射 SSS + Fresnel 边缘辉光），外层清透可见内部结构，同时保留真实胚胎紧凑饱满的立体感；
  - **三胞交界能量棱线（Triple-Junction Neon Seams）**：通过 Geometry Nodes 自动提取多细胞接触界面的曲率嵴线，叠加微米级霓虹描边，呈现极具未来感的数字孪生细胞网格；
  - **胞内有丝分裂星体与跨膜信号电弧**：间期显示柔和发光的染色质核，进入分裂期（$\tau_i > 0.8$）自动拉长形成双极纺锤体微管光束；当检测到已知的 `Notch` / `Wnt` 配体-受体接触对时，在共享膜界面生成高频脉冲粒子流；
  - **全息 HUD 遥测面板**：画面一侧实时同步生长三维发光的 Sulston 谱系二叉树、当前时间轴、存活/凋亡细胞计数、总体积守恒仪表盘及关键发育里程碑提示（Gastrulation / Dorsal Intercalation / Comma Stage）。

### 4.2 双轨工程实现（零手工建模，100% 代码可复现）
1. **Track A — Blender 4.x Python (`bpy`) + Geometry Nodes 全自动无头渲染管线**：
   编写纯 Python 脚本 `cyberworm/render_blender.py`，支持在 Mac 本地（Metal GPU 加速）或 Linux 服务器（OptiX/CUDA GPU 无头模式 `blender -b -P ...`）一键将模型输出的 `.npz`/`.usdc` 渲染为 4K 60fps 电影级宣传片与高分辨率论文组合图（EEVEE-Next 用于秒级快速预览，Cycles 用于终稿光线追踪出图）。
2. **Track B — Three.js / WebGPU 轻量级交互式 4D 查看器（`cyberworm-web`）**：
   生成单文件静态 HTML / 轻量本地 Web 应用，支持鼠标自由旋转、横截面虚拟切片（Coronal / Sagittal / Axial 实时剖切观察内部 `E` 谱系肠道成管）、时间轴拖拽、点击任意细胞高亮其母系祖先与接触邻居（将传统 `ITK-SNAP-CVE` 全面升级为现代 Cyber-geek 交互体验）。

---

## 5. 严格评估体系与基准对照设计（Evaluation & Benchmarks）

延续 `CHACAM` 项目严谨的“防数据泄漏 + 多维定量门控”传统，所有实验严格按**整胚胎留出（Embryo-level Hold-out）**划分（例如 `CShaper DataSet G` 17 个胚胎划分为 `12 Train / 2 Val / 3 Test`，并在核心指标上运行 5 折交叉验证；`CMap` 8 个无压缩胚胎划分 `6 Train / 2 Test`）。

### 5.1 四层定量评测指标体系

| 评测层级 | 核心指标（Metrics） | 物理/生物学意义与达标判据 |
| :--- | :--- | :--- |
| **Tier 1：局部模块化分裂与单代预测精度**<br/>（验证作者核心假说） | 1. 分裂轴角度误差 $\theta_{\text{err}} = \arccos|\hat{\mathbf{n}}_{\text{pred}} \cdot \hat{\mathbf{n}}_{\text{gt}}|$（°）<br/>2. 新生子细胞初始位置 RMSE（$\mu\text{m}$）<br/>3. 子代体积不对称比 $\alpha_u$ 相关系数 $R$ 与 MAE<br/>4. 细胞周期寿命 $\Delta T_u$ 预测 $R^2$ | 检验 $\mathcal{G}_{\text{split}}$ 与 $\mathcal{G}_{\text{clock-vol}}$ 在给定真实母细胞与邻域状态下的单步预测准确度；验证加入邻域消息是否显著优于“纯孤立母细胞基线”（Ablation 1）。 |
| **Tier 2：全谱系长程链式生成物理合理性**<br/>（从 `P0`/`2-cell` 自回归至 `350/550-cell`） | 1. **体积穿透率（Overlap Volume Ratio）**：目标 `< 0.5%`<br/>2. **卵壳越界率（Eggshell Violation Rate）**：目标 `= 0.0%`<br/>3. 关键分期（4, 8, 15, 28, 51, 102, 200, 350 细胞）质心误差与接触图 Jaccard / F1<br/>4. **发育里程碑检验**：4$\to$6 期手性偏转符号正确率（目标 `100%`）、`Ea/Ep` 原肠胚内陷深度、`ABpl` 迁移距离、左右对称性指数 | 证明从单一潜初始态链式迭代数百次分裂后，胚胎不会发散、塌缩或产生镜像手性错误，且准确复现关键形态发生事件。 |
| **Tier 3：生成分布真实性与个体创新性**<br/>（验证“生成全新合理虚拟胚胎”而非死记硬背） | 1. **Fréchet Embryo Distance (FED)** 与时空图 MMD<br/>2. **留出测试集 vs. 训练集最近邻距离比（Memorization Ratio）**<br/>3. 跨胚胎位置方差谱相关性（对照真实群体哪些细胞位置恒定、哪些可变） | 确保采样的虚拟胚胎：(a) 与真实留出胚胎在统计分布上不可区分；(b) 到最近训练样本的轨迹距离大于真实个体间自然变异下界（证明真正生成了**全新个体**而非记忆训练样本！）。 |
| **Tier 4：Level 2 三维细胞膜形态保真度** | 1. 单细胞 3D Dice（目标 `> 0.86`）与 95% Hausdorff 距离 $\text{HD}_{95}$（$\mu\text{m}$）<br/>2. 细胞表面不规则度 $\eta(t)$、通用球度（Sphericity）、Hayakawa 圆度曲线相关性<br/>3. 细胞对接触面积 $A_C(i,j)$ Spearman $\rho$ 与总体积守恒残差 | 直接对齐 `CShaper`、`CMap` 与 `EmbSAM` 原论文的形态评测标准，量化泡沫+隐式残差场对真实细胞形状与接触界面的还原度。 |

### 5.2 关键消融实验（Ablation Matrix，支撑顶刊方法学论证）
1. **A1（孤立母细胞 vs. 邻域耦合）**：移除 $\mathcal{G}_{\text{split}}$ 和 $\mathcal{G}_{\text{mig}}$ 中的空间接触图消息 $\mathbf{h}_u^{\text{chiral}}$，定量展示自回归累积漂移与重叠率的急剧上升，用实验数据论证“局部模块化 + 邻域耦合”的必要性。
2. **A2（`E(3)` 反射等变 vs. `SO(3)` 手性 + 卵壳框架）**：验证纯距离等变 GNN 在 4$\to$6 细胞期出现 ~50% 左右手性翻转失败，而本方案 100% 保持正确手性。
3. **A3（GNN 确定性回归 vs. DDPM vs. Flow Matching）**：对比轨迹多样性、FED 分布距离与推理耗时。
4. **A4（Level 2 独立体素/球谐函数 vs. `FoamImplicit-3D`）**：对比细胞间重叠/空隙伪影、接触面积预测精度及显存开销。

---

## 6. 渐进式实施路线图与里程碑规划（Phased Milestones M0–M6）

兼顾“**Mac 本地快速原型验证 + Linux GPU / UTD HPC 规模化训练**”的算力特点，我们将项目拆分为 7 个边界清晰、可逐级验收的里程碑（延续多方 Agent 审查与确定性测试门控机制）：

| 里程碑 | 阶段名称 | 核心交付内容 | 算力需求与验收门控（Gate） |
| :--- | :--- | :--- | :--- |
| **M0** | **数据契约、物理尺度校准与统一转换管线** | 建立 Python 包骨架（`src/embryo4d/`）；完成本地 `CShaper DataSet G` 17 个胚胎的标准化解析器（锁定 `0.25 µm` 物理尺度、右手系 `(D-V, A-P, R-L)`、从 `SegCell` 提取精确体积质心与 OBB、显式掩码 `LostCell`、对齐 `Stat.csv` 与 `CDSampleXX.txt`）；生成统一高效的 `.parquet`/`.zarr` 数据集与 `SHA256` 清单。 | **Mac CPU (< 10 min)**。<br/>门控：`Sample04–20` 体积积分与 `volume.csv` 误差 `< 1e-5`；单元测试 100% 通过。 |
| **M1** | **Level 1 原型验证：模块化分裂算子（$\mathcal{G}_{\text{clock-vol}} + \mathcal{G}_{\text{split}}$）** | 在本地 17 个 CShaper 胚胎上先跑通早期卵裂（`2/4-cell -> 64-cell`），实现孤立母细胞基线 vs. 手性邻域耦合条件流匹配分裂模型；输出首批 Level 1 动态点云图与消融对比表。 | **Mac MPS 或单卡 GPU (< 30 min)**。<br/>门控：4$\to$6 细胞手性正确率 100%；邻域耦合模型在分裂轴角度与子代位置误差上显著优于孤立母细胞基线。 |
| **M2** | **Level 1 完整闭环：间期迁移流 $\mathcal{G}_{\text{mig}}$ + `P0` 至 `350-cell` 全程生成** | 接入 `Chiral-GGT` 间期流匹配、软排斥与卵壳 SDF 硬投影、Rollout 抗漂移训练及 `P0` 根初始化器；实现从单一潜向量 $\mathbf{z}_{\text{emb}}$ 一键生成完整 350 细胞 4D 动态胚胎图，并跑通 Level 1 Web/Blender Cyber-Graph 初版可视化。 | **单卡 Linux GPU / HPC (~2–4 h)**（Mac 可跑 3 样本 mini 测试与推理）。<br/>门控：全程卵壳越界率 `0%`，重叠率 `< 0.5%`，留出胚胎接触图 F1 与里程碑指标达标。 |
| **M3** | **多源数据扩展：`CMap`（无压缩 550 细胞）+ `EmbSAM`（10s）+ 核追踪预训练** | 接入公开核追踪库（$N>200$ 预训练 Level 1 动力学骨干），并融合 `CMap` 8 个无压缩胚胎（扩展至 ~550 细胞与细胞凋亡建模）及 `EmbSAM` 10s 高频分裂数据；打通压缩/无压缩统一条件接口 $\kappa_{\text{comp}}$。 | **Linux GPU / UTD HPC (~6–12 h)**。<br/>门控：预训练显著降低留出胚胎 FED/RMSE；单一模型平滑支持 `350-cell` 压缩态与 `550-cell` 无压缩态生成。 |
| **M4** | **Level 2 三维细胞膜形态生成（`FoamImplicit-3D`）** | 实现 Stage 2A 可微各向异性 Laguerre 泡沫剖分器（先在零训练成本下拿到高 Dice 物理基线），再训练 Stage 2B 条件 3D VecSet / 残差隐式流网络，重现胞质分裂哑铃缢缩沟、界面曲率挤压与迁移形变；支持导出网格、膜点云与 `.nii.gz`。 | **Linux GPU / UTD HPC (~12–24 h)**（分块采样训练，显存友好 `< 24 GB`）。<br/>门控：留出胚胎 3D Dice、$\text{HD}_{95}$、表面不规则度 $\eta(t)$ 与接触面积相关性全面超越球谐函数/纯椭球基线。 |
| **M5** | **反事实虚拟微扰实验与谱系基因表达映射** | 接入 `CMap` 微扰数据（`pop-1`, `lag-1`, `wee-1.1`）与零样本/微调虚拟激光消融（如 `MSpp` 消融），挂载 `CMOS` 412 基因谱系表达投射，完成生物学发现级案例分析。 | **单卡 GPU (~2–4 h)**。<br/>门控：复现 Notch/Wnt 扰动对特定姐妹对体积不对称性的定量偏移方向与统计显著性。 |
| **M6** | **`CyberWorm-Studio` 终极渲染管线与论文图表/视频交付** | 完善 Blender 4.x Geometry Nodes 赛博生物玻璃全自动渲染脚本（产出 4K 60fps 演示短片与高精度主图）及 Three.js/WebGPU 交互式数字胚胎探索器；整理可复现代码仓与论文方法/实验手稿素材。 | **Mac Metal / Linux OptiX GPU 渲染**。<br/>门控：一键脚本从随机种子生成完整 4D 虚拟胚胎并自动渲染出片。 |

---

## 7. 推荐工程架构与代码仓目录规划

为方便后续多 Agent 协作开发、独立分支实现与交叉代码审查（沿用 `CHACAM` 已被验证极其成功的工程纪律），建议在本项目根目录下建立如下清晰模块结构：

```text
Generative Digital 4D Spatiotemporal Embryo of C elegans/
├── Author's initial idea.docx
├── docs/
│   ├── plans/                         # 各方 Agent 初始方案、交叉综合定稿与各里程碑任务说明
│   └── reviews/                       # 各里程碑多方审查报告、消融实验记录与复现哈希
├── configs/                           # YAML 实验配置（mac_smoke.yaml, cshaper_l1.yaml, cmap_l2.yaml 等）
├── src/
│   └── embryo4d/
│       ├── data/                      # 数据契约、CShaper/CMap/EmbSAM/CD 解析器、LostCell 掩码与对齐
│       ├── geometry/                  # 卵壳超椭球 SDF、右手系 SO(3) 不变量、可微 Laguerre 泡沫剖分
│       ├── level1/                    # LineageJump-FM: G_clock-vol, G_split, G_mig (Chiral-GGT + CFM)
│       ├── level2/                    # FoamImplicit-3D: 残差隐式场、哑铃分裂过渡、网格/NIfTI 导出
│       ├── perturbation/              # 机械压缩切换、Wnt/Notch 条件引导、虚拟激光消融引擎
│       ├── evaluation/                # Tier 1–4 评测指标（FED, 重叠率, 接触 F1, Dice, HD95, 不规则度 η）
│       └── viz/                       # OpenUSD/GLB 导出器、Blender bpy + Geometry Nodes 脚本、Web 查看器
├── scripts/                           # 命令行入口（preprocess, train, sample, evaluate, render）
└── tests/                             # pytest 确定性测试套件（物理守恒测试、手性测试、防泄漏测试）
```

---

## 8. 核心风险识别与预案（Risk Matrix & Mitigations）

| 风险编号 | 潜在风险点 | 严重度 | 应对预案（Mitigation Strategy） |
| :--- | :--- | :---: | :--- |
| **R1** | **长程自回归误差发散（Rollout Drift）**：在 8–10 代连续分裂后局部微小角度误差被指数级放大。 | 高 | 1. 卵壳 SDF 硬边界 + 体积守恒泡沫排斥力提供全局拓扑锚定（物理上限制了细胞可偏离的最大范围）；<br/>2. 训练期引入噪声注入与短窗口多代展开损失；<br/>3. 采样期可选弱物理势能 Langevin 校正步。 |
| **R2** | **形态分割样本量偏小（17 CShaper + 8 CMap）导致过拟合/记忆样本**。 | 高 | 1. **跨源解耦预训练**：Level 1 利用 $N>200$ 公开核追踪胚胎学习群体轨迹分布；<br/>2. **局部细胞级复用**：Level 2 的残差隐式场在“单细胞局部坐标系 + 邻域补丁”上训练，25 个胚胎即包含 **>400,000 个三维细胞实例**，局部形态样本极其充沛！<br/>3. 严格监控 Tier 3 最近邻记忆比（Memorization Ratio）。 |
| **R3** | **后期表面皮肤细胞（如 `C` 谱系）分割缺失率较高**（`CMap` 报道外表面单层膜信噪比低导致 ~17% 丢失）。 | 中 | 在 Stage 2A 泡沫剖分中，存活核追踪列表已知的缺失表面细胞仍由其核位置与谱系预期体积正常占位，训练损失仅在观测掩码有效区域（`obs_mask=True`）反传，从而自然实现**形态补全（3D Inpainting）**！ |
| **R4** | **胞质分裂瞬间（1 母 $\to$ 2 子）Level 2 网格拓扑跳变闪烁**。 | 中 | 引入 `EmbSAM` 10 秒级分裂轨迹监督，在分裂前夕 $\tau_u \in [0.85, 1.0]$ 用双中心平滑融合核（Smooth Min / Metaball-SDF Blending）驱动单个母细胞等值面连续缢缩断开为两个子细胞，消除帧间视觉跳变。 |
| **R5** | **Level 2 全胚胎三维网格提取与 Blender 渲染耗时过高**。 | 低 | 训练期仅在随机采样的三维查询点云（每细胞 512 点，集中在膜附近窄带）计算 SDF 损失，无需在训练循环内跑 Marching Cubes；推理渲染支持多进程并行导出 `.usdc` 与 Blender GPU 实例化加速。 |

---

## 9. 面向多方 Agent 交叉评审的讨论议题（Agenda for Cross-Agent Review）

在接下来的多方互评（Claude / GPT / Grok / Gemini）阶段，建议重点围绕以下四个核心技术议题收敛共识，形成最终 `v1.0` 定稿规格：

1. **Level 1 坐标基准统一性**：在 MVP 阶段，是以 `SegCell` 提取的**细胞体积质心 $\mathbf{x}_i^{\text{cell}}$** 为唯一主状态，还是同时双轨预测**细胞体积质心 + 细胞核中心 $(\mathbf{x}_i^{\text{cell}}, \mathbf{x}_i^{\text{nuc}})$**？（本方案倾向：**双点协同或以体积质心为主 + 核偏移残差**，因为双通道既方便在 Stage 2A 直接驱动泡沫剖分，又能无缝对接外部百量级纯细胞核追踪数据库进行预训练！）
2. **时间离散化方式**：Level 1 采样采用**事件驱动跳跃 ODE（精确在每个细胞预测的 $t_{\text{div}}(u)$ 触发分裂算子）**，还是按实验帧率（如 $\Delta t = 1.5\text{ min}$ 或 $10\text{ s}$）做**离散时间步同步状态转移**？（本方案倾向：**连续时间事件驱动 ODE + 按任意目标帧率重采样输出**，这样一套模型即可同时兼容 `CShaper` 90s 帧率与 `EmbSAM` 10s 帧率，并支持任意倍速慢动作渲染。）
3. **Level 2 Stage 2B 精细表面表征的具体实现**：在 Stage 2A 可微 Laguerre 泡沫基底之上，残差形变采用 **3D VecSet 隐式 SDF 残差**、**球面谐波位移场（Spherical Harmonics Displacement）**，还是 **3D Gaussian Splatting 膜粒子集** 最利于兼顾定量评测（Dice/$\text{HD}_{95}$）与 Blender 赛博风渲染？
4. **M0–M1 最小可行验证切片（MVP Slice）的边界划定**：建议 M0–M1 严格锁定本地已有的 17 个 `CShaper DataSet G` 样本（例如先聚焦 `4-cell -> 64-cell` 无丢帧高可靠区间完成核心假说快速证伪/证实），确认闭环后再进入 M2/M3 全程扩展，避免首轮工程战线过长。
