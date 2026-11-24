# M0 任务说明 v0.1 审查意见（Gemini）

- **审查方**：Gemini（Google Antigravity）
- **日期**：2026-11-24
- **待审文件**：`docs/plans/2026-11-24-M0-data-spec-v0.1-claude.md`
- **对照文件**：`docs/plans/2026-11-24-project-plan-v1.1-claude.md`、`docs/reviews/2026-11-24-M0-spec-review-request-claude.md`
- **审查视角**：按"既可能是实现方、也可能是审查方"逐项核查本机原始数据、数学一致性与验收可执行性；不重开 v1.1 已确认决定（B1/B2、协议 S/F、P1–P4），仅指出说明内部矛盾及与 v1.1 不一致之处。

---

## 总览

| 审查项 | 结论 | 核心发现 |
|---|---|---|
| Q1 能不能照着做 | **有条件同意** | 存在 7 处磁盘格式陷阱或算法欠定义（`name_dictionary.csv` 首行 `,0`、`TPCell`/`LostCell` 实为整数 ID、CHACAM 与 DataSet G 同名 CSV 单位差 64 倍且转置、NIfTI `sform` 误导、T4 后期轴估法缺失、`Supplementary Data 1` 路径缺失等） |
| Q2 约定和输出格式 | **反对** | 发现 **2 处阻断级/高影响硬缺陷**：(1) `(ap, dv, lr)` 列顺序为奇置换，与 `det(R)=+1` 且匹配 `Standard Dataset 1` 符号在 17/17 胚胎上数学互斥；(2) 时间零点取 4 细胞首帧存在严重左截尾（`Sample04` 仅 1 帧 vs `Sample05/06/07/11/20` 8 帧），注入 ~10 min 相位漂移并与 `Standard Dataset 1` 第 1 帧错位。另补 M1 必需字段并澄清 `LostCell` 语义 |
| Q3 验收条件 | **有条件同意** | T3 帧级"2 倍中位数"对 17/17 胚胎早期帧必报假阳性；T3 缺 `det(A)>0` 轴序校验、T4 缺定量交叉验证阈值、T7 漏验 `dv`/`lr` 两轴 |
| Q4 T8 的 13 项统计口径 | **反对** | 13 项中有 8 项以上存在实质口径歧义，实测不同合理实现会差 5%–30%（如 `b` 差 28%、`k` 差 0.28、`h` 在 `dv` 轴差 17.8%、`d/v` 字母序反号陷阱、`i` 完全无公式、`l/m` 并列处理未定） |
| Q5 风险和遗漏 | **有条件同意** | 1 周工期总体可控，但第 3 节漏列 T6 画图所需 `matplotlib`（及读 xlsx 所需 `openpyxl`）却在第 6 节禁增依赖；另建议尽早审批 29 GB 下载、在 M0 顺手输出卵壳几何参数 |

---

## Q1 能不能照着做

**结论：有条件同意**

整体任务拆分（T1–T9）非常清晰，主路径（CD、SegCell、DataSet H、Drive_2026_check）与本机目录基本吻合。但实盘核查全部 17 个样本后，发现 7 处如不写明会导致实现方**首次运行即崩溃或只能靠猜**的细节：

1. **`name_dictionary.csv` 首行是畸形表头 `,0`，直接按"第 1 列整数标签"解析会崩溃** `[已核]`：
   - 核查 `Cshaper DataSet G/name_dictionary.csv` 与 `Drive_2026_check/name_dictionary/name_dictionary.csv`：两者逐字节相同（SHA256 前 16 位 `23fc58d11dbc3cf7`），共 6,596 行；第 1 行为 `,0`（第 1 列空、第 2 列 `"0"`，典型的 pandas 导出残余），第 2–6596 行才是 `1,AB` … `6595,Z3`（共 6,595 个有效映射）。不提醒跳过首行，实现方 `int(row[0])` 必然报错。
2. **`TPCell` 和 `LostCell` 存的是逗号分隔整数 ID，且含仅含换行的空文件；`SegCell` 目录含 `.DS_Store`** `[已核]`：
   - 核查全部 17 个胚胎的 `TPCell/` 与 `LostCell/`：`Sample04_001_cells.txt` 内容为 `2,2795,5543,6591\n`，`Sample04_102_lostCell.txt` 为 `4480,573\n`，无丢失帧（如 `Sample04_001_lostCell.txt`）是仅含 `\n` 的 1 字节文件；全部需经 `name_dictionary.csv` 解码为细胞名。
   - 核查 `Cshaper DataSet G/Sample04/SegCell/`：`os.listdir` 返回 151 项，首项为 `.DS_Store`；读取器必须用 `Sample*_segCell.nii.gz` 精确匹配。
3. **`DataSet G` 与 CHACAM 目录的 `volume`/`surface`/`Stat` CSV 存在 64 倍单位、帧索引、行列转置三重差异** `[已核]`：
   - 对比 `Cshaper DataSet G/Sample04/Sample04_{volume,surface,Stat}.csv` 与 `CHACAM_Framework_Project/data/reference/cshaper/{VolumeAndSurface,ContactInterface}/Sample04_*.csv`：
     - `DataSet G` 的 `volume.csv` 行索引为 1-based（`1..150`）、单位为 µm³（行 1 `ABa = 5471.109375`）；CHACAM 的行索引为 0-based（`0..149`）、单位为**体素数**（中位比值精确为 `64.0 = 0.25⁻³`，且索引 `1` 对应第 2 帧 `336948.0 = 5264.8125 × 64`）；
     - `DataSet G` 的 `Sample04_Stat.csv` 为宽时间表（表头 `cell1,cell2,1,2,...,150`），而 CHACAM 的是**转置表**（表头 `cell1,ABa,ABa,...`，行为帧）。
   - 第 1 节虽然指向了 `DataSet G`，但因第 3 节要求"仿照 CHACAM"，须明文警告禁止指向 CHACAM 下的 `VolumeAndSurface`/`ContactInterface`。
4. **NIfTI 头文件陷阱：连新版 Drive 文件的 `sform` 仍是单位阵 `I`** `[已核]`：
   - 解析 `DataSet G/Sample04/SegCell/Sample04_001_segCell.nii.gz`（`datatype=64/float64`，`pixdim=(1.0,1.0,1.0)`，`sform=I`）与 `Drive_2026_check/Sample04_001_segCell/Sample04_001_segCell.nii.gz`（`datatype=8/int32`，`pixdim=(0.25,0.25,0.25)`，`sform=I`），两者体素数组完全相同。若用 `nibabel` 的 `img.affine` 转物理坐标，新版也会乘出 1.0 µm 而非 0.25 µm！须写死：**一律用体素索引 `(i, j, k) × 0.25 µm`，忽略 `affine`/`pixdim`**。
5. **路径与文件层级的小遗漏** `[已核]`：
   - `Supplementary Data 1` 在本机实际路径为 `/Users/xingyuchen/Documents/UTD_PhD/Paper/Source Data and Reference Papers/Jf Cao-Gy Guan_4D imaging/CShaper_related/Establishment of a morphological atlas of the Caenorhabditis elegans embryo using deep-learning-based 4D segmentation/Supplemental Information/Supplementary Data 1_Experimental Information of the Wild-Type Embryo Samples Used in this Study.xlsx`，第 1 节未给路径；
   - `Drive_2026_check/WorkSpace_Dataset_1/` 和 `WorkSpace_CellName/` 下具体文件为 `WorkSpace_Dataset_1.mat` 与 `WorkSpace_CellName.mat`；
   - `DataSet H/Sample04.zip` 压缩包内除 150 个干净 `Sample04/SegCell/Sample04_NNN_segCell.nii.gz` 和 7 个 `冲突文件` 外，还包含 `TPCell`/`DivisionCell`/`Sample04_*.csv` 等共 911 项，解析须限定路径前缀 `Sample04/SegCell/` 且以 `_segCell.nii.gz` 结尾、排除 `冲突文件`。
6. **T4 与 T5 的几处算法未定，实现方只能靠猜** `[已核]`：
   - **T4 第 1 步**"用 4 细胞期开始后的前几帧平均"未指定帧数，且实测 `Sample04` 在 CD 中 4 细胞期**仅有 1 帧**（`Sample08/13/14` 仅 2 帧），没法取"前 5 帧"；
   - **T4 第 4 步**"在后期的几帧上重新估一次体轴"未写算法——后期已无 `ABa/ABp/EMS/P2`，必须明确方法（例如：在指定后期时刻取全核点云做 PCA，按与早期 `e_ap`/`e_dv` 内积为正定符号，报告主轴夹角；实测 `t = 140 min` 时 17 胚胎 AP 中位漂移仅 `2.9°`、最大 `6.4°`，DV 中位 `2.9°`、最大 `7.7°` `[已核]`）；
   - **T5 `generation` 与 `founder` 映射未定义**：全量核查 17 个 `CDSample04–20.txt`（14,168 细胞、7,052 次分裂），所有细胞均在 `name_dictionary.csv` 中，除带 `a/p/l/r/d/v` 后缀的五大系外，出现的特殊/干细胞名恰好只有 `['AB', 'EMS', 'P1', 'P2', 'P3', 'P4', 'Z2', 'Z3']` `[已核]`。必须写明 `P0` 是 0 代还是 1 代，以及上述 8 个细胞的 `founder` 与 `generation` 预期值（尤其要给出 T5 单元测试用例 `ABplpa, MSaap, Ea, Cpppp, Z2, EMS` 的标准答案）；
   - **CD vs TPCell 起始阶段差异（核实 v1.1 第 4.4 节第 3 条）** `[已核]`：全量核查 17 个胚胎第 1 帧发现，CD 中只有 `Sample07, 15` 从 2 细胞（`AB, P1`）开始，**其余 15 个胚胎（包括 `Sample05, 06, 11, 20`）在 CD 第 1 帧均已为 4 细胞**（`ABa, ABp, EMS, P2`）；而 `Sample05, 06, 11, 20` 在 `TPCell` 第 1 帧为 3 细胞（`ABa, ABp, P1`）、第 2 帧才变 4 细胞，原因是**核分裂（CD）早于胞质膜分裂（SegCell/TPCell）1–2 帧**（`Sample04` 第 2 帧 CD 已 6 细胞而 TPCell 仍 4 细胞，同一机制）。T5 第 184 行括号内只写"（2 细胞或 3 细胞起始的胚胎）"易误导——所有 17 个胚胎的第 1 帧细胞都没有母细胞记录。
   - **CD 原始列顺序提醒** `[已核]`：`CDSample04–20.txt` 首行为 `Cell    Time    Z    X    Y`（**Z 在 X、Y 前面**！），且数据无重复 `(Cell, Time)`、无断帧、无单子细胞分裂、无母子帧重叠/跳帧、无姐妹不同帧出生；但须在说明中醒目标出列序是 `Z X Y` 而非 `X Y Z`，防实现方按位置索引读错列。

**具体修改建议**：
- **第 1 节表格第 1 行（CD 核坐标）**，改为在备注加粗提醒：`列序为 Cell Time Z X Y（注意 Z 在前），读取必须按列名而非位置索引；所有 17 个文件均无重复行与断帧 [已核]`。
- **第 1 节表格第 2 行（SegCell）**，改为补充：`强制用体素索引 (i,j,k) × 0.25 µm，严禁使用 NIfTI affine/sform（新版 Drive 文件 sform 仍为单位阵）；遍历目录须用 *_segCell.nii.gz 过滤 .DS_Store`。
- **第 1 节表格第 3 行（name_dictionary.csv）**，改为补充：`首行为畸形表头 ",0"，读取必须跳过第 1 行（skiprows=1），实际有效条目 6,595 行（1..6595）`。
- **第 1 节表格第 4 行（体积、表面积、接触）**，改为补充：`一律取 Cshaper DataSet G/SampleXX/ 下文件（1-based 帧索引、µm³ 单位、Stat 为 cell1,cell2,1..T 宽表）；禁止混用 CHACAM 目录下的 VolumeAndSurface/ContactInterface（体素单位 ×64、0-based 且 Stat 转置）`。
- **第 1 节表格第 5 行（TPCell、LostCell）**，改为补充：`文件内为逗号分隔的 name_dictionary 整数标签，需解码为细胞名；无丢失帧文件仅含换行符`。
- **第 1 节表格第 7–8 行（Standard Dataset 1、成像参数）**，改为补全具体文件名 `WorkSpace_Dataset_1.mat`、`WorkSpace_CellName.mat` 及 `Supplementary Data 1_*.xlsx` 的本机路径占位符（写入 `configs/paths.example.yaml`）。
- **第 5 节 T4 第 1 步与第 4 步**，改为明确：4 细胞轴平均取 `min(K, n4)` 帧（或全部 4 细胞帧，因 `Sample04` 仅 1 帧）；后期漂移检查写明固定算法（例如 `t = 140 min` 附近 5 帧全核点云 PCA 主轴与 4 细胞轴的最小夹角，另可对照四大创始系后代质心轴）。
- **第 5 节 T5**，改为显式列出 `generation`（建议 `P0 = 0`：`AB/P1 = 1`、`ABa/ABp/EMS/P2 = 2`、`MS/E/C/P3 = 3`、`D/P4 = 4`、`Z2/Z3 = 5`，每增加一个方向字母 +1，从而 `EMS=2, Ea=4, Cpppp=7, MSaap=6, ABplpa=6, Z2=5`）与 `founder` 映射表（`P0/P1/AB/EMS/P2/P3` 记各自本名或统一归类为 `stem` 并在表内固定，`AB*→AB`, `MS*→MS`, `E*→E`, `C*→C`, `D*→D`, `P4/Z2/Z3→P4`），并把第 184 行改为"所有胚胎记录首帧即存在的根细胞（无母细胞记录）"。

---

## Q2 约定和输出格式（第 2、4 节）

**结论：反对**

第 2、4 节存在两处必须修正的硬缺陷（一处直接让 M0 在 T4 停机，一处系统性污染后续所有时间对齐与 RMSD 评测），以及若干 M1 必需字段遗漏和 2 处与 v1.1 的不一致。

### 1. [阻断级] 体轴顺序 `(ap, dv, lr)` 与 `det(R)=+1` + 对齐 `Standard Dataset 1` 符号在数学上矛盾 `[已核]`

- **实盘验证**：读取 CShaper 论文 `Source Data/Figure 3/Figure 3b.xls`（即 `Standard Dataset 1` 的 12 细胞期 46 胚胎归一化坐标，`[x=AP, y=LR, z=DV]`）与 `Drive_2026_check/Data_Description/Data Description.pdf` 第 2 页，并对全部 17 个共有胚胎（`Sample04–20`）用 T3 配准后的 `SegCell` 核坐标做 Procrustes / 相似变换对齐（最佳匹配帧相似变换 RMS 低至 `0.135–0.193 µm`），得到完全一致的结果（**17/17 胚胎无一例外**）：
  - `Standard Dataset 1` 的三轴解剖符号为：
    - `ap` (`x`)：**前负、后正**（`ABa < 0 < P2`，`ABala = -22.15, P3 = +21.25`）；
    - `lr` (`y`)：**左负、右正**（`ABal/ABpl < 0 < ABar/ABpr`，`ABpla = -5.77, ABpra = +4.27`）；
    - `dv` (`z`)：**腹负、背正**（`EMS/E/MS < 0 < ABp`，`E = -9.62, MS = -6.51, ABarp = +10.04, ABpra = +11.27`）。
  - 17/17 胚胎 T3 仿射矩阵行列式全为正（`det(A) = +0.00316..+0.00322`），说明 `CD → SegCell` 保定向。
  - 从 `SegCell` 到 **`(ap, lr, dv)`**（或循环置换 **`(dv, ap, lr)`**，即 `.mat` 原始分量序 `[z, x, y]`）：**17/17 胚胎 `det(R) = +1.0000`**（纯旋转！）。
  - 从 `SegCell` 到任务说明第 2/4 节指定的 **`(ap, dv, lr)`**（交换第 2、3 维，属于**奇置换**）：**17/17 胚胎 `det(R) = -1.0000`**！
- **另外两处连带笔误**：
  - T4 第 1 步写"前后：`P2 → ABa`"，向量 `ABa - P2` 指向**前**，与第 2 节"前为负"（`ABa ≈ -15, P2 ≈ +19`）正好相反！应写作 `ABa → P2`（即 `P2 - ABa`）。
  - 正确的右手构造基为：`e_ap = unit(P2 - ABa)`（前负后正）、`e_dv = unit(orth(ABp - EMS))`（腹负背正）、`e_lr = e_dv × e_ap`（满足 `e_ap × e_lr = e_dv`）。已在 Sample04 及 17 胚胎实测验证：`R = [e_ap; e_lr; e_dv]` 的 **`det(R) = +1.000000`**，且 17/17 胚胎同时满足 `ABa < 0 < P2`、`EMS < 0 < ABp`、6–8 细胞期 `ABal - ABar ∈ [-4.05, -2.02] µm < 0`、`ABpl - ABpr ∈ [-8.88, -6.67] µm < 0`（全部左负右正）`[已核]`。
- **后果**：如不把分量顺序从 `(ap, dv, lr)` 改为右手系 **`(ap, lr, dv)`**，实现方按 T4 第 2 条与第 6 节第 1 条执行必在全部 17 个胚胎上算出 `det = -1` 而触发停机；即便强行按列存储为 `(ap, dv, lr)`，下游 EGNN 若直接把三列当右手 `(x, y, z)` 做叉积也会静默反转手性。

### 2. [高影响] 时间零点选"首次同时出现 4 细胞"存在严重左截尾，注入 ~10 min 人工相位差 `[已核]`

- **实盘验证**（核查全部 17 个 `CDSample04–20.txt` 与 `Supplementary Data 2.xlsx` 第 3 行）：
  - 11/17 个胚胎在 4 细胞期**中途**才开始记录，导致 4 细胞期在 CD 中持续帧数悬殊：`Sample04` 仅 **1 帧**，`Sample08/13/14` 仅 **2 帧**，`Sample05/06/07/11/20` 为 **8 帧**（~11.1 min）。
  - CShaper 官方 `Supplementary Data 2.xlsx` 第 3 行（也是 `Standard Dataset 1` 第 1 帧）把 `t = 0.00 ± 0.00 min [01]` 定义为 **`AB2` Last Moment**（4 细胞 `{ABa, ABp, EMS, P2}` **最后一次**同时存在的帧，即 `min(ABa_end, ABp_end)`，17/17 胚胎完全无截尾！）。
  - 两种零点在 17 胚胎上的实测对比：

| 指标 | M0 现行定义（4 细胞**首**帧） | CShaper 官方定义（`AB2` **最末**帧） | 改善 |
|---|---|---|---|
| `ABa` 末帧时刻范围 / std | `0.00–9.73 min` / `3.28 min` | `0.00–2.78 min`（15/17 为 `0.00`） | 消除录影起点截尾 |
| `EMS` 末帧时刻（对照 SD2: `3.66 ± 0.90`） | `9.48 ± 3.58 min`（跨度 11.1 min） | **`3.84 ± 0.90 min`**（跨度 2.8 min） | 与论文完全吻合，std 降 **4.0×** |
| `MS` 末帧时刻 | `26.49 ± 3.74 min` | **`20.85 ± 1.17 min`** | std 降 **3.2×** |
| `t = 0 min` 胚胎间 RMSD | `4.862 µm` | **`1.869 µm`** | 降 **2.6×** |
| `t = 60 min` 平均共有细胞数 | `22.0` | **`38.6`** | **+75%** |
| `t = 175 min` 平均共有细胞数 | `204.8` | **`272.5`** | **+33%** |

- **影响**：现行零点会把录影早晚的 10 分钟误差直接注入 `T8 c`、M1 `L0` 查表均值轨迹、M2/M3 连续时间条件和留出帧插值，且让 T4 第 5 步无法与 `Standard Dataset 1` 第 1 帧对齐！因 v1.1 第 5 节第 3 条曾写"以 4 细胞期起点为 0"，建议在"需要作者决定的事"第 1 条请作者拍板改为 **`AB2` 最末帧**（4 细胞期早于此帧的帧与 2 细胞帧一样保留、`t_min < 0`）。

### 3. 原点定义不应"二选一"留给实现方，且"第 1 帧"对 2 细胞起始胚胎有歧义 `[已核]`

- 实测 17 胚胎 `t = 0`（`AB2` 最末帧）的 `SegCell` 全前景体素质心与 4 细胞核均值之差为 **`1.84–3.41 µm`（均值 `2.69 µm`）**；如果不同实现方选不同原点，下游坐标直接偏 ~2.7 µm。且 `Sample07/15` 第 1 帧是 2 细胞而非 4 细胞。
- 建议统一锁死为 **`t = 0` 帧的 `SegCell` 全前景体素质心**（反映物理卵壳中心，实测 `t=30..175 min` 跨胚胎 RMSD 略优于 4 细胞核均值原点，且完全规避 4 细胞核偏心），同时在 `transforms/SampleXX.json` 记录与 4 细胞核均值的偏移量。

### 4. 三张输出表对 M1 的字段缺口与与 v1.1 的两处不一致

- **`cells.csv` 缺 M1（周期时钟、L0/L2、B1/B2）关键列**：
  - 缺 `birth_observed`（bool，标记母细胞是否在本胚胎出现；否则起始根细胞的截尾周期会被误当完整周期）；
  - 缺 `birth_t_min`（母细胞 `t_div_min`；根细胞记 `NaN`）、`end_t_min`（自身 `t_div_min` 或末帧时刻）、`cycle_min`（完整周期 `end_t_min - birth_t_min`，左右截尾记 `NaN`——同时消除 `(e-b)` 与 `(e-b+1)` 的歧义）；
  - 建议加 `depth_in_founder`（创始人内代数），方便 M1 构造 B1/B2 编码。
- **`events.csv` 缺审计与 M1 分层关键列**：
  - 缺 `mother_end_frame`, `d1_birth_frame`, `d2_birth_frame`（回溯核查必备）；
  - 缺 `mother_founder`, `mother_generation`（M1 刻板性审计与 L2 按系/世代统计直接用）；
  - 缺 `d1_letter`, `d2_letter`（方便 B2 编码与 T8 方向检查，避免反复切分字符串）；
  - 缺 `mother_end_seg_lost`, `d1_birth_seg_lost`, `d2_birth_seg_lost`（方便核查膜丢失是否影响敏感性分析）。
- **`trajectories.csv` 列名语义与 v1.1 第 5 节第 5 条不一致** `[已核]`：
  - 实测 17 胚胎 `LostCell` 总计 `33,942` 条，**100.0%（`33,942/33,942`）在同帧 `CD` 文件中均有有效核坐标**（占 CD 总行数的 `7.98%`，其中 94.3% 位于细胞周期中段、0.5% 在出生帧，涉及 1.6% 的分裂事件）。`LostCell` 是 **`SegCell` 膜分割丢失**（`Data Description.pdf` 第 1 页原文："nuclei that cannot be paired in `SegmentCell`"），**并非 CD 核追踪丢失**！
  - 此外，v1.1 第 5 节第 5 条提及的 `LostNucleusRatio` 仅在新网盘、不在本机（且原文注明就是从 `LostCells` 派生的比值）。
  - 建议列名 `lost` 改为 `seg_lost` 以防误解，并在"需要作者决定的事"第 3 条澄清 Level 1 是否保留 `seg_lost=True` 的有效核点。
- **与 v1.1 D3 的衔接缺口**：v1.1 D3 要求"配准后比较核坐标、核分割质心（SegNuc）和膜质心哪个更贴近真实"，但目前 `trajectories.csv` 未存 `SegCell` 膜质心，`transforms/SampleXX.json` 也未存**卵壳椭球几何参数**（M1 卵壳越界率、M2 组 C 到卵壳的距离都要用）。建议 M0 至少在 `transforms/SampleXX.json` 写出卵壳拟合参数，并可选在 `data/derived/membrane_centroids.csv` 顺手输出全帧膜质心（或明文登记留到 M1）。

**具体修改建议**：
- **第 2 节第 2 条（体轴坐标系）**，改为：`三个分量按右手系记为 (ap, lr, dv)（依次对应 Standard Dataset 1 的 x, y, z；读取 .mat 的 [z, x, y] 后重排为 [ap, lr, dv]）。符号与 Standard Dataset 1 严格一致：ap 前负后正（ABa < 0 < P2）、lr 左负右正（ABal/ABpl < 0 < ABar/ABpr）、dv 腹负背正（EMS < 0 < ABp）。原点固定为 t = 0 帧的 SegCell 全前景体素质心`。
- **第 2 节第 3 条（时间零点）**，改为：`以每个胚胎 4 细胞期（同时存在 ABa、ABp、EMS、P2）的最后一帧（即 CShaper Supplementary Data 2 定义的 AB2 最末帧，对应 Standard Dataset 1 第 1 帧）记为 t = 0；早于此帧的 2 细胞及 4 细胞前段帧全部保留，t_min 为负`（待作者确认）。
- **第 2 节第 4 条（分裂时刻）**，改为：`取 0.5 × (t_mother_end + min(t_d1_birth, t_d2_birth))，单位分钟（17 个 CShaper 胚胎实测两子细胞均同帧且紧接母细胞末帧出生，即 (mother_end_frame + 0.5 - frame_t0) × dt_min）`。
- **第 4 节全部表格坐标列及 `transforms/SampleXX.json`**，改为统一使用右手系顺序 `ap, lr, dv`（`R` 映射 `SegCell → [ap, lr, dv]`，`det(R) = +1`），并在 `transforms/SampleXX.json` 增加 `origin_seg_fg_um`、`origin_nuc4_offset_um` 与 `eggshell_ellipsoid`（中心、半轴长、拟合源帧）。
- **第 4 节 `trajectories.csv`**，改为把 `lost` 更名为 `seg_lost`（注明含义为 `SegCell` 膜分割丢失而非 CD 核丢失）。
- **第 4 节 `cells.csv`**，改为补加 `birth_observed`, `birth_t_min`, `end_t_min`, `cycle_min`, `depth_in_founder`。
- **第 4 节 `events.csv`**，改为补加 `mother_end_frame`, `d1_birth_frame`, `d2_birth_frame`, `mother_founder`, `mother_generation`, `d1_letter`, `d2_letter`, `mother_end_seg_lost`, `d1_birth_seg_lost`, `d2_birth_seg_lost`。
- **第 4 节 `standard_ds1/frame_NN.csv`**，改为列序 `embryo, frame_idx, imaging_group, cell, ap, lr, dv`。

---

## Q3 验收条件（第 5 节）

**结论：有条件同意**

大部分验收条件具体可检，但经 17 个胚胎全量实测，发现 **2 处条件过严/必然报错** 和 **4 处条件过松会放过严重 bug**：

### 过严或不切实际的条件
1. **T3 "残差在中位数 2 倍以上的胚胎或帧要列出来"在帧级必然大面积误报** `[已核]`：
   - 实测全 17 胚胎 T3 仿射配准（每 10 帧 + 末帧，剔除 `LostCell`）：胚胎级 RMS 分布极稳，为 **`0.704–0.818 µm`（中位数 `0.784 µm`，2 倍阈值 = `1.568 µm`，0 个胚胎超标）**；
   - 但**全部 17/17 个胚胎的早期帧（`f001–f021`）帧级 RMS 均高达 `1.88–5.70 µm`**（`Sample05 f001 = 5.70 µm` 达中位数的 7.3 倍、`Sample06 f001 = 5.40 µm`、`Sample20 f001 = 4.88 µm`）。原因是早期 2–8 细胞直径 ~20 µm、核在胞质中天然偏心，而全局中位数被后期数百个直径 ~5 µm 的小细胞主导。如果不按发育阶段/细胞数分层，每个胚胎都会列出一长串早期正常帧。
2. **T4 "只用旋转 det=+1 且符号和 Standard Dataset 1 一致"** `[已核]`：在当前 `(ap, dv, lr)` 顺序下对 17/17 胚胎不可满足（见 Q2）；改用 `(ap, lr, dv)` 后 17/17 可全部通过。

### 过松（可能漏掉 bug）的条件
1. **T3 缺少行列式正负与轴尺度/轴映射验收** `[已核]`：若代码误按 `(X, Y, Z)` 顺序读取实际为 `(Z, X, Y)` 的 CD 文件，最小二乘仿射照样能拟合出低残差，却得到错误轴映射或镜像矩阵。应加硬检查：17/17 胚胎 `det(A) > 0`（实测 `+0.00316..+0.00322`），尺度 `s_x, s_y ∈ [0.085, 0.092] µm`、`s_z ∈ [0.39, 0.43] µm`，且主轴对应关系跨 17 胚胎一致（实测均为 `X→+d1, Y→+d0, Z→-d2`）。
2. **T4 缺少正交性、手性定量方向和 SD1 交叉验证定量门控** `[已核]`：
   - "交叉验证的差值进报告"太松：即便把 `dv` 或 `lr` 反号，把大差值写进报告也能"满足验收"；须加硬门槛：正交误差 `||R^T R - I||_F < 1e-6`、`det(R) = +1 ± 1e-6`；6–8 细胞期 `ABal - ABar` 与 `ABpl - ABpr` 的 `lr` 分量 **17/17 胚胎全部为负**；4 细胞期与 `Standard Dataset 1` 第 1 帧三轴符号 **100% 一致**，且去缩放后 4 细胞 RMSD 中位数 < `2.0 µm`（有超限胚胎须专项排查）。
3. **T5 缺少表间完整性不变量测试** `[已核]`：应加自动化断言：无重复 `(embryo, cell, frame)`；`trajectories.csv` 总行数严格等于 17 个原始 CD 数据行数总和（防漏读）；`cells.csv` 中 `end_reason == 'divided'` 的条目数严格等于 `events.csv` 行数；每条 `events` 记录的 `d1`/`d2` 均存在于 `cells.csv` 且 `mother` 字段一致。另外对第 1 帧细胞数核对，应直接写明已知 `Sample05/06/11/20` 因胞质分裂滞后导致 CD=4 细胞而 TPCell=3 细胞，验收改为核对滞后仅 1–2 帧。
4. **T7 只验了 `ap` 一轴，漏验 `dv` 和 `lr`** `[推论]`：仅检查 `ABa ≈ -15.0, P2 ≈ +19.1` 查不出把 `dv` 与 `lr` 读反的 bug。须加验 `dv`（`ABp > 0 > EMS`）与 `lr` 的均值/标准差、46 胚胎覆盖 `Sample04–49` 无缺失，以及 46 胚胎成像参数表三组人数核对（`04–20`: 17 个；`21–25, 34–39`: 11 个；`26–33, 40–49`: 18 个，合计 46 个 `[已核]` 查 `Supplementary Data 1`）。
5. **T6 跳变阈值对后期小细胞偏松** `[已核]`：实测 17 个胚胎全量只有 **9 次**相邻帧位移 `> 5 µm`（其中 8 次是早期 `P2` 正常快速迁移、1 次是 `ABpl`，最大 `6.52 µm`），后期小细胞（直径 ~4–5 µm）若有 `3–4 µm` 追踪跳变会完全漏网。建议保留 `> 5 µm` 清单，同时补报按细胞数分层的 99% 分位步长或 `> 1.5 × R_cell` 的相对跳变。

**具体修改建议**：
- **第 5 节 T3 验收**，改为：`17 个胚胎全部拟合成功且 det(A) > 0、s_x/s_y ∈ [0.085, 0.092] µm、s_z ∈ [0.39, 0.43] µm、主轴映射跨胚胎一致；胚胎级 RMS 超过 17 胚胎中位数 2 倍者标出；帧级改按发育阶段（如细胞数分箱 <16 / 16–64 / 64–180 / >180）各自的中位数 2 倍或除以等效细胞半径后的相对残差标出异常帧`。
- **第 5 节 T4 验收**，改为：`17 个胚胎的 R 均满足 ||R^T R - I||_F < 1e-6 且 det(R) = +1 ± 1e-6（右手系 [ap, lr, dv]）；6–8 细胞期 ABal - ABar 与 ABpl - ABpr 的 lr 分量 17/17 为负；与 Standard Dataset 1 第 1 帧在 t = 0 对比时三轴解剖符号 100% 一致，去缩放后 4 细胞 RMSD 中位数 < 2.0 µm`。
- **第 5 节 T5 验收**，改为增加四条不变量断言（无重复键、总行数守恒、`divided` 计数与 `events.csv` 严格一致、外键完整），并注明 `Sample05/06/11/20` 首帧 CD=4 vs TPCell=3 为正常 1 帧胞质分裂滞后。
- **第 5 节 T6**，改为在 `> 5 µm` 清单外，补充每胚胎按阶段分层的相邻帧步长 99% 分位统计。
- **第 5 节 T7 验收**，改为同时验证 `WorkSpace_Dataset_1.mat` 的 `ap`、`dv`（`ABp > 0 > EMS`）、`lr` 三轴均值与标准差、46 胚胎 ID 完整（`Sample04–49`），以及成像参数表三组计数 `17 + 11 + 18 = 46`。
- **第 5 节 T9 验收**，改为补充断言：排除 7 个 `冲突文件` 后恰好核对 150 帧，报告同一细胞跨帧多标签冲突数（抽查 10 帧已核为 0 `[已核]`）。

---

## Q4 T8 的 13 项统计口径

**结论：反对**

按现有文字，把 T8 交给两位独立实现方，在 17 个胚胎上实测有 **8 项以上会算出明显不同的数字**（以下全部在 17 个 `CDSample04–20.txt` 上按多套合理口径实跑验证 `[已核]`）：

| 编号 | 歧义点 | 实测口径差异 `[已核]` | 建议锁定的唯一口径 |
|---|---|---|---|
| **a** | 汇总层级（事件均值 vs 中位数 vs 先按胚胎平均） | 事件均值 `2.099 µm` vs 中位数 `2.055 µm` | 每次分裂取两子细胞到母细胞末位置距离均值，同时报全事件中位/均值与 17 胚胎均值 ± SD |
| **b** | **"一个细胞周期内"是否剔除左右截尾细胞** | 全细胞（`n=14,168`）：中位 **`3.81 µm`**, max **`21.38 µm`**；仅完整周期（`n=6,988`）：中位 **`4.89 µm`**, max **`17.23 µm`**（差 **28%**！） | 主口径仅取完整周期（`birth_observed=True` 且 `end_reason='divided'`），同时单列全细胞值以解释为何 v0.1 最大值是 `21.6 µm` |
| **c** | 时间零点、采样时刻列表、容差、以及是否每帧去质心 | `t=0`: `t_first` **`4.86 µm`** vs `t_last` **`1.87 µm`**；`t=175 min`: 固定原点 **`4.29 µm`** vs 每帧去质心 **`3.31 µm`**（差 ~1.0 µm） | 锁死时刻点（如 `[0, 30, 60, 100, 140, 175]` min，取最接近帧且 `|Δt| ≤ 1.5 min`）；明确**固定体轴原点**为主口径（与后续开环模型一致），另附去质心参考值 |
| **d** | **向量定义**：母→子 `(p_d - p_m)` 还是姐妹 `(p_d2 - p_d1)`？原始坐标是否缩放？最小胚胎数？ | `(p_d - p_m)`：原始 `0.116` → 对齐 **`0.902`（中位 `0.916`）**；`(p_d2 - p_d1)`：原始 `0.102` → 对齐 **`0.956`（中位 `0.964`）** | 锁定为姐妹分离单位向量 `(p_d2 - p_d1)/||·||`（按母细胞、出现在 $\ge 10$ 胚胎者取均值/中位数），并列报母→子向量结果；"原始坐标"明确为未对齐的 `CD (X, Y, Z)` 与 T3 后未旋转 `SegCell` 两种 |
| **e / f / g / h** | **(1) `d/v` 字母序反号陷阱**：`events.csv` 按字母序排 `d1, d2`，则 `a<p, l<r, d<v`——但 SD1 中背 `d` 为正、腹 `v` 为负，直接用 `p(d2)-p(d1)` 会把 `d/v` 全算反！<br>(2) **`h` 有符号角 vs 无符号角**：`dv` 轴上差 **17.8%**（`77.8%` vs `60.0%`）！<br>(3) 事件池化 vs 母细胞等权；是否限 $\ge 10$ 胚胎 | 全量 6,982 次带字母分裂：`e=0.9827`（`ap 0.9885, lr 0.8176, dv 0.6444`），`f=0.8223`（`ap 0.8353, lr 0.3378, dv 0.4444`）；`h` 整体有符号 `20.28%` vs 无符号 `20.14%`，但 `dv` 轴 `77.78%` vs `60.00%` | 明确定义带方向向量 **`v = p(d_pos) - p(d_neg)`**：`ap` 取 `p - a`、`lr` 取 `r - l`、**`dv` 取 `d - v`**（与 `+ap, +lr, +dv` 同向！）；`e` 为 `v_k > 0` 比例，`f` 为 `argmax_j |v_j| == k` 比例（报全量池化与按轴明细）；`h` 明确主口径为**有符号夹角 `arccos(v_hat_k) > 45°`**（将符号翻转细胞纳入误导子集），另附无符号轴角 `arccos|v_hat_k| > 45°`；`g` 明确列出 `n_embryos ≥ 10` 且 `e < 0.5` 或 `f < 0.5` 的母细胞及其 `n, axis, e, f, median_signed_angle` |
| **i** | **完全缺失数学公式**："用每个胚胎自己的姐妹向量估体轴"未说明如何平均、是否单位化、如何正交化 | 不给公式两方必然做出不同旋转矩阵 | 写死估计器：对每个胚胎，分别计算全部 `a/p`、`l/r`、`d/v` 姐妹单位向量（`p-a`, `r-l`, `d-v`）的均值 `m_ap, m_lr, m_dv`，将 `M = [m_ap; m_lr; m_dv]` 通过 Kabsch/极分解投影到最近的 `SO(3)` 矩阵 `R_sis = U diag(1, 1, det(UV^T)) V^T`（避免 Gram-Schmidt 对三轴顺序敏感），再用 `R_sis` 重算 `e, f, h` 并解释差异；同时按 v1.1 第 3.2 节说明这回答的是"全局字母对齐上限"而非局部组织弯曲 |
| **j / k** | **(1) `j` 线性 `ΔT` vs `log ΔT` vs z-score、细胞全集**<br>**(2) `k` 去均值范围导致 0.28 巨大鸿沟**：只去细胞均值（含胚胎整体速度）还是双中心化（去细胞均值 + 胚胎整体速度）？ | `j`（17 胚胎共有完整周期 `n=366` 细胞）：线性列中心化 `50.82%`、log 列中心化 `50.36%`、z-score `49.33%`；<br>`k`（`n=178` 对共有姐妹）：**仅列中心化 `r = 0.747`（log `0.751`）** vs **双中心化 `r = 0.487`（log `0.467`）**！ | 统一细胞集合为 17 胚胎共有完整周期细胞（`birth_observed=True` 且 `end_reason='divided'`）；`j` 同时报线性 `ΔT` 与 `log ΔT`（对应 v1.1 第 3.3 节模型）仅去细胞均值（列中心化）的 SVD PC1 方差占比；**`k` 明确拆成两项都报**：`k1` 仅去细胞均值（反映总同步性，含胚胎速度因子）、`k2` 双中心化同时减去胚胎行均值（反映剔除整体快慢后的纯姐妹相关） |
| **l / m** | **(1) 细胞全集未定**<br>**(2) 同帧并列（`t_i == t_j`）算不算换序/稳定？**<br>**(3) 中位时刻相同时的排序打破规则未定** | 17 胚胎共有分裂母细胞（`C = 370`）：<br>`l` 严格反序 **`91.9%`** vs 反序或并列 **`96.5%`**；<br>`m` 17 胚胎全部严格同向（无并列）**`86.3%`** vs 仅无严格反序（允许并列）**`89.2%`** | 明确集合为 17 胚胎共有分裂母细胞；`l` 按 `(median_t_div, mean_t_div, mother_name)` 升序排列后，定义换序为**严格反序**（存在至少 1 个胚胎 `t_i > t_{i+1}`），另附"反序或并列"值；`m` 明确主口径为**全部 17 胚胎严格一致**（全 `<` 或全 `>`），另附"允许并列、无严格反序"值 |

**具体修改建议**：
- **第 5 节 T8 表格与正文**，改为按上表"建议锁定的唯一口径"逐条补全公式、细胞子集过滤条件、`d-v` 符号规则、Kabsch `R_sis` 估计式、`k1/k2` 双口径，以及 `l/m` 的并列处理和排序打破键。

---

## Q5 风险和遗漏

**结论：有条件同意**

把模型、基线、CMap、未批准下载挡在 M0 之外非常明智，按此范围 1 周（2026-11-25 起）内可顺利交付。需要注意 4 处工期/工程风险与 2 处 M0/M1 边界优化：

1. **依赖清单遗漏与第 6 节禁令冲突（会直接卡住实现方）** `[已核]`：
   - T6 要求生成每胚胎一页的质量控制图（"图片放在 `runs/` 下"），但第 3 节允许的依赖只有 `numpy, scipy, pandas, h5py, nibabel, pyyaml, pytest`，**未列 `matplotlib`**；T7 若程序化读取 `Supplementary Data 1.xlsx`，还缺 **`openpyxl`**；而第 6 节第 5 条规定"想引入第 3 节以外的依赖要先问"。必须在 v1.0 直接把 `matplotlib` 和 `openpyxl` 写进第 3 节。
2. **本机环境与 `h5py` 安装风险** `[已核]`：
   - 核查本机 CHACAM `.venv`（Python 3.13.1）、`/opt/homebrew/bin/python3`（3.13.1）与 `/usr/bin/python3`（3.9.6），目前均未安装 `h5py` 与 `nibabel`。在 macOS Apple Silicon 上新建虚拟环境时，建议优先用 `Python 3.11/3.12` 或先确认 `h5py`/`nibabel` 均有预编译 binary wheel，避免因源码编译 HDF5 浪费半天。
3. **`run_manifest.json` 路径未约定** `[推论]`：
   - 第 3 节要求每个脚本写 `run_manifest.json`，但未规定文件名和目录，多个入口脚本直接写到同一路径会互相覆盖。建议约定为 `runs/<script_stem>/<YYYYMMDD_HHMMSS>_manifest.json`（并在 `data/derived/manifests/<script_stem>.json` 留一份最新快照供报告引用）。
4. **`Standard Dataset 1` 29 GB 下载审批与 M1 衔接风险** `[推论]`：
   - v1.1 第 12 节把"Standard Dataset 核位置 CSV"排在第 1 周 M0 交付，而本说明 T7 明智地只把"第 1 个文件验证 + 批处理脚本无网测试"作 M0 硬门槛，避免下载限流拖爆 M0。但第 2 周 M1 需要用 46 胚胎做变异性评测——如果等 M0 审查完才申请审批 29 GB 下载，第 2 周会直接空转。建议在 M0 开工时就请作者一次性预批：只要 T7 无网测试与第 1 个文件校验通过，即在第 1 周后半段后台执行 53 文件的"逐个下载→提取→校验→即删"流水线（同时须检查 Google Drive 批量下载工具如 `gdown`/`rclone` 的限流重试与断点续传逻辑）。
5. **M0 与 M1 的任务边界** `[推论]`：
   - **建议前移至 M0 的轻量产物**：(a) 在 `transforms/SampleXX.json` 顺手写入每个胚胎的**卵壳椭球几何参数**（由 `SegCell` 前景直接拟合），供 M1 卵壳越界率评测和 M2 组 C 使用，免得 M1 再写一套 `SegCell` 扫描；(b) 可选顺手输出全帧 `SegCell` 膜质心（`data/derived/membrane_centroids.csv`，17 胚胎约 2,800 帧多进程解码仅 ~30 秒），让 M1 零成本完成 v1.1 D3 要求的"CD 核坐标 vs 膜质心"对比（`SegNuc` 需另下，待批准后在 M1/M2 补比）。
   - **保持在 M1 的**：基线 `L0–L2`、刻板性审计、评测套件、终点登记、`CMap` 与 `SegNuc` 下载，边界清晰合理。
   - **与 v1.1 同步说明**：v1.1 第 4.4 节第 3 条（CD 第 1 帧细胞数）与第 5 节第 5 条（`LostNucleusRatio` 本机不存在）已在本次核实清楚，M0 报告 T9 逐条勾掉即可。

**具体修改建议**：
- **第 3 节（环境与运行清单）**，改为：依赖清单补充 `matplotlib` 和 `openpyxl`；明确运行清单写入 `runs/<script_stem>/<timestamp>_manifest.json` 并复制最新份到 `data/derived/manifests/<script_stem>.json`。
- **第 5 节 T7（批处理脚本）**，改为补充要求：批处理下载脚本须支持断点续传（跳过已生成且通过校验的 `frame_NN.csv`）、重试退避，并记录每个 `.mat` 删除前的 SHA256 与提取后的 CSV SHA256。
- **第 5 节 T3/T4（或新增轻量附产物）**，改为：在 `transforms/SampleXX.json` 增加每个胚胎的卵壳椭球拟合参数；可选输出 `data/derived/membrane_centroids.csv` 以衔接 v1.1 D3 坐标比较。

---

## 需要作者决定的事

1. **时间零点 `t = 0` 是否由"4 细胞期首帧"改为"`AB2` 最末帧（4 细胞期终点）"？**（v1.1 第 5 节第 3 条原写"以 4 细胞期起点为 0"，但实测 11/17 个胚胎在 4 细胞中途开始拍摄，首帧左截尾引入约 10 分钟相位漂移且与 `Standard Dataset 1` 第 1 帧错位；改为 `AB2` 最末帧可把 `t=0` RMSD 从 `4.86 µm` 降至 `1.87 µm`、`MS` 分裂时间标准差缩小 3.2 倍，并与 CShaper 论文 `Supplementary Data 2` 严格对齐。**建议同意修改。**）
2. **`Standard Dataset 1` 其余 53 个 `.mat` 文件（总传输约 29 GB，逐个下载提取即删、本地峰值占 ~0.5 GB）是否预批在 M0 的 T7 单元测试与第 1 个文件校验通过后即可运行？**（预批后第 1 周后半段即可后台跑完，避免第 2 周 M1 因等待下载而延期。）
3. **`LostCell` 标出的细胞（占 CD 行数 7.98%，100% 均有有效 CD 核坐标，仅缺失 `SegCell` 膜分割）在后续 Level 1（M1/M2）训练和评测中是否保留？**（v1.1 第 5 节第 5 条原写"缺失的细胞不进损失"，M0 将如实输出 `seg_lost` 标记；**建议仅在 T3 配准与 Level 2 膜任务中剔除，Level 1 核任务保留这些有效核点**。）
