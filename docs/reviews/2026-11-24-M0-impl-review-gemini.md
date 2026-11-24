# M0 实现审查意见（Gemini）

- **审查方**：Gemini（Google Antigravity，独立审计会话，非本次 M0 实施会话 Gemini-Neon）
- **日期**：2026-11-24
- **审查对象**：
  - 分支 `main`（`bbaada2`）与 `m0-data`（代码与测试 `061635d`，报告 `4cebbc6`）
  - 报告：`docs/reports/2026-11-24-M0-report-gemini.md`、`docs/reports/2026-11-24-M0-qc-gemini.md`
  - 实施方简报
- **依据**：`docs/plans/2026-11-24-M0-data-spec-v1.0-claude.md`、`docs/reviews/2026-11-24-M0-impl-review-request-claude.md`

---

## 0. 总结

- **总体结论**：**有条件通过**。
- M0 核心工程实现质量扎实：全新 Python 3.11.15 虚拟环境 `pip install -e . && pytest -v` 实测 **34/34 通过（0 跳过）**；独立选取 `Sample04` + `Sample15` 重跑 T3–T5 全部 **6 项产物字节级 SHA256 一致**；报告 §9 的 **25/25** 个 `data/derived/` 文件哈希全吻合；无镜像、手性 17/17 通过、0 硬编码本机路径。
- **需修正项**（均非阻断主体数据，建议在合并 / 跑 29 GB 批处理前修正）：
  1. `docs/reports/2026-11-24-M0-report-gemini.md` §6.4 对 T8(i) `R_sis` ~40° 偏角的归因写错（实为 `m_lr` 偏向 `+dv`，不是 `m_dv` 被拉偏），且仅 2/17 胚胎入组，结论应弱化；
  2. `scripts/batch_standard_ds1.py` 与 `src/embryo4d/io/standard_ds1.py` 在正式跑 53 文件（~29 GB）下载前应补齐：删 `.mat` 前无损缓存原始核坐标 `.npz`，以及 Google Drive 大文件确认/HTML 响应拦截；
  3. `docs/reports/2026-11-24-M0-report-gemini.md` §7.1（T9）中未经文献核验的生物学表述应补来源或改标 `[推论]`；
  4. `scripts/run_qc.py` 的 `dirty=True` 自产脏状态与 `_find_latest_frame_residuals` 误读子集运行的小隐患建议一并修补。

---

## 1. 第 2.1 节：任务说明第 7 节的标准核对

### 2.1 #1 新环境安装与 `pytest`
- **结论**：**通过**
- **理由**：
  - `[已核]` 在临时目录 `/tmp/m0_audit_*` 使用 `/opt/homebrew/bin/python3.11`（Python 3.11.15）新建全新虚拟环境，执行 `pip install -e .` 与 `pytest -v`，输出 **`34 passed in 45.90s`**（0 failed, 0 skipped）。
  - `[已核]` 核查 `pyproject.toml`，依赖恰好为规范第 3 节允许的 9 个包（`numpy, scipy, pandas, h5py, nibabel, pyyaml, matplotlib, openpyxl, pytest`），未引入 PyTorch 或额外包。
  - `[已核]` 核查 `git show --stat bbaada2 / 061635d / 4cebbc6` 与 `git ls-files`：`main` 仅含仓库骨架、`docs/`、`Author's initial idea.docx` 与 `tests/test_smoke.py`；`m0-data` 未将 `data/`、`runs/`、`configs/paths.local.yaml`、`*.nii.gz`、`*.mat`、`.venv/` 入库。
  - `[已核]` 简报中有一处小笔误：写“7 个入口脚本”，但紧接着列出 8 个并括注“共 8 个脚本”（实际为 8 个脚本，其中 7 个已产出 `runs/<脚本>/<时间戳>/manifest.json`，第 8 个 `batch_standard_ds1.py` 按约定未跑远程下载）。

### 2.1 #2 独立重跑 T3–T5（非 Sample04/05 组合）与哈希核对
- **结论**：**通过**
- **理由**：
  - `[已核]` 避开实施方自查的 `Sample05`，独立选取 **`Sample04`**（1 帧 4 细胞边界情况）和 **`Sample15`**（2 细胞起拍且 `ABa/ABp` 不同步分裂），在隔离临时目录（使用临时 YAML 将 `derived_dir`/`runs_dir` 指向 `/tmp`，不污染仓库）执行 `scripts/run_registration.py --embryos Sample04 Sample15` 与 `scripts/build_tables.py --embryos Sample04 Sample15`，与 `data/derived/` 做字节级 SHA256 比对：
    - `transforms/Sample04.json`：`4b78a3109ec92769...` **完全一致**；
    - `transforms/Sample15.json`：`f67548e2bcbd7e60...` **完全一致**；
    - `seg_centroids.csv`、`trajectories.csv`、`cells.csv`、`events.csv` 中 `Sample04 + Sample15` 切片的 SHA256 **4/4 字节级完全一致**。
  - `[已核]` 核对 `docs/reports/2026-11-24-M0-report-gemini.md` 第 9 节列出的全部 **25 个** `data/derived/` 派生文件大小与 SHA256：**25/25 逐字节吻合**，且 `data/derived/` 中无清单外多余文件。

### 2.1 #3 抽查 T8 口径（重点 c、d、h、l）
- **结论**：**通过**（代码口径与规范逐字一致；报告 §6.4 对 `i` 的文字解释错误另见 2.2 #2）
- **理由**：
  - `[已核]` 逐行审查 `src/embryo4d/qc/t8_metrics.py` 与 `scripts/run_t8_metrics.py`，并用独立 Python 脚本直接读取 `data/derived/*.csv` 重算核对：
    - **`c`**：`t = 0, 10, 20, ...` 直至出席胚胎 `< 10`；最近帧容差 `≤ 0.7 min`；取全部出席胚胎共有细胞；不插值；逐对 RMSD 取中位数；另报每帧减去全部核质心。独立脚本在 `t = 0, 60, 130, 190 min` 算得固定原点 / 去质心 RMSD 依次为 `1.9461/1.7232`、`4.0710/3.4557`、`4.6994/4.0810`、`4.2677/3.0791 µm`，与 `runs/run_t8_metrics/20261124_135445/t8_metrics.json` 及报告表 6.2 **逐位一致**。
    - **`d`**：母→子单位向量、`≥ 10` 胚胎、跨胚胎平均向量长度、对子细胞取中位数为主（另报均值）；“对齐前”采用 `ub @ rot` 精确还原 T3 后未旋转的 `SegCell` 物理坐标（因 `p_body = (p_seg - o) @ R.T` 且 `R` 正交，`delta_body @ R = delta_seg` 数学精确）。另报姐妹向量纳入了 4 个无方向字母创始母细胞（`n = 388` vs 仅带字母 `384`），实测中位数仅差 `0.0001`（`0.9642` vs `0.9641`），无实质影响。
    - **`e / f / g / h`**：`positive_sister_vectors` 显式区分 `d - v`（非 `d2 - d1`），`e` 判严格 `> 0`，`f` 判严格大于另两轴（并列算错），`h` 以无向折角 `arccos(|v̂_k|) > 45°` 为主口径、有向角 `arccos(v̂_k) > 45°` 为另报，与规范逐字一致。
    - **`l / m`**：共有母细胞 `n = 370`，按 `(median, mean, mother)` 升序；`l` 严格反序 `346/369 = 93.77%`（另报反序或同时刻 `96.75%`），`m` 严格一致 `58,912/68,265 = 86.30%`（另报允许同时刻 `89.18%`）。独立脚本证实 `93.77%` 相对早期探索脚本 `91.33%–92.1%` 的上浮确因规范锁定了 `(median, mean, name)` 并列打破规则所致。

### 2.1 #4 T4 无镜像、手性与符号检查
- **结论**：**通过**
- **理由**：
  - `[已核]` 核查 `src/embryo4d/registration/body_axes.py` 与全部 17 份 `data/derived/transforms/Sample04..20.json`：
    - 构造式为 `e_ap = unit(P2 − ABa)`、`e_dv = unit(orth(ABp − EMS))`、`e_lr = e_dv × e_ap`，`R = [e_ap; e_lr; e_dv]`，体轴坐标 `= (seg - origin) @ R.T`，全程无任何翻转或镜像；
    - 17/17 胚胎 `‖RᵀR − I‖_F ≤ 4.2e-16 < 1e-6`、`det(R) = +1.000000`；
    - 17/17 手性检查 `lr(ABar) − lr(ABal) ∈ [+2.99, +4.61] µm`、`lr(ABpr) − lr(ABpl) ∈ [+4.68, +5.95] µm` 全部严格为正；
    - 17/17 `t0` 帧上 `ABa.ap < 0, P2.ap > 0, EMS.dv < 0, ABp.dv > 0` 且与 `Standard Dataset 1` 第 1 帧符号一致，去缩放 RMSD 中位数 `0.725 µm`（最大 `1.863 < 2.0 µm`）；
    - 17/17 T3 仿射行列式均为正（`+0.003166 .. +0.003226`），尺度均落在 `[0.081, 0.099]` / `[0.36, 0.48]` 合理范围。

### 2.1 #5 五条表间不变量测试
- **结论**：**通过**
- **理由**：
  - `[已核]` 核查 `scripts/build_tables.py`（L195–L207）与 `tests/test_t8_and_invariants.py`（L127–L148）：全部 5 条不变量（无重复 `(embryo, cell, frame)`、`trajectories.csv` 行数等于 17 个原始 CD 行数之和 `425,236`、`end_reason == divided` 计数等于 `events.csv` 行数 `7,052`、事件两子细胞在 `cells.csv` 外键及 `mother` 一致、两子细胞 `birth_frame` 相同）均已写成自动化断言且全量通过。
  - `[已核]` 核查全部 6 张规范第 4 节 CSV（`trajectories.csv`, `seg_centroids.csv`, `cells.csv`, `events.csv`, `lineage_reference.csv`, `standard_ds1/frame_01.csv`）的列名与列序，**6/6 与规范完全一致**。

### 2.1 #6 T10 参考谱系树的合并规则与 5 项检查（首次审查）
- **结论**：**有条件通过**
- **理由**：
  - `[已核]` 审查 `src/embryo4d/events/lineage.py`（L373–L501）、`scripts/build_lineage_reference.py`、`data/derived/lineage_reference.csv` 与 `runs/build_lineage_reference/20261124_135443/t10_lineage_summary.json`：
    - 合并统计准确：共 `1,242` 个唯一细胞名，`744` 个在全 17 胚胎出现，`620` 个至少分裂 1 次，`370` 个全 17 胚胎分裂，`56` 次提前消失；`n_divided + n_ended_early ≤ n_present`、`div_t_min_n == n_divided`、`cycle_min_n ≤ n_divided` 全部 **0 违规**；
    - 检查 1（0 冲突）、检查 2（0 违规）、检查 3（0 缺失）均真实执行且全部通过；
    - 合并规则清晰：`ABa/ABp/EMS/P2` 从 2 细胞起拍的 `Sample07, 15` 获得了实际观察到的 `mother`/`sister`，仅 `AB` 与 `P1` 因 17 胚胎均无 `P0` 而为空。
  - **首次审查指出的 3 处结构与数据注意点**：
    1. **检查 4 存在轻微结构性循环** `[已核]`：因 CShaper CD 文件本身没有父指针列，`build_embryo_cells_and_events`（`lineage.py` L204–L207）在建 `events.csv` 时已按 `parse_cell_name(cell).inferred_mother` 归属母子，所以检查 4 实际上只会报未观测到母细胞的根细胞（`AB`, `P1`），真正独立起防错检验作用的是检查 1 和检查 2。代码逻辑无误，但报告 §8.2 应注明这一结构限制，避免读者把“1,240/1,242 一致”误解为独立来源交叉验证。
    2. **3 个 Sample04 `Death` 细胞在其他胚胎出现分裂** `[已核]`：核查 `t10_lineage_summary.json`（L112–L237），`ABalppaapa`（`n_divided=1, n_ended_early=1`）、`ABaraaaapp`（`n_divided=1, n_ended_early=2`）、`ABprpppapp`（`n_divided=1, n_ended_early=2`）在 Sample04 均标为 `fate_H = Death`，却在 17 胚胎中各有 1 例分裂记录。这不要求 M0 改数据，但对 M1 至关重要：**M1 不能把 `lineage_reference.csv` 里 `n_divided > 0` 简单当成“必然分裂”，须结合 `n_divided / n_present` 比例与截尾校正**。
    3. **防御性边界处理** `[已核]`：`build_lineage_reference`（`lineage.py` L423）直接调用 `parse_cell_name(cell)` 未捕获 `ValueError`（当前 17 胚胎 0 未知细胞名故安全，若将来扩展到含非标准命名的外部数据会崩溃）。
- **修改建议**：
  - `src/embryo4d/events/lineage.py`，函数 `build_lineage_reference`（第 423 行），改为捕获 `ValueError` 并回退到空元数据（与 `build_embryo_cells_and_events` L176–L187 保持一致）。
  - `docs/reports/2026-11-24-M0-report-gemini.md`，第 8.2 节，改为补充注明检查 4 依赖 CD 命名建事件表故主要检出缺失根细胞，并在检查 5 下附注上述 3 个 `Death` 类细胞各有 `n_divided = 1` 的现象供 M1 参考。

---

## 2. 第 2.2 节：对 Claude 所提 7 个问题的逐项判断

### 2.2 #1 T4 第 8 步 PCA 物理轴对应关系
- **结论**：**通过（物理结论成立）**
- **理由**：`[已核]` 核查 `src/embryo4d/registration/body_axes.py`（L171–L241）与 `Sample04..20.json` 中 `drift` 字段的 `pc_stds_um`：`t = 120 min` 时 17 个胚胎三主轴标准差稳定为约 `12.5 / 8.2 / 4.2 µm`，压片沿左右轴（LR）压缩，因此 `PC1 ≈ e_ap`、`PC2 ≈ e_dv`、`PC3 ≈ e_lr`（中位漂移均仅 `2°–3°`），而 `PC3 vs e_dv` 接近 `88°` 正是正交轴的表现。Claude 已在 `M0-data-spec-v1.0` 第 275 行加勘误，实施方在报告中同时保留了原列与物理对应三列，处理得当。

### 2.2 #2 T8(i) `R_sis` 结论过强（并揪出归因错误）
- **结论**：**不通过（需修改报告 §6.1 表中 `i` 行与 §6.4）**
- **理由**：
  - `[已核]` 独立重算 `Sample05`、`Sample06` 的三行均值矩阵 `M = [m_ap; m_lr; m_dv]`：
    - `Sample05`（`n_dv=6`）：`m_ap = [0.839, -0.029, -0.048]`、`m_lr = [0.292, 0.336, 0.615]`、`m_dv = [0.010, 0.020, 0.357]`；
    - `Sample06`（`n_dv=10`）：`m_ap = [0.815, -0.033, -0.122]`、`m_lr = [0.285, 0.324, 0.427]`、`m_dv = [0.023, 0.038, 0.275]`。
  - 由此证明报告 §6.4 的物理归因**写错了**：`m_dv` 几乎完全沿 `+dv`（仅偏 `3.7°` / `9.1°`），并未被拉偏 40°；真正把 `R_sis` 绕 AP 轴拉偏 `42.57°` / `37.47°` 的是 **`m_lr`**——12–16 次 `l/r` 分裂（如 `ABa/ABp/Ea` 等）在 `+dv` 方向分量大于 `+lr` 分量，导致 `m_lr` 本身向 `+dv` 严重倾斜，同时 `‖m_lr‖ ≈ 0.76` 远大于受 `Caapp` 反号抵消后的 `‖m_dv‖ ≈ 0.36`，SVD 投影被迫折中旋转了 `(lr, dv)` 平面。
  - `[推论]` 仅 2/17 胚胎满足入组门槛，确实不能得出“证实 ~20% 强斜分裂不是全局轴误差”的强结论。建议：**M0 报告如实改为“仅 2/17 胚胎满足门槛，信息不足以支撑跨胚胎敏感性结论”，并更正 40° 偏角的真实成因（`m_lr` 的强 DV 斜分与 `‖m_dv‖` 偏弱）**；如 M1 仍需敏感性检验，可改用仅由 4 细胞创始轴 vs 全胚胎 `a/p` 分裂主轴对照，不再依赖稀疏 `d/v` 分裂。
- **修改建议**：
  - `docs/reports/2026-11-24-M0-report-gemini.md`，第 6.1 节表 `i` 行与第 6.4 节，改为说明 `m_dv` 本身仅偏 `3.7°–9.1°`、40° 旋转主因是 `m_lr` 带有强 `+dv` 斜分量且模长大于被 `Caapp` 抵消后的 `m_dv`，并将结论改为“仅 2/17 胚胎满足门槛，本项敏感性分析信息不足”。

### 2.2 #3 T4 与 Standard Dataset 1 交叉验证中 Sample04/15/17 的 6.5°–7.6° 剩余旋转
- **结论**：**通过（解释成立，附 M1 注意事项）**
- **理由**：
  - `[已核]` 直接比对 `data/derived/standard_ds1/frame_01.csv` 与 `data/derived/trajectories.csv` 在 `t0` 帧的四核坐标：
    - `Sample04`：SD1 中 `ABa.dv = +3.21, P2.dv = -0.69` → 隐含俯仰角 **`+6.44°`**（Kabsch `7.01°`，加旋转缩放后 RMSD `0.453 µm`）；
    - `Sample15`：SD1 中 `ABa.dv = +1.63, P2.dv = -1.99` → 隐含俯仰角 **`+5.84°`**（Kabsch `6.52°`，加旋转缩放后 RMSD `0.192 µm`）；
    - `Sample17`：SD1 中 `ABa.dv = +2.51, P2.dv = -1.41` → 隐含俯仰角 **`+6.48°`**（Kabsch `7.63°`，加旋转缩放后 RMSD `0.163 µm`）；
    - 对照低角胚胎 `Sample12`：SD1 `ABa.dv = +1.10, P2.dv = +2.30` → 隐含俯仰角 `-1.97°`（Kabsch `2.11°`，RMSD `0.133 µm`）。
  - 实施方的解释完全成立。
  - `[推论]` **对 M1 变异性评测的影响**：T4 用 4 细胞核连线定轴会引入约 `3°–7°` 相对 SD1 整胚模板的胚胎间俯仰差异（在距中心 `20 µm` 的前后极处约对应 `1.0–2.4 µm` 位置差）。因此 M1 用 46 胚胎 SD1 做主张 2 变异性评测时：(a) 旋转不变的成对距离 / 能量距离不受此影响；(b) 若逐细胞坐标直接比较 17 胚胎与 46 胚胎 SD1，需说明两套坐标系的定轴口径差异，或仅在 SD1 内部比较生成分布与真实 46 胚胎分布（或在比较前对齐到同一参考架）。

### 2.2 #4 T9 生物学注释缺少引用来源
- **结论**：**有条件通过（建议修正标注）**
- **理由**：
  - `[已核]` 核查 `scripts/check_dataset_h.py`、`runs/check_dataset_h/20261124_135442/dataset_h_summary.json` 与报告 §7.1：数据统计本身（150 帧、跳过 7 冲突文件、0 前景体素差、803 细胞、0 单帧混标、0 跨帧跳标）全部准确无误；
  - 但报告 §7.1 表中的“经 Sulston 1983 经典谱系锚点核验”“`Caappv` 即 C 系唯一经典神经元 DVC”“全部为经典程序性凋亡细胞”均未给具体文献页码/表号或 WormAtlas/WormBase 查询记录，且结合 2.1 #6 查出 3 个 `Death` 类细胞在 17 胚胎中各有 1 例分裂，写成“全部为……”偏绝对。
- **修改建议**：
  - `docs/reports/2026-11-24-M0-report-gemini.md`，第 7.1 节，改为把未查原文出处的生物学归属说明标注 `[推论]`（或补充 Sulston et al., 1983 *Dev. Biol.* / WormAtlas 具体对应表），并将类 1 说明中的“全部为经典程序性凋亡细胞”改为客观表述（如“以经典凋亡细胞为主，20 个细胞中有 19 个在 17 胚胎观测到提前消失，其中 3 个在个别胚胎仍出现 1 次分裂”）。

### 2.2 #5 T8(c) 固定原点比去质心高 0.5–1.0 µm 对 M1 的影响
- **结论**：**通过（M0 无需改，供 M1 登记参考）**
- **理由**：`[已核]` 报告表 6.2 在 `t = 140–210 min` 固定原点中位 RMSD `4.03–4.65 µm`，去质心 `3.02–3.74 µm`（差 `0.5–1.6 µm`），反映后期胚胎核质心相对 `t0` 膜质心存在整体平移漂移。`[推论]` M1 登记主要终点 P1（非劣效边界 $\delta = 0.25 \times \text{RMSD}_{\text{real}}$）时，**分子（模型开环点误差）与分母（真实胚胎间 RMSD）必须采用同一口径**——因 Level 1 模型在固定体轴原点下开环滚动且不事后重居中，P1 主口径的分母应取**固定原点 RMSD**，同时将去质心 RMSD 与重心偏移量作为次要诊断，拆开“整体平移误差”和“内部构型误差”。

### 2.2 #6 T3 的 2:1 未配对规律抽查
- **结论**：**通过**
- **理由**：`[已核]` 编写独立脚本抽查 `Sample04`（`unpaired_cd_non_lost = 688`, `unpaired_seg_only = 344`）和 `Sample15`（`692` vs `346`），把 `unpaired_seg_only` 中每个母细胞映射到 `events.csv` 中的 `(daughter_1, daughter_2)` 集合后，与 `unpaired_cd_non_lost` 比较结果均为 **`exact_daughter_set_match = True`**（`extra_cd = []`, `missing_cd = []`, `seg_u_not_mothers = []`）。100% 证实全部未配对非丢失细胞都是“CD 刚分裂出两子核、SegCell 仍为未裂开母细胞”的胞质分裂滞后过渡帧。

### 2.2 #7 T7 批处理脚本在正式运行 53 文件（29 GB）前的改动建议
- **结论**：**有条件通过（赞同 Claude 的 `.npz` 缓存建议，且强烈建议同时补齐 Drive 下载健壮性）**
- **理由**：
  - `[已核]` 审查 `scripts/batch_standard_ds1.py`（L26–L44）与 `src/embryo4d/io/standard_ds1.py`（L223–L336）：
    1. 现代码确实在提取 CSV 后即在 `finally` 块删除 `.mat`，若第 2–54 帧（含数百细胞，远超第 1 帧 4 细胞）触发任何解析假设失效（例如空槽位形状、NaN 编码或非 3×1 向量），必须重下 29 GB。删 `.mat` 前将 `/Dataset[0, 0]` 解出的原始核坐标数组与索引无损存成每帧小 `.npz`（仅数 MB/帧，54 帧总计远小于 0.5 GB）投入极小、收益极大，完全赞同 Claude 的建议；
    2. `make_http_downloader` 使用裸 `urllib.request.urlopen`，**未处理 Google Drive 大文件（~0.5 GB）的病毒扫描确认页**，也未校验响应头 `Content-Type`（防误把 HTML 确认页当 `.mat` 存盘，虽然随后 h5py 会报错并触发 `finally` 删文件，但会浪费全部重试次数）；
    3. 仓库内目前确实缺少“帧号 2..54 → Google Drive 文件 ID / 下载链接”的映射文件（需明确由谁从 Drive 文件夹 `1K8ch4a12CVt_TrOI91GJrDaX8ix8TuhK` 导出清单，且支持 `drive.usercontent.google.com/download?id=<ID>&export=download&confirm=t` 直链格式）。
- **修改建议**：
  - `src/embryo4d/io/standard_ds1.py`，函数 `run_sd1_batch_pipeline`（第 295–334 行），改为在删除 `.mat` 之前将 `/Dataset[0,0]` 解析出的原始 `(embryo, slot, r, c, raw_3vec)` 无损保存为 `raw_nuclei_frame_NN.npz`（放在 `data/derived/standard_ds1/raw_cache/`），并把 `.npz` 的 SHA256 记入 `batch_sha256_ledger.json`。
  - `scripts/batch_standard_ds1.py`，函数 `make_http_downloader`（第 26–44 行），改为增加对 `Content-Type` 为 `text/html` 或文件头非 HDF5 魔数（`\x89HDF\r\n\x1a\n`）的显式拦截与清晰报错，并支持从 Google Drive file-ID 列表自动构造带 `confirm=t` 的 `drive.usercontent.google.com` 下载 URL。

---

## 3. 第 2.3 节：代码可读性、测试覆盖与工程隐患

- **结论**：**有条件通过**
- **优点** `[已核]`：
  - 模块划分清晰，函数类型标注与 docstring 完备，无硬编码本机路径；
  - 测试并非流于形式：`test_io.py` 逐位核对了 `350,151` 体素与 4 个精确体积值及 `CD/SHA256SUMS`；`test_lineage.py` 覆盖了全部 6 个规范测试用例（含已更正的 `ABplpa = 5`）及跨 `t0`/单子细胞/根细胞的人造 CD 片段；`test_t8_and_invariants.py` 专门构造了 `d/v` 反号用例与同帧并列用例测试 T8 边界；`test_standard_ds1.py` 构造了真实 HDF5 假 `.mat` 离线验证断点续传和删除逻辑。
- **发现的 2 处工程小隐患** `[已核]`：
  1. **`run_qc.py` 自产 `git.dirty = True`**：核查全部 7 份 `runs/*/*/manifest.json`，6 份为 `dirty=False`，唯独 `runs/run_qc/20261124_135447/manifest.json` 为 `dirty=True`，因 `scripts/run_qc.py` 第 349 行先写入受 git 追踪的 `docs/reports/2026-11-24-M0-qc-gemini.md`，第 352 行才调 `write_manifest()` 读取 `git status`。
  2. **`run_qc.py` 的 `_find_latest_frame_residuals()` 可能误读子集运行**：`scripts/run_qc.py` 第 24–29 行仅按时间戳取最新 `runs/run_registration/*/frame_residuals.csv`。如果有人跑过 2 胚胎子集复现且未手动删除 `runs/run_registration/` 下对应目录，后续运行 `run_qc.py` 会读到只有 2 个胚胎的残差文件，导致其余 15 个胚胎的 QC 图第 2 面板空白。
  3. **QC 图视觉小细节（无需返工）**：抽查 `runs/run_qc/20261124_135447/figures/{Sample04,Sample06,Sample15}_qc.png`，整体清晰可读，仅左上角双轴面板未渲染图例框、`Sample04` 左下角图例略微压住 `40m` 柱顶。
- **修改建议**：
  - `scripts/run_qc.py`，函数 `main`（第 349–360 行）与 `_find_latest_frame_residuals`（第 24–29 行），改为：在写报告文件前先捕获 `git` 状态（或在 `write_manifest` 支持传入预先采集的 `git_info`）；`_find_latest_frame_residuals` 遍历候选文件（由新到旧），返回第一个包含全部目标胚胎的 `frame_residuals.csv`。

---

## 4. 需要作者决定的事

1. **M0 收尾补丁范围**：上述 2 项重要修改（修正报告 §6.4 的 T8(i) 归因与结论强度 + 在 `batch_standard_ds1.py`/`standard_ds1.py` 补加 `.npz` 无损缓存与 Drive HTML 确认页拦截）加上 2 项轻量修补（T9 生物学注释标 `[推论]`、`run_qc.py` 小修）工作量很小（< 1 小时），建议在 `m0-data` 上补一个 commit 后即合并验收 M0，并在通过后启动 53 个 `.mat` 文件的后台批处理下载。同意吗？
