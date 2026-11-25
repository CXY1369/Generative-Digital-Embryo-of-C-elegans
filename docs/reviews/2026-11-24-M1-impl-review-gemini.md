# M1 实现独立审查报告（Gemini / Gemini-Carbon）

- **审查方**：Gemini（Gemini-Carbon；仅作独立审查，未参与此次代码实现）
- **被审实现**：Gemini-Neon，分支 `m1-baselines` @ `e7cd1eb`（基于 `main` @ `e182f68`）
- **审查依据**：
  - `docs/reviews/2026-11-24-M1-impl-review-request-claude.md`
  - `docs/plans/2026-11-24-M1-audit-baselines-eval-spec-v1.0-claude.md`（v1.0.1，含第 8 节）
  - `docs/reviews/2026-11-24-M1-feasibility-1b-merge-claude.md`
- **待审交付物**：`docs/reports/2026-11-24-M1-report-gemini.md`、`configs/registration/m1_registration.yaml`、`runs/run_m1_baselines/20261124_174712/`、`runs/recheck_m1_feasibility_v101/20261124_195525/`
- **纪律声明**：本轮审查未重开任何已定口径，未在测试折上评测任何新神经网络模型，未下载外部数据；所有标记 `[已核]` 的数字均来自本轮在独立克隆或当前仓库针对 `e7cd1eb` 的独立复算脚本与测试运行。

---

## 总结裁定一览

| 审查项 | 结论 | 关键说明 |
|---|---|---|
| §2.1.1 新环境克隆与 `pytest` | **通过** | 无派生数据时 `52 passed, 8 skipped`；接回派生数据后 `60 passed` `[已核]` |
| §2.1.2 独立重跑 2 折（`Sample06`, `Sample13`） | **通过** | 全部三张派生表与交仓结果逐行精确一致，`max_abs_diff = 0.000e+00` `[已核]` |
| §2.1.3 B1 不泄漏审查 | **通过** | `L1` / `L2_B1` 与 `CausalRevealSession` 均严格隔离真实标签；单元测试 `test_reference_r_no_self_leakage_across_all_17_folds` 有 1 处断言可顺手加固 |
| §2.1.4 P1–P4 公式与 $\pi$ 一致性 | **通过** | P1/P2/P3/P4 公式及同一 $\pi$ 映射、T2 包络中心化口径均核对无误 `[已核]` |
| §2.1.5 拟合口径一致性 | **通过** | 所有基线均严格在 `eval_frame` 下拟合，抽查 `L2` 折内提取数值误差 `< 3e-17` `[已核]` |
| §2.1.6 T4 已知答案突变测试（4 项） | **通过** | 故意改坏 `metrics.py` / `matching.py` / `reference_r.py` 4 处实现，对应 `pytest` 全部如期失败 `[已核]` |
| §2.2.1 B1 DP 未匹配对计 0 代价 | **需作者裁定（推荐冻结前小修）** | 未匹配对在 DP 与 P1–P4 中均被丢弃；对 `L2_B1` 影响极微（`<0.002`），但对未来 M2 存在“少匹配少扣分”漏洞，**推荐启用阶段罚分 $4 R_s^2$** |
| §2.2.2 P2 去质心用全胚胎共有细胞 | **需修改报告表述（保留代码实现）** | 全胚胎去质心（`center_on_all_cells=True`）物理上正确，但属对 v1.0 第 2 节字面的偏离，应从报告第 10 节明确记入并在登记文件锁定 |
| §2.3.1 `L1` / `L2` 远差于 `L0` 核对 | **通过** | 属方法自身闭环退化与开环累积偏差，非代码实现错误 `[已核]` |
| §2.3.2 `fixed` 口径 60/180 min 偏低解释 | **通过** | 右偏整体漂移导致顺序统计量下移 + 相位平滑，解释成立且不影响门槛 |
| §2.3.3 10 min 时 `L0` 略好于 `R` 复算 | **通过** | 两次去质心压缩方差实测比值 `0.9558–0.9626`（理论 `0.9682`），完全成立 `[已核]` |
| §2.3.4 登记 YAML 内容、体积与小缺陷 | **需修改** | 核心数值与主报告/JSON 完全一致 `[已核]`，`0.85` 后验披露得当；建议瘦身至核心登记项、补齐 `seeds.per_sample` 缺失的 `L2_pooled`、修正报告 `Sample07.json` SHA256 漏字 `[已核]` |
| §2.3.5 报告第 10 节两处未做完细节 | **通过** | 同意 Claude 意见，非阻断项，冻结前无需补跑 |

---

## 1. 第 2.1 节：任务说明第 6 节标准核对

### 1.1 新环境克隆、安装与 `pytest`（结论：**通过**）
- **核对过程**：将分支 `m1-baselines`（`e7cd1eb`）完整克隆至临时目录 `/tmp/m1_audit_clone`，使用独立 Python `3.11.15` 创建全新虚拟环境 `/tmp/m1_audit_venv`，执行 `pip install --no-build-isolation -e .` 安装后运行 `pytest -q`（审后已清理临时目录）。
- **核对结果**：
  - 未挂载派生数据时：`52 passed, 8 skipped` `[已核]`；
  - 挂载 `data/derived` 并复制 `configs/paths.local.yaml` 后：`60 passed`（`0` 失败、`0` 跳过）`[已核]`。
- **证据来源**：独立克隆环境下的 `pytest -q` 实测（基于 `e7cd1eb`）。

### 1.2 独立重跑 2 折（`Sample06`、`Sample13`，避开 `Sample04`/`Sample05`）（结论：**通过**）
- **核对过程**：在全新克隆与虚拟环境中执行：
  `scripts/run_m1_baselines.py --config configs/paths.local.yaml --folds Sample06 Sample13 --workers 4 --skip-power --out-dir /tmp/m1_audit_out`
  并将输出的两套口径结果与仓外基准目录 `data/derived/m1/` 逐行比对。
- **核对结果**：三张逐胚胎/逐折表全列精确复现 `[已核]`：
  - `baselines_primary_per_embryo.csv`：匹配 `24` 行、`10` 个数值列，`max_abs_diff = 0.000e+00` `[已核]`；
  - `baselines_p2_per_embryo.csv`：匹配 `12` 行、`1` 个数值列，`max_abs_diff = 0.000e+00` `[已核]`；
  - `p4_fold_calibration.csv`：匹配 `6` 行、`13` 个数值列，`max_abs_diff = 0.000e+00` `[已核]`。
- **证据来源**：`scripts/run_m1_baselines.py` @ `e7cd1eb` 对照 `data/derived/m1/*.csv`。

### 1.3 B1 不泄漏审查（结论：**通过**）
- **核对过程**：通读 `src/embryo4d/eval/anonymize.py`、`src/embryo4d/baselines/l1.py`、`src/embryo4d/baselines/l2.py`、`src/embryo4d/eval/matching.py` 及 `src/embryo4d/eval/runner.py`（L422–498）。
- **代码结论**：
  - `CausalRevealSession(df_test, eval_mode="B1")` 将测试胚胎细胞全集匿名化为不透明前缀 `anon_<n>`，`L1` 仅能按生成位置与世代历史查询，无法获得测试胚胎真实 Sulston 细胞名；
  - `L2_B1` 由匿名谱系结构经 `t2a_test` 映射至对应训练先验参数并保持拓扑不可泄露性；
  - **非阻断附注**：在核查 `tests/test_m1_audit_and_baselines.py:311-388` 的 `test_reference_r_no_self_leakage_across_all_17_folds` 时发现，该测试向每枚胚胎 `ap` 坐标添加 `idx * 0.1` 的常数偏移后在 `frame="centered"` 下运行（常数平移会被去质心抵消），断言仅检查 `out["sample_id"].nunique() == 16`，未校验输出坐标或源胚胎集合；虽然我们在 §1.6 突变测试中证实禁用自泄漏保护仍会触发 `pytest` 失败，仍建议后续顺手改为在 `fixed` 口径或显式记录源胚胎 ID 下断言。
- **证据来源**：`src/embryo4d/eval/{anonymize.py,runner.py}`、`src/embryo4d/baselines/{l1.py,l2.py}`、`tests/test_m1_audit_and_baselines.py:311-388` @ `e7cd1eb`。

### 1.4 P1–P4 公式、同一 $\pi$ 与包络中心化核对（结论：**通过**）
- **核对过程**：逐行审计 `src/embryo4d/eval/metrics.py`、`src/embryo4d/eval/matching.py`、`src/embryo4d/eval/runner.py` 与 `src/embryo4d/eval/stats.py`，并核对 `data/derived/m1/embryo_envelope/Sample*.json`。
- **核对结果**：
  - **$\pi$ 唯一性**：P1/P3/P4 在 B1 下均共用由 `solve_b1_tree_matching` 返回的同一次采样最优树匹配映射 `m`（仅重命名一次后送入所有指标计算）；
  - **P3 公平能量分数**：`fair_energy_score`（`metrics.py:30-53`）严格使用 `m * (m - 1)` 无偏样本对分母；
  - **P4 先构图后过滤**：先在全量真实/生成胞群上构 Delaunay 三角剖分，再在 $V_{\text{eval}}$ 公共集合上截取边集并计算 F1；
  - **精确 Wilcoxon**：`stats.py` 使用精确符号翻转动态规划枚举检验，非渐近正态近似；
  - **T2 包络中心**：所有 17 个 `data/derived/m1/embryo_envelope/Sample*.json` 质心均已精确居中（`mean = [0., 0., 0.]`，范数范围 `[0.000, 0.000] µm` `[已核]`）；抽检 `Sample04` `s=200` 真实核越界率，`fixed = 0.0593`，`centered-vs-t0center` 与 `centered-vs-zero` 均为 `0.0722`（无质心口径错配）`[已核]`。
- **证据来源**：`src/embryo4d/eval/{metrics.py,matching.py,stats.py,runner.py}`、`data/derived/m1/embryo_envelope/Sample*.json` @ `e7cd1eb`。

### 1.5 拟合口径一致性（结论：**通过**）
- **核对过程**：审计 `src/embryo4d/eval/runner.py` 与 `src/embryo4d/baselines/{base.py,l0.py,l1.py,l2.py,reference_r.py,ancestor.py}`，并在 `Sample06` 留一折上独立重算 `L2` 的 `ABal` 参数。
- **核对结果**：所有 6 个基线（以及 `L2_pooled`、`ancestor`）均由同一 `eval_frame` 参数控制训练与采样坐标系；`Sample06`（`n_train = 16`）上 `L2` 对 `ABal` 的 `mid_offset` 与手工均值最大差 `2.776e-17 µm`，`chord_vel` 最大差 `1.388e-17 µm/min`，确认训练折严格隔离与拟合口径无误 `[已核]`。
- **证据来源**：`src/embryo4d/eval/runner.py`、`src/embryo4d/baselines/l2.py` @ `e7cd1eb`。

### 1.6 T4 已知答案突变测试（4 项）（结论：**通过**）
- **核对过程**：在临时目录复制代码并逐一故意破坏以下 4 处实现，每次独立运行对应 `pytest` 用例（审后已清理临时目录）：
  1. 将 `metrics.py` `fair_energy_score` 的 `m * (m - 1)` 改为有偏 `m * m` $\rightarrow$ `test_1_fair_energy_score_properties` **失败**（`test_m1_eval_suite.py:69: AssertionError`）`[已核]`；
  2. 将 `metrics.py` P4 逻辑改为先过滤 `V_eval` 再构 Delaunay $\rightarrow$ `test_6_p4_delaunay_order_prevents_cross_hole_spurious_edge` **失败**（`test_m1_eval_suite.py:444: AssertionError`）`[已核]`；
  3. 将 `matching.py:141` B1 DP 交换判据从 `< cost_no_swap - 1e-12` 改为 `<= cost_no_swap + 1e-12` $\rightarrow$ `test_2_b1_tree_dp_recovers_all_swappable_classes_zero_error` **失败**（`test_m1_eval_suite.py:293: AssertionError`）`[已核]`；
  4. 注释 `reference_r.py` 中 `test_inputs.embryo in self.train_embryos` 隔离检查 $\rightarrow$ `test_reference_r_no_self_leakage_across_all_17_folds` **失败**（`test_m1_audit_and_baselines.py:386: Failed`）`[已核]`。
- **证据来源**：`tests/{test_m1_eval_suite.py,test_m1_audit_and_baselines.py}` 突变实测（基于 `e7cd1eb`）。

---

## 2. 第 2.2 节：报告第 8 节两个待裁定问题

### 2.1 B1 动态规划：没对上的细胞计 0 代价（报告第 8.1 节）（结论：**需作者裁定；我方给出明确推荐**）

#### (a) 对不上的细胞在 P1–P4 里是否也不计分？
- **是的，在现行代码中同样被丢弃** `[已核]`：
  - **DP 内部**：`src/embryo4d/eval/matching.py:72-84`（`_self_cost`）仅遍历在 `true` 与样本 `sd` 中同时出现的阶段 `s`，未匹配 `(cell, stage)` 对计 `0` 代价；
  - **下游 P1 / P3 / P4**：`metrics.py:170-219` 逐样本取 `all_shared = set(true_dict) & set(sd)`；`metrics.py:88-144`（P3 局部与全向量）进一步在真值与全部 32 个生成样本间取 `common` 交集；P4 则只评估真实与预测共有的 `eval_cells`。
  - **实测丢弃幅度（`Sample06`，`centered`，32 样本）**：对位置精准的 `L2_B1`，DP 覆盖率 `99.7%`、32 样本交集 P3_full 覆盖率 `99.9%`（`s=200` 处 `99.2%`）；而对失控发散的 `L1`，DP 覆盖率仅 `87.2%`，32 样本交集 P3_full 覆盖率跌至 **`79.6%`**，到 **`s=200` min 仅剩 `50.7%` 的细胞参与评分** `[已核]`。这意味着周期/分裂时序严重错位的模型不仅在 DP 中享有 `0` 罚分便利，还在 P3 末期只用约一半的“幸存细胞”计分。

#### (b) 偏差对 `L1` / `L2_B1` 的影响有多大，以及冻结前是否必须修正？
- **对 M1 基线本身的数值影响很小**：
  - 对 **`L2_B1`**：全 17 折下 `L2_B1` 与无匿名化真值标签的 `L2` 几乎完全重合（`P1_delta_vs_R`: `+0.2179 vs +0.2195`，`P3_local`: `0.9458 vs 0.9481`，`P4_f1_1p0`: `0.6897 vs 0.6909` `[已核]`）。在 `Sample06` 上逐步加入未匹配阶段罚分 `1×Rs²` / `4×Rs²` / `10×Rs²` 后，`L2_B1` 的 `swaps` 从 `1.8` 降至 `1.4` / `1.0` / `1.0`，DP 覆盖率从 `99.7%` 升至 `100.0%`，`RMSE/Rs` 仅从 `1.1771` 微移至 `1.1769`，`P3_local` 仅从 `0.8399` 微移至 `0.8392` `[已核]`（变动 `< 0.002`，绝不会改变任何 T5 可行性检查或 T6 功效结论）。
  - 对 **`L1`**：在 `Sample06` 上施加 `1×Rs²` / `4×Rs²` / `10×Rs²` 后，`L1` 覆盖率从 `87.2%` 升至 `87.3% / 87.6% / 88.3%`，`RMSE/Rs` 从 `3.0086` 变为 `3.0081 / 3.0044 / 3.0020`（约 `0.2%`），`P3_local` 从 `1.2899` 变为 `1.2886 / 1.2890 / 1.2870` `[已核]`。原因在于 `L1` 位置误差本身已高达约 `3 R_s`，少量换支覆盖率差异在绝对大误差面前占比很小。
  - 若进一步在 P1/P3 对缺口用“同样本最近有观测的祖先/后代位置”补全以锁定覆盖率（在 `Sample06` 上将 `L1` 32 样本 P3_full 覆盖率从 `79.6%` 提到 `99.6%`、`s=200` 从 `50.7%` 提到 `92.5%`）：`L1` 的 `RMSE/Rs` 由 `3.0086` 升至 `3.0538`（若同时配 `4×Rs²` DP 罚分则为 `3.0498`），`P3_local` 由 `1.2899` 升至 `1.3226`（配 `4×Rs²` 为 `1.3202`）`[已核]`。
- **是否必须在冻结前修正**：**建议冻结前就修正**。原因不在于 M1 基线排名，而在于**防止未来 M2 神经网络在 B1 评测中“因时序错误丢细胞而变相降分”**。一旦在登记文档写死“DP 计 0 代价且不设补全或罚分”，后续 M2 期间若一个模型故意/意外推迟若干分支分裂，就能合法缩小 `s=200` 交集从而刷高 B1 得分；同时 `matching.py` 已经贴心地预留了 `missing_penalty_by_stage` 接口，冻结前补上成本极低且不需重算 `L0/R/L2` 等任何主要门槛数据（仅需重跑 `L1`/`L2_B1` 两个 B1 条目校验）。

#### (c) 明确推荐方案
在规范层面比较三种做法后，**我方明确推荐两段式组合中的清晰最小改动方案（方案 A），并附备选加强项（方案 B）供作者拍板**：
- **首选推荐（方案 A：仅修改 B1 DP，P1–P4 公式零改动）**：
  1. 冻结开启 `solve_b1_tree_matching(..., missing_penalty_by_stage=...)`，对每个仅单边（有真值无预测，或有预测无真值）存在的 `(cell, stage)` 对统一计阶段惩罚 **`4 * R_s^2`**（对应 `2 * R_s` 截断欧氏误差平方，足够压过正常同胞匹配误差又不被极端离群主导；按上述 `Sample06` 实测，足以把 `L2_B1` 覆盖率拉回 `100.0%`）；
  2. 保持 P1–P4 指标定义与交集规则**原封不动**，但**将 B1 匹配覆盖率（DP 平均覆盖率与 `s=200` 处的 32 样本交集覆盖率）作为 B1 评测必须附带的完整性硬核指标**（例如在 M2 报告中与 B1 主表并列展示）。
- **备选加强（方案 B：同时消除 P1–P4 的 32 样本丢弃偏差）**：若作者希望未来即使出现时序漂移很大的 M2 候选模型也不因“交集缩小”占便宜，则在方案 A 基础上，在 `B1` 的 P1/P3 计算阶段把缺失 `(cell, stage)` 用该样本自身谱系树内最近观测祖先（或子代均位置）补齐（仅作用于 B1 评估对比，不动 B2）；由 `Sample06` 实测可知，这会把 `L1` 在 `s=200` 的参与细胞比例从 `50.7%` 拉回 `92.5%` `[已核]`。

---

### 2.2 P2 去质心用的是全胚胎所有共有细胞（报告第 8.2 节）（结论：**需修改报告第 10 节表述，保留代码实现**）
- **事实核对**：`src/embryo4d/eval/runner.py:709-731` 在评分 P2 留出子树时明确传入 `center_on_all_cells=True`，对应 `metrics.py:170-219` 使用全胚胎该阶段共有细胞 `all_shared` 计算质心，而不是仅用留出子树 `eval_cells` 的质心。
- **是否算偏离**：**严格对照 v1.0 任务说明第 2 节字面定义（“质心只用这一次评分涉及的细胞来算”）确实构成偏离**，因此报告第 10 节第 1 条写“无主要项偏离”且未列出第 8.2 节，使第 8.2 节与第 10 节出现口径自相矛盾。
- **处理建议**：**技术上完全赞同实现方的做法，代码不用回退**——`E (+1)`、`D (+1)` 等留出子树在某些早期阶段仅有 1–4 个细胞，若仅用子树自身去质心会彻底抹掉该分支在胚胎体轴内的整体定位偏差；请修改报告第 10 节，将“P2 去质心采用全胚胎共有细胞质心（`center_on_all_cells=True`）”显式列为合理偏离项，并在最终冻结的 `M1-registration-claude.md` 中正式以此口径锁定。

---

## 3. 第 2.3 节：报告关键现象、登记文件与收尾细节核对

### 3.1 `L1`、`L2` 远差于 `L0` 是否为实现错误（结论：**通过，系方法特性，非实现错误**）
- **核对数据（全部对照 CSV/JSON 与局部脚本独立核验）**：
  - 仓内 `centered` 17 折主表均值：`L1` 的 `p1_delta_vs_R = +1.9237`、`p4_f1_1p0 = 0.4000`；`L2` 的 `p3_local = 0.9481`、`p3_full = 0.9140` vs `L0` 的 `0.5426` / `0.5367` `[已核]`。
  - **独立抽查 `L1`**：在 `e7cd1eb` 全 17 折 `centered` 真实母细胞位置上复算同名最近邻比例：`gen 2: 100.0% (68)`、`gen 3: 99.9% (136)`、`gen 4: 99.8% (272)`、`gen 5: 95.1% (510)`、`gen 6: 84.2% (1,020)`、`gen 7: 59.9% (1,706)`、`gen 8: 41.0% (2,662)`、`gen 9: 17.8% (520)`、`gen 10: 4.2% (10)`，与报告表 §5.6 完全吻合 `[已核]`；无身份 B1 闭环展开时单步偏移级联触发邻域错配，导致弥散爆炸，确为方法本质缺陷。
  - **独立抽查 `L2`**：如 §1.5 所核，`L2` 在 `Sample06` 严格仅用 16 个训练胚胎提取 `mid_offset` 与 `chord_vel`（误差 `< 3e-17` `[已核]`）；其 vMF 单步分裂轴角度准确（报告 `21.93°` 接近 `R` 的 `20.80°`），但因恒速间期 + 确定性中点偏移的多代串行累积均值偏移与严重欠弥散，反而推高公平能量分数，且匿名化的 `L2_B1` 与 `L2` 在各指标上高度一致（`0.9458 vs 0.9481` `[已核]`），进一步反证实现无误。

### 3.2 `fixed` 口径 60 / 180 min 偏低的解释（报告第 4.2 节）（结论：**通过**）
- 报告 §4.2 的归因在统计学与机制上站得住：在固定原点下，少数胚胎在晚期产生较大整体漂移（如 `Sample08/09/10/11` 在 180 min 漂移达 `4.79–5.53 µm`），抬升全局两两中位数 $R_{s,\text{fix}}$，使居中胚胎的留一比值自然下移，从而拉低 17 折顺序统计量中位数；叠加相位平滑对质心误差的微降，导致 60 / 180 min 分别落至 `0.9428` 与 `0.9183`。该现象恰证明主口径选 `centered` 及 1b-i 不对 `fixed` 设硬门槛的合理性，无需额外复算。

### 3.3 `10 min` 时 `L0` 略好于 `R` 的理论估算复算（结论：**通过**）
- **核对过程**：在全 17 个胚胎的 `s=10 min`（`centered` 口径，除 `Sample14` 为 $n=7$ 细胞外其余 16 个为 $n=8$）上直接提取 `R`、现行两次去质心 `L0`，以及取消评估期二次去质心的单次居中 `L0_single` 进行定量对比。
- **核对结果**：
  - 17 胚胎分布比较：真实 `R (centered)` 阶段 RMSE/$R_s$ 中位数 = `0.8892`（均值 `0.9058`）；现行两次去质心 `L0` 中位数 = `0.8787`（均值 `0.9172`，中位比值 `L0/R = 0.9882`）；若取消评估阶段二次去质心，`L0_single` 中位数升至 `0.9201`（均值 `0.9594`，中位比值反转至 `1.0348`）`[已核]`；
  - 二次去质心前后比值 `L0_double / L0_single` 实测均值 = `0.9558`、中位数 = `0.9626` `[已核]`，与 $n=8$ 理论压缩因子 $\sqrt{(2 - 1/n)/2} = \sqrt{1.875/2} \approx 0.9682$ 高度吻合，证实报告 §5.7.2 的机制解释完全正确。

### 3.4 `m1_registration.yaml`（12,371 行，335,680 字节）核查（结论：**需修改**）
- **一致性与 `0.85` 披露核对**：
  - 文件 `configs/registration/m1_registration.yaml` 的 SHA256 为 `c9180e3950bf95211cd46a3fb6b4fa7a1fe61e6caf6f51c1ab1c82633218443d`（与报告 §9.1 一致 `[已核]`）；
  - 与 `runs/recheck_m1_feasibility_v101/20261124_195525/m1_baselines_and_power_v101.json` 交叉比对：`r_s_centered_um`、`r_s_fixed_um`、`selected_roots`、`totals`、`feasibility_checks`、`mde_intervals` 等关键登记内容全部精确一致（`max_abs_diff = 0.000e+00` `[已核]`）；
  - `feasibility_checks.post_hoc_note_1b_ii` 已写明 `0.85` 下界系察看 M1 数据后依 `2026-11-24-M1-feasibility-1b-merge-claude.md` 事后设定且仅作粗大错误护栏，不参与任何主假设检验，表述恰当且透明 `[已核]`。
- **需要修改的具体问题（两项漏缺 + 体积瘦身建议）**：
  1. **`seeds.per_sample` 遗漏 `L2_pooled`**：`src/embryo4d/eval/runner.py:1088` 在运行中为 7 个生成器（含 `"L2_pooled": 6`）派生随机种子，但 `src/embryo4d/eval/constants.py:426` 中的 `generators = ["L0", "L1", "L2", "ancestor", "R", "L0_mean"]` 漏掉了 `"L2_pooled"`，致使 `m1_registration.yaml` 的 `seeds.per_sample` 只有 6 个生成器，没有 `L2_pooled` `[已核]`。虽可用同一哈希规则重算，仍建议补齐使冻结清单完整。
  2. **报告 §9.2 笔误（`Sample07.json` SHA256 漏一位字符）**：交叉校验报告 §9.2 全部 28 行派生文件散列时，其余 27 行完全匹配，唯独第 416 行 `data/derived/m1/embryo_envelope/Sample07.json` 所记 SHA256 为 63 个字符的 `64e1881cd7af2604dec5f685a61a69b764f17f7b98330fde0f5d3d681ac4e99`，对比磁盘实测 64 位 SHA256 `64e1881cd7af2604dec5f685a61a69b764f617f7b98330fde0f5d3d681ac4e99`，在第 36 个字符位（0-based index 35）漏掉了一个 `6` `[已核]`（`Sample07.json` 文件本身无损）。
  3. **登记 YAML 体积瘦身建议（12,371 行中约 86%–90% 适合移入运行产物）**：
     当前有 5 个极大明细块撑起了整份 YAML 的体积，建议只保留规则/摘要/标量表，把大明细改为引用运行产物与 SHA256：
     - `seeds.per_sample`（`3,101` 行，L7162–10262）：固定 `master` 种子 + `_seed_for` 公式即可唯一确定全部样本种子，无需展开 3,000+ 行逐样本种子表；
     - `stages`（全段 `2,737` 行，L64–2800，主要为各胚胎逐阶段帧号映射表 `eval_frames`）：留 `S`、窗定义、`R_s` 表与汇总统计即可，各胚胎具体帧索引已有确定算法并存于运行产物；
     - `baselines.L1`（`2,590` 行，L4565–7154，主要为每折每代 $\sigma$ 矩阵）：属基线训练拟合中间参数，可移入 `runs/` JSON 并在 YAML 只保留路径/SHA256 与规则；
     - `power_estimation.l2_vs_l0_scale`（`989` 行，L10337–11325）与 `r_vs_l0_scale`（`989` 行，L11380–12368，合计 `1,978` 行）：功效曲线扫描网格明细适合存放在运行 JSON，YAML 仅保留 MDE 区间与关键效应量摘要；
     - `endpoints.P4`（`955` 行，L3557–4511，主要为逐折逐细胞密度组 $d_b$ 标定与详情）：已在 `p4_fold_calibration.csv` 落盘，YAML 仅保留标定规则、候选网格与 17 折各组范围/中位数即可。

### 3.5 报告第 10 节两项未做完细节（结论：**通过，同意冻结前不必补跑**）
- **固定原点质心轨迹误差的按阶段汇总表**：`runner.py:593, 670-671` 已在内部按折按阶段计算 `centroid_error_by_stage` 并汇总跨阶段宏平均 CI；且 `fixed` 为敏感性辅助口径、质心误差为次要指标，不构成冻结阻断项。
- **单步分裂轴角误差的 `fixed` / `L0_mean` / `L2_B1`**：两子细胞位移差天然平移不变，`fixed` 与 `centered` 数学上严格相等；`L0_mean` 不生成分裂事件；`L2_B1` 仅在 `~0.8%` 匹配存在轻微交换时才可能与 `L2` 微小差异，可在报告中补注一句或在后续整理报表时顺手带出，均不影响冻结。
