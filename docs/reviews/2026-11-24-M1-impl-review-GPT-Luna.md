# M1 实现审查（GPT-Luna）

- 审查对象：`m1-baselines @ e7cd1eb`
- 依据：M1 任务说明 v1.0.1、`docs/reviews/2026-11-24-M1-feasibility-1b-merge-claude.md`、实现报告与登记文件
- 结论：**需修改后冻结**。主要终点的公式、阶段常数、拟合折分和多数基线实现通过；但 B1 的未匹配项处理和 P2 的质心口径不能按当前状态登记。
- 范围：只复核既有基线；没有在测试折上训练或评测新模型，也没有下载数据。

## 1. 总结性结论

### 阻塞冻结的两项

1. **2.2.1 B1 动态规划把未匹配的 cell × stage 计为 0 代价：需修改。** 当前实现确实在 `src/embryo4d/eval/matching.py:67-83` 对没有共同记录的配对返回 `(0, 0)`；随后 `src/embryo4d/eval/metrics.py:170-220`、`:88-143` 又只在共同细胞/端点上算 P1/P2/P3。因此换到异时姐妹子树时，覆盖率下降不会被 P1/P2/P3 的位置误差惩罚。P4 会通过缺失边的 FN 部分受到惩罚，但 DP 选择 π 时仍没有覆盖率惩罚。

2. **2.2.2 P2 质心口径：需修改或在冻结前正式改说明。** 任务说明 §2.1 明确要求质心只用本次评分涉及的细胞；实现却在 `src/embryo4d/eval/runner.py:701-730` 两处调用 `center_on_all_cells=True`，即用全胚胎共有细胞质心后再评留出子树。报告 §8.2 披露了真实实现，但 §10 又写成“没有偏离”。不能把这个口径差异留在登记文件之外。

### 不阻塞主要终点、但应记录的事项

- `CausalRevealSession` 的实际 L1 代码路径没有读取未来事件；不过未来事件保存在 Python 名字改写字段 `_CausalRevealSession__private_events` 中，任意有意探测的生成器可通过 `vars()`/名字改写读到。若“拿不到未来信息”是硬能力约束，而不是合作式约定，则需要把它改成真正的受限游标/适配器，并加探测回归测试；若本项目接受合作式接口，这一项可由作者裁定后记录。
- 报告第 10 节列出的固定原点质心轨迹逐阶段表没有持久化；这不改变 P1–P4，但若声称完成全部 T4 次要输出，建议补表。
- 固定原点轴角、`L0_mean` 和 `L2_B1` 的重复计算不必阻塞冻结：轴角使用子细胞差向量，平移不变；T5 允许时间不足时 L1/L2 只跑主要终点。

## 2. 按实现审查请求 §2.1 核对

### 2.1.1 新环境：通过

在临时克隆 `/private/tmp/m1-impl-review-e7cd1eb.1tBIFM/repo` 中用 Python 3.11 新建 `.venv311`，执行：

```text
/opt/homebrew/bin/python3.11 -m venv .venv311
.venv311/bin/python -m pip install -e .
.venv311/bin/pytest -q
```

结果为 **60 passed [已核]**。安装时首先误用了系统 Python 3.9，因项目声明 `requires-python >=3.11` 失败；改用 Python 3.11 后安装成功。没有下载数据文件；派生数据从现有只读目录链接到临时克隆。

### 2.1.2 选 Sample06、Sample07 重跑：通过

命令：

```text
.venv311/bin/python scripts/run_m1_baselines.py \
  --folds Sample06 Sample07 --workers 4 --skip-power \
  --out-dir /private/tmp/m1-impl-review-e7cd1eb.1tBIFM/rerun_m1
```

运行目录：`runs/run_m1_baselines/20261124_215951/`；脚本和代码提交为 `e7cd1eb`。与既有派生结果比较的审查命令为一段临时 Python/Pandas 校验脚本，比较了：

- `rs_table.csv`：20 行 [已核]；
- `baselines_primary_per_embryo.csv`：Sample06/07 的 24 行 [已核]，覆盖 P1/P3/P4；
- `baselines_p2_per_embryo.csv`：12 行 [已核]；
- `p4_fold_calibration.csv`：6 行 [已核]。

上述逐胚胎记录的最大绝对差均为 **`0` [已核]**；校验来源是临时克隆中 `scripts/run_m1_baselines.py @ e7cd1eb` 与主工作区已有 `data/derived/m1/` 结果。`baselines_stage_summary.csv` 和 `l1_same_name_diagnostic.csv` 不应逐值对比：它们是当前评测子集的汇总，前者从 17 折中位数变成 2 折中位数，后者从 17 折计数变成 Sample06/07 计数。

子集运行的五条可行性检查显示 FAIL，是因为该命令有 `n=2 [已核]`，精确 Wilcoxon 的最小可用 p 值为 0.25 [已核]；这不是全 17 折登记结果的复核结论。登记用的 17 折结果仍来自 `scripts/run_m1_baselines.py @ 22b25e0` 和 `scripts/recheck_m1_feasibility_v101.py @ f1c0bc1`，报告中 5/5 通过的结论未被本次子集汇总替换。

### 2.1.3 B1 匿名化和因果揭示：合作式路径通过，能力边界需作者裁定

通过的部分：

- `src/embryo4d/eval/anonymize.py:132-224` 只把允许的固定身份名和 `c0/c1` 写入 B1 表，并把 `birth_axis` 置为 `anonymous`；
- `src/embryo4d/eval/anonymize.py:306-390` 的 t0 状态只有四个 founder，分裂事件在真实时刻逐一揭示，坐标不把 t0 之后的真实位置放进输入；
- `src/embryo4d/baselines/l1.py:311-374` 只遍历当前事件流，不读取未来事件；
- `L2_B1` 按 T5 的 B2 生成、B1 评分约定，在 `src/embryo4d/eval/runner.py:490-498` 生成后才匿名化并交给 DP，不把 B1 标签信息用于 L2 拟合。

问题在于 `CausalRevealSession` 仍持有完整未来事件元组，只是名字改写字段。T4 测试 `tests/test_m1_eval_suite.py:297-348` 只检查没有名为 `lineage_events` 的公开属性，不能证明恶意/意外探测无法读取未来。建议至少补一个“探测型 dummy generator”测试；若要保证硬隔离，则不要把完整未来列表放在传给生成器的对象中。

### 2.1.4 P1–P4 公式和统一 π：通过（除 B1 覆盖率缺陷）

- P1 的 `compute_stage_rmse_sample_vs_sample` 在 `src/embryo4d/eval/metrics.py:170-220` 实现逐样本 RMSE，再由 runner 汇总；P1 使用登记的 `reference: R` 和 `delta_primary: 0.25`，不是把 L0 当主对照。
- P3 的公平能量分数为 `src/embryo4d/eval/metrics.py:27-53` 的无对角项公式；局部边分数在 `:88-109` 除 `R_s`，全向量在 `:112-143` 除 `R_s * sqrt(n_cells)`，与说明一致。
- P4 在 `src/embryo4d/eval/metrics.py:240-322` 先对全部生成核做 Delaunay，再按距离筛选，再限到 `V_eval`；参考空白按 0 处理，`in_seg` 形成的 `V_eval` 会排除分割滞后核。`runner.py:538-575` 复用训练折标定的 `d_b`。
- `runner.py:156-185` 每个样本只调用一次 `solve_b1_tree_dp`，把同一 π 用于后续各阶段；但由于未匹配项被丢弃，B1 的“同一 π”通过不等于 B1 的评分覆盖率正确。

### 2.1.5 拟合和评分口径一致：通过

`src/embryo4d/baselines/base.py:113-161` 在 `frame="centered"` 时先按每个训练胚胎每帧全部核去质心，`runner.py:385-415` 对 B2 和匿名化后的 B1 都沿用同一目标口径；固定口径不做平移。P1–P4 使用对应的 `R_s` 表。没有发现把 fixed 拟合结果拿去算 centered 主结果的路径。

### 2.1.6 T4 已知答案测试：通过，且故意破坏后会失败

本次选 T4 #1（公平能量分数）。原始临时克隆的全套 pytest 已通过；随后在**另一个临时副本**把 `src/embryo4d/eval/metrics.py` 的配对项分母从 `M*(M-1)` 故意改成 `M*M`，执行：

```text
pytest -q tests/test_m1_eval_suite.py::test_1_fair_energy_score_properties
```

结果失败，首个断言为 `abs(m16 - expected_es) = 0.0621 > 0.03 [已核]`。因此该已知答案测试确实能检测到对应实现被破坏；测试副本未写回仓库。

## 3. 按实现审查请求 §2.2 判断

### 3.1 B1 DP 未匹配项零代价：明确推荐修正

**结论：需在冻结前修正。推荐“固定阶段罚分 + 固定真实分母”，不推荐只比较共同对，也不推荐用祖先/后代位置补值。**

建议把登记细则写成：对候选 π，在每个阶段 s、真实目标 cell-stage 对集合上，缺失的真实 cell-stage 计 `R_s^2` 固定罚分；有记录的对按平方位置误差计分。DP 用这个 padded cost 选择一次 π，π 继续贯穿 P1–P4。随后 P1/P2 也应按固定的真实 cell-stage 分母计算，不能在指标函数里重新取 intersection；P3 对缺失端点应有同样预登记的缺失惩罚（等价的归一化罚分可取 1），P4 现有 FN 机制保留。这样没有引入新模型，也没有用训练数据推断缺失位置。

理由：

- “只在双方都有记录的对上比较”正是当前覆盖率偏差的来源；
- 用最近祖先/后代位置会变成额外插补模型，且会把评分问题和生成模型混在一起；
- `R_s^2` 是登记中已有的同阶段、同物理量尺度，透明且可复核；
- 不应只在 DP 中加罚分而继续让 P1/P3 丢掉缺失项，否则 π 修正和终点评分仍不一致。

影响量级（不是修正后的正式结果）：全 17 折 JSON 中，`L1` 的平均覆盖率为 **0.858706、平均交换 175.843 次**，`L2_B1` 为 **0.992060、平均交换 5.057 次**，均来自 `runs/run_m1_baselines/20261124_174712/m1_baselines_and_power.json`，由 `scripts/run_m1_baselines.py @ 22b25e0` 生成并由 `f1c0bc1` 复核。[已核] 用 `data/derived/m1/baselines_stage_summary.csv` 的阶段中位归一化 RMSE 作量级估计，令 `q=1-coverage`、`r' = sqrt((1-q)r^2+q)`：

- L1：`q≈0.1413`，`r≈2.9283 → r'≈2.7395`，约 **0.19** 的归一化量级变化；
- L2_B1：`q≈0.00794`，`r≈1.2404 → r'≈1.2387`，约 **0.002**。

这只是保持当前 π 的覆盖率校正估算，不能替代重新运行；重新加入罚分后 π 也可能改变。结论是 L2_B1 的数值影响很小，但 L1 的覆盖率和大量交换足以使当前 B1 分数不能视为无偏。

### 3.2 P2 全胚胎质心：需修改

报告提出的“只用子树质心会抹掉子树相对位置”是可理解的科学取舍，但它改变了已经冻结的 §2.1 句子。当前登记应二选一：

1. 按现有说明改代码，将 P2 主口径调用改为 `center_on_all_cells=False`；或
2. 在冻结前由作者正式修订说明和登记文件，明确 P2 使用全胚胎共有细胞质心，并重新确认 P2 的主终点含义。

在没有作者改说明前，我推荐选 1；不应让报告的解释替代登记口径。

## 4. 按实现审查请求 §2.3 判断

### 4.1 L1/L2 远差于 L0：通过，属于方法特性

报告中的 L1 诊断可由 `data/derived/m1/l1_same_name_diagnostic.csv` 复核。[已核] `scripts/run_m1_baselines.py @ 22b25e0` 产生的主口径 `true_test_mother_pos` 同名近邻比例为 gen 3 **0.999265**（报告四舍五入为 99.9%），gen 4 **0.998162**；而闭环 `rollout_generated_mother_pos` 在 gen 3 为 **0.539706**、gen 8 为 **0.017768**。这支持“生成位置查询造成逐代漂移”的解释，而不是身份泄漏或单纯评测代码错误。

L2 的代码在 `src/embryo4d/baselines/l2.py:196-264` 用训练折的 division `mid_off = (d1+d2)/2 - mother_end`，并用训练轨迹首末点的位移/时间拟合每细胞 chord velocity，再按 cell/founder-generation/generation 回退；这与说明的“平均速度 + 均值中点偏移”一致。其较差的长期开环表现可作为方法性质记录，不应借此重开 M1 口径。

### 4.2 fixed 60/180 min 偏低：通过

报告将其归因于固定原点下胚胎整体漂移、留一均值中位数下降；该解释与 `R_s` fixed/centered 的定义及 T2 质心漂移结果一致，且该项没有门槛。无需为此新增模型重跑。

### 4.3 10 min 的 L0 略好于 R：通过，解释数量级正确

[已核] 临时 Python 计算 `sqrt((2-1/8)/2)=0.9682458`；报告数值的观测比 `0.8727/0.8899=0.9806720`。两者在同一数量级，支持“训练 L0 与评分时各去一次质心、早期 n=8”的解释；这不是实现错误。

### 4.4 登记文件：主体通过，依赖元数据需补齐

[已核] `configs/registration/m1_registration.yaml` 共 12,371 行，SHA256 为 `c9180e3950bf95211cd46a3fb6b4fa7a1fe61e6caf6f51c1ab1c82633218443d`，与 `scripts/build_m1_registration.py @ f1c0bc1` 运行清单和报告一致。文件包含：

- 20 阶段、两套 `R_s`、评测帧规则和每阶段细胞数；
- 17 折、8 个留出根的候选列表/选择结果，主口径总留出细胞实例比例 **0.137634 [已核]**；
- P1–P4 主/敏感阈值、P3 k、P4 Delaunay/`V_eval`/`d_b` 网格与每折标定；
- B1 固定身份、可交换分裂、因果揭示、种子；
- L1 k 和逐折 σ、输入 SHA256、代码提交 `f1c0bc1`、功效模拟与 0.85 的 post-hoc note。

`0.85` 的措辞是合适的：明确说明看过数据后设置，仅作 gross-error guard，不进入主要假设检验。`e7cd1eb` 相对 `f1c0bc1` 只新增登记文件和报告，没有改变 `src/`/`scripts/`，所以登记引用生成它的 `f1c0bc1` 是可接受的。

建议补齐 `h5py`、`openpyxl`、`pytest` 版本；当前 YAML 列出了 numpy/scipy/pandas/matplotlib/nibabel/PyYAML，但项目 `pyproject.toml` 的依赖清单更长。若“各依赖包版本”按字面执行，这是登记元数据的**需修改**项，不涉及终点。每折 L1 σ、d_b 训练 F1、功效曲线更像运行产物；但 d_b 的每折最终值和输入/代码哈希应继续保留或由登记文件明确引用，不能在冻结后重新校准。

### 4.5 报告第 10 节的未完成项：主终点通过，次要输出建议补表

- 固定原点质心轨迹逐阶段表：代码在 `runner.py:587-600` 已逐折计算，但没有持久化逐阶段汇总。建议在冻结材料中补出 20 阶段表；这是报告/产物完整性问题，不是 P1–P4 公式问题。
- fixed 轴角、`L0_mean`、`L2_B1`：无需为冻结主终点重跑。轴角只依赖子细胞差向量，平移不变；`L0_mean` 没有需要解释的随机身份分裂；T5 允许 L1/L2 次要项因时间只跑主要终点。

## 5. 最终交付建议

在交给实现方前，建议按以下顺序闭环：

1. 明确采用 `R_s^2` 未匹配罚分，并将 P1/P2/P3 的 B1 缺失支持写成可执行的登记规则；新增一个异时姐妹子树的回归测试。
2. 让 P2 的 centered 实现与 §2.1 的“评分涉及细胞”一致，或由作者先改登记口径再冻结。
3. 决定 B1 接口是否要求硬防未来事件探测；若要求，移除完整未来事件在生成器对象中的可读存储。
4. 补齐登记文件依赖版本，并补出固定原点质心逐阶段次要表。

完成前两项后，我的结论可改为“实现通过，可冻结”；当前版本不建议直接冻结。
