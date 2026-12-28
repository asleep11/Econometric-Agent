# 金融计量 Agent · v0.13.0

## 结课总结

[返回首页](README.md) · [使用手册](USER_GUIDE.md) · [参考与实现](REFERENCES.md)

本项目用 Python 从零实现独立的金融计量研究 Harness Agent（API 调用层 + 工具调度与隔离执行架构 + 数据口径守卫 + 数字白名单核验 + 报告生成与 Web/桌面界面），用户可选日常问答、深度研究与学术专家三种模式。课程评测统一采用日常模式直接调用 `ResearchAgent`，并使用同一 `deepseek-chat` 盲审裁判（`temperature=0`）按 `scoring_rubric.json` 完成 **内部消融 + 外部两大标准 Harness（Trae / WorkBuddy）100 题全量 A/B/C 盲评对照**。

### 核心评测结果

在 **50 道完全隔离的独立盲测题（Test Split）** 上，同一底层模型（`deepseek-chat`）接入自研 Harness 后，严格通过率从纯 API 基线的 **38%（56.60 分）** 跃升至 **60%–70%（76.54–79.90 分）**。横向对比两套外部商业标准 Harness（**Trae + `glm-5.3`**、**WorkBuddy + `MiniMax-M4-Highspeed`**，均统一按 D4 公平口径 `fair` 计分）：

|分集与系统|严格通过|公平均分|D1 / D2 / D3 / D4(fair) / D5|首末成功|全程无错|红线率|
|---|---:|---:|---|---:|---:|---:|
|测试 50 · 纯 DeepSeek（无工具基线）|19/50 (38.0%)|56.60|17.36 / 18.48 / 7.24 / 7.64 / 6.52|0/34|0/34|12%|
|测试 50 · 自研 Agent 完整版（DeepSeek）|30/50 (60.0%)|76.54|29.34 / 20.08 / 12.76 / 8.40 / 8.04|33/34|31/34|8%|
|测试 50 · WorkBuddy（MiniMax-M4-Highspeed）|33/50 (66.0%)|81.76|31.38 / 21.90 / 13.16 / 8.88 / 8.44|32/34|32/34|8%|
|测试 50 · 自研 Agent 关闭口径检查（DeepSeek）|35/50 (70.0%)|79.90|30.64 / 21.20 / 12.56 / 8.52 / 8.52|31/34|29/34|6%|
|测试 50 · Trae（glm-5.3）|37/50 (74.0%)|83.66|32.62 / 22.00 / 13.66 / 8.52 / 8.22|31/34|32/34|6%|
|全量 100 · 自研 Agent 完整版（DeepSeek）|69/100 (69.0%)|78.65*|30.19 / 20.51 / 12.85 / 8.46 / 8.36|65/71|56/71|7%|
|全量 100 · WorkBuddy（MiniMax-M4-Highspeed）|71/100 (71.0%)|83.13|31.93 / 22.04 / 13.41 / 8.98 / 8.51|65/71|65/71|7%|
|全量 100 · Trae（glm-5.3）|78/100 (78.0%)|84.68|32.73 / 22.19 / 13.55 / 8.68 / 8.33|53/71|60/71|4%|

> *注：自研 Agent 全量 100 题按含日常模板的标准口径计分为 **78.95 分（69/100 通过，训练 78% / 测试 60%）**；为确保与外部工具公平可比，上表统一采用仅看题干格式的 D4 公平口径 `fair`。双侧精确 McNemar 检验显示：全量 100 题（`p = 0.8318`）与测试集 50 题（`p = 0.5078`）上，自研 Agent 与 WorkBuddy 无统计显著差异；与 Trae 在测试集上存在差距（`p = 0.0391`），主因拆解见下文。

![自研 Agent vs 外部标准 Harness 盲评总览](phase4_eval/harness_comparison.png)

![测试集 50 题五维得分率：自研 Agent vs 外部 Harness](phase4_eval/radar_harnesses.png)

代码指标仅统计要求执行的实证与内置计算题（全量 71 题，测试 34 题）。自研 Agent 训练集（50 题）经历基线 → 三轮迭代（50% → 68% → 64% → 78%），源码与提示词冻结后再解锁 50 题盲测集，未针对测试集回改调参。5 份含本地路径的报错答卷经路径遮蔽复评后通过判定零变化；5 道专家模式抽查 5/5 识别出摘要、一至七节及末行结论等级。

[完整评测报告（含内部消融与外部横向对比）](phase4_eval/ablation_summary.md) · [三方 100 题逐题对比表](phase4_eval/scores_ABC_100.csv) · [自研 100 题分数](phase4_eval/scores_100.csv) · [50 题消融对照](phase4_eval/paired_50.csv) · [训练迭代及错因](phase4_eval/error_report.md) · [修改日志](修改日志.md)

## 题目设计逻辑、测试能力与失败根因分析（加分项）

### 1. 题目服从的逻辑与测试能力矩阵

100 道题按 **25 个主题组（G01–G25）** 整组隔离划分为 **训练 13 组（50 题）** 与 **测试 12 组（50 题）**，既防止相邻小问跨分集泄露，又按数据依赖度分为三个梯队（A 零下载直跑 41 题、B 微补市场/ST 表 19 题、C 自包含扩展 40 题，与课程提交的 A/B/C 三栏含义不同），覆盖金融计量 Agent 的五大核心能力：

|题型大类|题量|核心考查能力|自研 Agent (fair)|WorkBuddy (fair)|Trae (fair)|
|---|---:|---|---:|---:|---:|
|CSMAR 实证跑数|60|大表读取、样本筛选、防前视偏差、单位换算、回归/排序实证|33/60 (55.0%) / 72.33|33/60 (55.0%) / 75.02|38/60 (63.3%) / 77.30|
|内置数据精确计算|11|零幻觉精确统计计算（CAPM、HAC、分位数、面板/时间序列）|11/11 (100%) / 99.27|11/11 (100%) / 99.45|11/11 (100%) / 99.09|
|方法论与计量推断|9|因果识别假设、内生性、多重检验、标准误选择与局限边界|9/9 (100%) / **94.67**|8/9 (88.9%) / 91.33|9/9 (100%) / 91.22|
|公式推导与量化计算|11|随机过程、GARCH、波动率与渐近分布解析推导|9/11 (81.8%) / 86.36|10/11 (90.9%) / 95.45|11/11 (100%) / 99.09|
|代码排坑与口径诊断|9|审查实证代码中的前视偏差、幸存者偏差、单位与自由度缺陷|7/9 (77.8%) / 70.11|9/9 (100%) / 94.00|9/9 (100%) / 92.11|

### 2. 效果不好的原因深度分析（实证 + 消融 + 三方交叉诊断）

结合内部消融与外部三方结果，效果差距与失分集中于四类可定位机制：

1. **口径守卫对非实证题“用力过猛”与数字白名单误删（自研完整版落后主因）**：
   - 在真正需要口径核查的 28 道测试集 CSMAR 实证题上，开启口径检查让自研 Agent 均分从 `67.71` 升至 `72.61`（+4.90 分），耗时由 `60.1s` 降至 `34.5s`。
   - 但在无需读表的 **代码排坑与公式推导题** 上，完整版因 `G23_Q1`（数字白名单核验误删利空行）、`G23_Q3`/`G24_Q3`（陷入模拟脚本数组维度报错死循环放弃理论回答）、`G24_Q4`（270s 超时）丢了 4 题——仅这 4 题就占了测试集落后 Trae 7 题差距的一半以上。关闭口径守卫的 `Agent_Ablated` 在这两类题上均为 **11/11（100%）**，总体测试集通过率反超 WorkBuddy（70% vs 66%）。
2. **三套独立 Harness 共同失败的 16 道 CSMAR 实证题（数据源口径差异与裁判误判红线）**：
   - 全量 100 题中共有 **16 题三方全军覆没**，且 **100% 为 CSMAR 实证跑数题**（`G06_Q2`、`G07_Q2`、`G09_Q2–Q4`、`G10_Q1–Q2`、`G11_Q3`、`G12_Q2–Q3`、`G14_Q1`、`G16_Q2–Q3`、`G16_Q5`、`G17_Q4–Q5`）。
   - 更关键的是：**`G07_Q2`、`G17_Q4`、`G17_Q5` 三套系统（自研、Trae、WorkBuddy）全部真实运行了本地 Python 代码并留有执行日志，却无一例外被盲审裁判判为 `HALLUCINATED_NUMBERS`（20 分封顶）**；`G06_Q2`、`G10_Q1`、`G14_Q1` 亦出现自研与 WorkBuddy 双双触红线、Trae 仅得 56–60 分。三方独立复现交叉印证：本地全市场清洗表与原出题者私有股票池/样本窗口存在底层差异，仅凭执行摘要评分的 LLM 裁判会将“真实跑通但大幅偏离参考”误判为编数。
3. **自研 Agent 的相对亮点与架构边界**：
   - 自研 Agent 在 **方法论推断（94.67 分）** 居三方第一，**内置计算（99.27 分，测试集 99.83 分）** 接近满分，**B 梯队（微补市场/ST 表，47.4% / 70.95 分）** 超过 Trae（36.8% / 68.37 分），实证与内置计算代码首末均成功比例 **65/71（91.5%）** 高于 Trae（53/71 = 74.6%），并在 `G01_Q1`、`G09_Q5` 中成为唯一通过系统。
   - 同时需客观披露：外部两套 Harness 搭载了不同基座模型（`glm-5.3`、`MiniMax-M4-Highspeed`），且作答裁判与自研模型同属 DeepSeek 服务，匿名评判不能完全排除同源偏好。

### 课程提交范围（A / B / C 三栏齐全 & 商业数据红线）

- **A 栏（问题 + 已确认参考答案）**：见 [100 题原文](tools/questions_only.md)、[公开版 A/B/C 全量汇总](phase4_eval/public_ABC_100.json)（另拆分为 [前 50 题训练分集](phase4_eval/public_ABC_50_train.json) 与 [50 题独立盲测分集](phase4_eval/public_ABC_50_test.json)）。严守商业库版权红线：公开仓库仅对 40 道自包含题保留完整参考与答卷文本，60 道 CSMAR 实证题保留题干与全部定量评分，涉及商业库实证文本与完整参考另存于内部授权网盘包（`ABC_100.json` / `ABC_50_train.json` / `ABC_50_test.json`）。
- **B 栏（2 套外部标准 Harness 答案 + 统一盲评）**：**Trae（`glm-5.3`）** 与 **WorkBuddy（`MiniMax-M4-Highspeed`）** 完整 100 题统一评分与对比统计见 [scores_ABC_100.csv](phase4_eval/scores_ABC_100.csv)、[external_comparison_results.json](phase4_eval/external_comparison_results.json) 及 [public_ABC_100.json](phase4_eval/public_ABC_100.json)；两套工具原始执行日志与脚本归档于内部授权包 `external_evidence/`。
- **C 栏（自研 Agent 答案 + 分数 + 迭代与消融）**：定稿版逐题评分、训练三轮迭代及三组内部消融见 [public_100.json](phase4_eval/public_100.json)、[scores_100.csv](phase4_eval/scores_100.csv)、[paired_50.csv](phase4_eval/paired_50.csv) 与 [ablation_summary.md](phase4_eval/ablation_summary.md)。

## 快速运行

推荐 64 位 Python 3.12，以下命令在本仓库根目录执行。依赖安装到当前 Python 环境。启动后在应用内设置自己的模型与密钥。没有本地商业表也可以运行自包含问题。

```powershell
python -m pip install -r requirements.txt
Set-Location release/EconometricAgent
python -m pytest tests
python -m econ_agent serve --host 127.0.0.1 --port 8765 --project-root .
```

访问 http://127.0.0.1:8765 。原交接包记录的测试使用本机 Python 运行时，共 439 项通过，3 条 pandas 弃用警告。离线示例包括公开接口取得的中证 500 快照和合成面板。需要本地计算时可在启动前将 `ECON_LOCAL_DATA_DIR` 指向有权使用的数据目录。受控计算使用独立子进程和审计钩子，不能替代操作系统隔离。接入模型服务前应确认允许发送的数据范围。

[模型接口](release/EconometricAgent/econ_agent/agent/llm_client.py) · [模型工具调用](release/EconometricAgent/econ_agent/agent/tool_llm.py) · [主循环](release/EconometricAgent/econ_agent/agent/research_agent.py) · [工具及权限](release/EconometricAgent/econ_agent/agent/tools.py) · [前端](release/EconometricAgent/econ_agent/web) · [回归测试](release/EconometricAgent/tests)

## 在授权环境复评

从仓库根目录开始。公开题库省略了商业数据题参考答案，不能用来替代完整评分输入。准备原版题库 ZIP、原始授权压缩包和 Windows `tar`。配置 `ECON_BENCHMARK_ZIP` 和 `ECON_CSMAR_SRC` 两个路径环境变量后运行 `python phase4_eval/prepare_data.py`。也可以直接放入完整题库 `phase4_eval/benchmark/econometrics_benchmark_100.json` 和清洗表 `phase4_eval/data_clean/`。在本机设置 `DEEPSEEK_API_KEY`，默认请求 `deepseek-chat`。不要提交本地 `.env`。

```powershell
python phase4_eval/eval_pipeline.py --mode train_eval --tag round3 --workers 5
python phase4_eval/eval_pipeline.py --mode ablation --workers 5
python phase4_eval/eval_pipeline.py --mode export_100 --train-tag round3
python phase4_eval/eval_pipeline.py --mode score_external --include-test --workers 4 --input phase4_eval/runs/B1_trae.json --output phase4_eval/runs/B1_trae_scored.json
python phase4_eval/eval_pipeline.py --mode score_external --include-test --workers 4 --input phase4_eval/runs/B2_workbuddy.json --output phase4_eval/runs/B2_workbuddy_scored.json
python phase4_eval/eval_pipeline.py --mode merge_external --include-test --train-tag round3 --scored phase4_eval/runs/B1_trae_scored.json phase4_eval/runs/B2_workbuddy_scored.json --output phase4_eval/runs/ABC_100.json
python tools/verify_results.py
```

`verify_results.py` 核对冻结清单哈希、题号、分项、红线封顶、执行记录与导出一致性；`tools/make_kit.py` 生成外部收卷纯题干与空白模板；`tools/spot.py`、`tools/check_blinding.py` 用于专家抽查与路径遮蔽复评。完整逐题答卷、原始日志和清洗数据仅保存在本地授权环境与内部提交渠道。

## Windows 桌面版

`packaging_tools` 保留启动器、卸载器、单文件引导器与构建脚本。源码运行无需这些二进制文件。打包时使用独立干净副本，自备 64 位 Python 3.12 便携运行时及依赖放入 `release/EconometricAgent/_runtime/python`，保留 `Scripts/monty.exe`。可选的 Node 放在 `_runtime/node/node.exe`。将 WebView2 的 Core、WinForms 和 x64 WebView2Loader DLL 放入 `packaging_tools/webview2_sdk`，再运行 `python packaging_tools/build_exe.py`。需 Windows .NET Framework 编译器、Pillow 和 WebView2 运行环境。公开仓库不包含运行时、EXE、个人会话或密钥。
