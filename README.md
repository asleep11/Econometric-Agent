# Econometric Agent ｜ 金融计量研究助手

**把一句金融问题变成一份可以复查的研究结果。** 模型负责理解问题和选择工具，Python 负责计算。你可以沿着数据来源、样本口径和估计记录，追溯一项结论是怎样得到的。

**[下载完整项目 ZIP](https://github.com/asleep11/Econometric-Agent/raw/refs/heads/main/Econometric-Agent-v0.13.0.zip)** · [使用手册](USER_GUIDE.md) · [源码导读](SOURCE.md) · [设计参考与方法来源](REFERENCES.md) · [完整评测报告](EVALUATION.md) · [应用源码](release/EconometricAgent) · [100 道题](tools/questions_only.md)

## 先试一道题

> 上周光通信跑赢大盘了吗？

这句话没有指定行业指数和市场基准。一次实际测试中，Agent 用**申万通信**代理光通信，用**沪深 300**代表大盘，以 2026 年 12 月 18 日收盘为基准，比较截至 25 日的周涨跌幅。两者分别为 −12.25% 和 −2.20%，周收益差为 **−10.05 个百分点**。如果改用光模块个股组合，答案可能不同。周报中要保留这个口径，才便于读者复查。

| 模式 | 适合谁 | 项目测试问题 | 可以检查的产物 |
| --- | --- | --- | --- |
| 日常使用 | 投研人员 | 光通信与大盘相比表现怎样？ | 行情周报、涨跌幅对比图、基准说明 |
| 深度研究 | 论文写作者 | 地方化债如何影响国企融资约束？ | 研究计划书、文献线索、变量表、识别设计和数据包 |
| 学术专家 | 实证研究者 | 支持回购和股东增持的再贷款会改善股市流动性吗？ | 个股价差示例、事件研究图、事件窗口图及窗口稳健性图 |

以上是三个不同任务。研究计划为后续实证提出假设，单只股票的价差图只描述该样本的变化。

## 快速上手

**无需 API Key，先跑一个离线示例。** 下载并解压仓库，或克隆后进入根目录。推荐 Python 3.12。

```bash
git clone https://github.com/asleep11/Econometric-Agent.git
cd Econometric-Agent
python tools/offline_demo.py
```

这条命令仅使用标准库，核对公开文件和三方得分，再用 150 家模拟企业计算多期 DID。更换对照组后，处理当期的估计值从 1.3599 变为 1.3807。查看[示例解读](USER_GUIDE.md#离线复现)。

**启动完整网页应用**（Windows PowerShell，在仓库根目录执行）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/offline_demo.py --iv
Set-Location release\EconometricAgent
..\..\.venv\Scripts\python.exe -m econ_agent serve --host 127.0.0.1 --port 8765 --project-root .
```

使用 git clone 下载完整仓库时，Windows 也可以在仓库根目录执行 `python quickstart.py --web`，它会先进行离线检查，再启动网页版。

打开 [本机页面](http://127.0.0.1:8765)，选择「API 与模型配置」，填写自己的模型配置。也可双击 [start_web.bat](release/EconometricAgent/start_web.bat) 启动。macOS、Linux、OpenBB、IMA 和疑难排查见[使用手册](USER_GUIDE.md)。

## 工具怎样协作

1. **界定问题。** 识别描述、预测、归因或因果推断任务，确定样本、日期和比较基准。
2. **准备数据。** 行情适配器转换证券代码、规范返回字段，记录来源与可用性。研究者可以提供本地数据。
3. **估计和复核。** [调度器](release/EconometricAgent/econ_agent/agent/orchestrator.py)管理工作流，[研究循环](release/EconometricAgent/econ_agent/agent/research_agent.py)调用工具，[核对程序](release/EconometricAgent/econ_agent/agent/verifier.py)检查输出。专家流程还会要求确认设计。
4. **交付证据。** 区分观察到的变化、统计关联和有识别假设支持的因果解释。复跑一致只说明相同程序得出了相同结果。

参考了 OpenBB 的数据接口设计及 Pedro H. C. Sant’Anna 的研究工作流。关于 Orchestrator 审核、分期 DID、内生性检验及对应的技能文件，见[参考与实现对照](REFERENCES.md)。

## 100 题评测

50 道训练题用于三轮优化，另外 50 道题用于独立测试。表中为统一格式口径下的分数。各系统基座模型不同，方法类 9 题是全题库的一个子集。

| 系统 | 全部 100 题均分 | 独立测试均分 | 独立测试通过 | 方法与推断 9 题均分 |
| --- | ---: | ---: | ---: | ---: |
| Econometric Agent · DeepSeek | 78.65 | 76.54 | 30/50 | **94.67** |
| TRAE · GLM-5.3 | **84.68** | **83.66** | **37/50** | 91.22 |
| WorkBuddy · MiniMax-M4-Highspeed | 83.13 | 81.76 | 33/50 | 91.33 |

保持 DeepSeek 不变，纯模型在测试集通过 19 题，接入完整工作流后通过 30 题。关闭口径检查时通过 35 题。额外检查会增加部分推导与代码诊断题的负担，后续可按题型启用。

![独立测试与分类表现](phase4_eval/harness_comparison.png)

[逐题明细](phase4_eval/scores_ABC_100.csv) · [公开答卷](phase4_eval/public_ABC_100.json) · [评分规则](phase4_eval/benchmark/scoring_rubric.json) · [消融与局限](phase4_eval/ablation_summary.md)

## 目录与公开范围

| 路径 | 内容 |
| --- | --- |
| [release/EconometricAgent](release/EconometricAgent) | 应用本体、前端、Python 包、三种模式、技能、测试和样例 |
| [packaging_tools](packaging_tools) | Windows 桌面版构建脚本及启动器源码 |
| [phase4_eval](phase4_eval) | 公开版答卷、得分、图表、评测与校验记录 |
| [tools](tools) | 离线演示、题库、核验与收卷工具 |

公开版提供 40 道自包含题的参考与答卷，以及 60 道依赖授权数据的题干和量化评分。商业数据库原表、受限答卷原文、私人知识库配置、用户会话、预装运行时和内部 EXE 均不随仓库分发。

## 团队

- **刘华添** · 产品功能设计
- **曹逢昌** · Benchmark 对齐与 Agent 优化

如果这套工具对你的研究有帮助，欢迎点亮右上角的 **Star**。提交 Issue 时，请附可复现的最小示例，并先移除个人密钥和受限数据。
