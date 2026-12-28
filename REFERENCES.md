# 设计参考与方法来源

[项目首页](README.md) · [使用手册](USER_GUIDE.md) · [评测设计](EVALUATION.md)

本页分别说明项目借鉴了哪些工作流、调用了哪些接口、用哪些方法做估计。文献为方法依据，软件行为以本仓库中的实现和测试为准。

## 1. OpenBB 与行情接口

参考 [OpenBB Open Data Platform](https://github.com/OpenBB-finance/OpenBB) 的 [Provider 扩展设计](https://docs.openbb.co/odp/v4/python/developer/extension_types/provider)。不同来源返回的证券代码、日期和价格字段不相同，应用通过适配器转换请求并规范结果。

- [OpenBB 适配器](release/EconometricAgent/econ_agent/providers/openbb_provider.py)处理证券代码映射、日期和收盘价字段。可选安装 OpenBB 后，程序可以实际调用股票和指数历史行情接口。
- [数据接入层](release/EconometricAgent/econ_agent/providers)同时包含 AKShare 和 yfinance 的适配器。具体来源应以该次任务记录为准。
- [fetch-openbb](release/EconometricAgent/.claude/skills/fetch-openbb/SKILL.md) 与 [validate-data](release/EconometricAgent/.claude/skills/validate-data/SKILL.md)给出取数和核对步骤。接入接口本身不授予第三方数据再分发权。

## 2. Sant’Anna 的研究工作流与 Orchestrator 审核

设计参考 Pedro H. C. Sant’Anna 的 [claude-code-my-workflow](https://github.com/pedrohcgs/claude-code-my-workflow) 与[工作流指南](https://psantanna.com/claude-code-my-workflow/workflow-guide.html)。我们借鉴了由 Orchestrator 分配任务、按阶段核验产物、让审查意见回到修订环节的思路，在金融计量任务里把审查对象具体到变量、时间窗口、数值来源和识别假设。

| 研究环节 | 本项目要回答的问题 | 对应入口 |
|---|---|---|
| 理解问题 | 用户在问描述、预测、归因还是政策效果？ | [understand-question](release/EconometricAgent/.claude/skills/understand-question/SKILL.md) · [classify-task](release/EconometricAgent/.claude/skills/classify-task/SKILL.md) |
| 方法审核 | 反事实是什么？有没有同期冲击、反向因果或样本选择？ | [check-identification](release/EconometricAgent/.claude/skills/check-identification/SKILL.md) · [方法审查](release/EconometricAgent/.claude/agents/method-reviewer.md) |
| 数据审核 | 样本与交易日是否对齐？信息当时是否可见？ | [数据审查](release/EconometricAgent/.claude/agents/data-auditor.md) · [integrate-data](release/EconometricAgent/.claude/skills/integrate-data/SKILL.md) |
| 计算复核 | 数字能否追溯到产物？更换窗口后结论是否变化？ | [计算复核](release/EconometricAgent/.claude/agents/compute-verifier.md) · [robustness](release/EconometricAgent/.claude/skills/robustness/SKILL.md) |
| 报告 | 如何界定结论强度？ | [专家审查实现](release/EconometricAgent/econ_agent/expert/review.py) · [generate-report](release/EconometricAgent/.claude/skills/generate-report/SKILL.md) |

[CLAUDE.md](release/EconometricAgent/CLAUDE.md) 描述调度规则。[Python 调度器](release/EconometricAgent/econ_agent/agent/orchestrator.py)、[工具调用](release/EconometricAgent/econ_agent/agent/tools.py)和[输出核验](release/EconometricAgent/econ_agent/agent/verifier.py)承担程序侧工作。技能文件是任务说明。不同模式按任务选用工具，不能仅凭技能目录断言某一次执行经过所有审查。

## 3. 多期 DID 与动态效应

**方法来源**　Brantly Callaway and Pedro H. C. Sant’Anna (2021). [Difference-in-Differences with Multiple Time Periods](https://doi.org/10.1016/j.jeconom.2020.12.001). *Journal of Econometrics*, 225(2), 200–230. 另见作者维护的 [did 包说明](https://bcallaway11.github.io/did/)。

当各城市的政策落地时间不同，先按首次处理期划分批次，再比较同一批次在不同时点的结果。项目先计算批次与时期对应的处理效应 ATT(g,t)，再按相对事件时间汇总。对照组可以取从未处理单位，也可以取截至比较期尚未处理的单位。

本项目的[面板估计器](release/EconometricAgent/econ_agent/panel.py)实现平衡面板、无协变量的版本。[专家流程](release/EconometricAgent/econ_agent/expert/core.py)另有数据检查、前趋势检验与稳健性分析。使用者需要论证平行趋势和无预期效应，未拒绝前趋势检验不能证明这些假设成立。项目不声称覆盖 `did` 包的全部估计方法。

## 4. 内生性、工具变量与弱工具诊断

[专家计量模块](release/EconometricAgent/econ_agent/expert/methods.py)包含 IV/2SLS、聚类稳健第一阶段、Wu–Hausman 内生性检验及 Anderson–Rubin 区间。对应的[测试](release/EconometricAgent/tests/test_expert_methods.py)使用模拟数据检验诊断行为。

| 检查 | 如何理解 |
|---|---|
| 第一阶段 | 工具能否解释内生解释变量？项目用 F 低于 10 作提示。该阈值是经验规则。 |
| Wu–Hausman | 在工具变量有效等前提下，检查外生性假设是否与数据相容。 |
| Anderson–Rubin | 工具较弱时，检查与数据相容的系数范围。 |
| 排除限制 | 必须解释工具是否可能经其他渠道影响结果，需要制度与经济机制证据。 |

方法说明可参阅 [Stata · ivregress postestimation](https://www.stata.com/manuals/rivregresspostestimation.pdf)。该手册用于解释检验，项目计算由 Python 完成。多期 DID 与 IV 是不同的识别设计，均要求研究者明确数据生成机制。

## 5. 技能与实现范围

- [金融计量专家技能](release/EconometricAgent/.claude/skills/financial-econometrics-expert/SKILL.md) · [方法目录](release/EconometricAgent/.claude/skills/financial-econometrics-expert/references/method-catalog.yaml) · [文献索引](release/EconometricAgent/.claude/skills/financial-econometrics-expert/references/bibliography.yaml)
- [专家模式实现状态](release/EconometricAgent/docs/Expert_Mode_Workflow.md) · [研究计划与 IMA](release/EconometricAgent/docs/Proposal_IMA.md) · [复现检查](release/EconometricAgent/.claude/skills/audit-reproducibility/SKILL.md)

方法目录还列出适用条件、候选后端和常见误区。是否能直接执行某个估计，应查阅实现状态和对应代码。外部项目及文献归各自作者所有，本项目由课程小组独立维护。
