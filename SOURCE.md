# 源码导读

[首页](README.md) · [使用手册](USER_GUIDE.md) · [设计来源](REFERENCES.md)

## 跟踪一次提问

以“上周光通信跑赢大盘了吗？”为例。阅读实现时，可以沿着下面的文件检查同一问题怎样从输入变成一项可核对的计算。

| 步骤 | 阅读入口 | 应当追问什么 |
|---|---|---|
| 提问 | [前端](release/EconometricAgent/econ_agent/web/static/index.html) · [服务](release/EconometricAgent/econ_agent/server.py) | 本轮选择了什么模式、模型和数据权限？ |
| 澄清 | [意图](release/EconometricAgent/econ_agent/agent/intake.py) · [含糊问题](release/EconometricAgent/econ_agent/agent/vague.py) | 比较哪一周？“大盘”用哪个基准？ |
| 调度 | [研究循环](release/EconometricAgent/econ_agent/agent/research_agent.py) · [调度器](release/EconometricAgent/econ_agent/agent/orchestrator.py) | 哪些工作需要实际运行工具？ |
| 取数 | [行情适配器](release/EconometricAgent/econ_agent/providers/openbb_provider.py) · [字段校验](release/EconometricAgent/econ_agent/validate.py) | 代码、交易日和收盘价是否一致？ |
| 复查 | [输出核验](release/EconometricAgent/econ_agent/agent/verifier.py) · [复跑](release/EconometricAgent/econ_agent/agent/replay.py) | 文中数字能否在计算结果里找到？ |

## 深入两种研究任务

- **论文开题**　从 [IMA 检索](release/EconometricAgent/econ_agent/agent/ima.py) 与 [研究设计](release/EconometricAgent/econ_agent/agent/research_design.py) 看起，再读 [计划书生成](release/EconometricAgent/econ_agent/agent/proposal.py)。
- **政策评估**　从 [专家流程](release/EconometricAgent/econ_agent/expert/core.py) 进入 [多期 DID](release/EconometricAgent/econ_agent/panel.py) 或 [IV、RDD 与合成控制](release/EconometricAgent/econ_agent/expert/methods.py)。对照 [模拟面板](release/EconometricAgent/examples/expert_did_demo.csv) 和 [离线演示](tools/offline_demo.py) 看估计量如何随对照组改变。

## 修改或复核

[技能目录](release/EconometricAgent/.claude/skills) · [审查分工](release/EconometricAgent/.claude/agents) · [测试集](release/EconometricAgent/tests) · [构建工具](packaging_tools) · [评测流程](phase4_eval/eval_pipeline.py)

课程冻结清单跟踪 187 个文件。若修改了受跟踪代码，请保留原记录，并将新版本的复现结果单独标识。
