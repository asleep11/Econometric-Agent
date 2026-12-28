# v0.3.0 开发交接

基线为 Claude 项目 agent2.0.zip。网页仍由 Starlette 提供，命令行继续支持逐步复算。新增的 LangGraph 调度器服务于网页对话接口。设计全图收录在同目录的 Econometric_Agent_LangChain.html。

## 实际运行路径

```mermaid
flowchart TD
  A[识别问题] -->|有效| B[建立或匹配案例]
  A -->|有歧义或不支持| S[返回说明]
  B -->|新分析| C[快照或联网取数]
  B -->|仅复核且样本有效| F[分发复核]
  B -->|追问| J[按有效性选择回答或暂停]
  C --> D[整合及检查样本]
  D -->|样本不足| J
  D -->|通过| E[估计及稳健性]
  E --> F
  F --> G[数据审计]
  F --> H[计算复核]
  F --> I[方法复核]
  G --> K[合并与裁决]
  H --> K
  I --> K
  K --> J
  J --> L[返回状态和回答]
```

## 代码入口

| 文件 | 负责内容 |
| --- | --- |
| econ_agent/agent/workflow.py | ResearchState、条件边、并行分支、LangChain 工具封装、SQLite 检查点 |
| econ_agent/agent/orchestrator.py | 拆分原有聊天流程，匹配案例、运行工具、输出 SSE 阶段事件、核验补充解读 |
| econ_agent/review.py | 网页和命令行共用 save_review，三路结果齐全后统一写入 |
| econ_agent/server.py | 串行处理同一服务进程的聊天写入，提供运行摘要接口 |
| tests/test_graph.py | 并行同步屏障、复核异常、无效输入、模拟取数、检查点重读 |

网页的行情节点沿用 fetch.run_fetch 的缓存与供应商顺序。默认离线使用项目快照。联网时具体来源以 data_manifest.csv 为准。新闻单独抓取，全部失败保留失败状态。模型配置独立于行情模式。完全离线演示请保持内置引擎和离线快照同时选中。

### 调度与技能边界

LangChain 按需读取源项目 .claude/skills 中 fetch-openbb、integrate-data、validate-data、run-econometrics、robustness、visualize-results、generate-report 的描述，分别绑定已有 Python 函数。工具调用由图节点决定，模型无法自选文件路径。其余 Markdown 仍作为研究规范，网页没有执行 Claude Code hooks。三路复核是并行规则程序，任一路报错会写入阻塞项，暂停数值答复。没有启用自主改写研究设计、二轮收敛或独立大模型评审。

### 状态与运行记录

每次聊天使用独立 run_id 作为 LangGraph thread_id。POST /api/chat 返回 run_id 与 status。流式 POST /api/chat/stream 的 done 事件提供相同字段。使用完整编号请求 GET /api/runs/{run_id} 可查看最近写入的步骤、案例、快照、模型批次和复核状态。complete 表示本次对话处理完成，扩展模型的单项警告仍须查看阶段记录。paused 表示暂停，stop 表示输入阶段已停止，incomplete 表示尚未写入终态。

检查点保存在 .research/checkpoints.sqlite，本地保存研究状态，不保存外部模型配置与对话历史。数据库可能含案例数据，不应随代码分发。新会话仍按 case_id 读取已有产物，目前仅支持查询历史状态，未提供从异常节点自动续跑的接口。服务适合本机单用户，未实现账户隔离。勿将服务直接暴露到公网。

### 验收

Python 3.12 新环境安装 requirements.txt 和可编辑项目，执行 python -m pytest。Linux 下 47 项通过，1 项 Windows 批处理启动测试跳过。真实回环端口验证了首页、健康接口、流式归因、运行摘要、复现 ZIP 下载和完整性。使用自带 2026-12-18 中际旭创快照。未验证真实行情、外部模型、Windows 双击和浏览器点击交互。

联网依赖与基础依赖通过 pip 和 uv 联合解析。联网安装为选配，未向真实供应商发送请求。
