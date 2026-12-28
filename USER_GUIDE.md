# 使用手册 ｜ Econometric Agent v0.13.0

[项目首页](README.md) · [设计参考](REFERENCES.md) · [评测报告](EVALUATION.md)

## 选择入口

| 目标 | 从哪里开始 | 需要准备什么 |
|---|---|---|
| 先看项目能做什么 | 下方离线复现 | Python 3.11 或更高版本，推荐 3.12 |
| 对话、查行情、起草研究计划 | 网页应用 | 应用依赖、模型服务，按需开通数据接口 |
| 用自己的面板做估计 | 网页右上角「专家研究流程」 | 研究设计和数据表，先用模拟数据熟悉流程 |
| 核对课堂成绩 | [逐题表](phase4_eval/scores_ABC_100.csv) | 无需联网或调用模型 |

## 离线复现

在 GitHub 首页点 **Code → Download ZIP**，解压后打开包含本手册和 `requirements.txt` 的目录。在该目录打开终端。

```bash
python tools/offline_demo.py
```

脚本仅用 Python 标准库，先检查 187 个文件，然后读取三方逐题分数，最后用[模拟面板](release/EconometricAgent/examples/expert_did_demo.csv)比较两种对照组。输出里有以下内容。

| 核对项 | 预期值 |
|---|---|
| 文件 | 185 个与课程冻结清单一致，2 个有公开版隐私调整 |
| 自研 Agent | 全量 78.65 分，独立测试 30/50，方法与推断 9/9 |
| 模拟企业 | 150 家，2018 和 2020 年两个处理批次 |
| 处理当期的 ATT | 从未处理组 1.3599，尚未处理组 1.3807 |

两种估计的差异来自对照样本的选择。模拟数据用于演示估计器，数值不能解释为实际政策效果。

## 启动网页

**Windows 快速启动**。进入 [release/EconometricAgent](release/EconometricAgent)，双击 `start_web.bat`。它在应用目录创建环境，首次运行会联网安装依赖。建议在新解压的副本里运行，避免与已有虚拟环境冲突。

**Windows 手动启动**。在仓库根目录打开 PowerShell。下面的命令使用独立环境，无需激活脚本。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools/offline_demo.py --iv
Set-Location release\EconometricAgent
..\..\.venv\Scripts\python.exe -m econ_agent serve --host 127.0.0.1 --port 8765 --project-root .
```

**macOS / Linux**。从仓库根目录执行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/offline_demo.py --iv
cd release/EconometricAgent
../../.venv/bin/python -m econ_agent serve --host 127.0.0.1 --port 8765 --project-root .
```

打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。运行时保留终端窗口，结束时在终端按 Ctrl+C。端口占用时将命令中的 `8765` 改成 `8766`，同时修改浏览器地址。

## 模型与数据

1. 在页面右上角选择「API 与模型配置」。按服务方提供的信息选择协议，填写地址、模型名和 Key，再点「保存并设为当前模型」。有本地 Ollama 时也可选择本地服务。
2. 首次验证可问“解释为什么用事件前一天作基准，并列出需要的字段”。按需开启联网或上传自己的数据。第三方模型可能收费。
3. 模型设置默认保存在当前浏览器。不要将密钥写入共享包，尽量不要把带用户配置的目录复制给别人。提交 Issue 前移除个人文件路径、API Key、授权数据和原始响应。

### 可选接口

- **OpenBB**。手动安装方式下，回到仓库根目录，在所用虚拟环境中运行 `python -m pip install -r release/EconometricAgent/requirements-live.txt`。Windows 未激活环境时，将 `python` 替换为 `.\.venv\Scripts\python.exe`。也可使用应用目录下的 `start_openbb.bat`。查到行情后核对来源、代码、复权口径和日期。[接口说明](release/EconometricAgent/OpenBB使用说明.md)
- **IMA**。期刊检索需要 Node.js 18+ 及本人的授权。可用 `IMA_CLIENT_ID`、`IMA_API_KEY` 或应用提供的凭据入口。中英文期刊快捷检索分别读取本机环境变量 `IMA_KB_CN` 和 `IMA_KB_EN`，填写自己有权访问的知识库 ID，在同一环境重新启动服务。两种语言都选时需配齐两项。也可手动选择个人库或直接上传有权使用的 PDF。[文献流程](release/EconometricAgent/docs/Proposal_IMA.md)
- **本地表和 iFinD**。仅接入自己有权使用的文件与终端。需要本地数据目录时配置 `ECON_LOCAL_DATA_DIR`。具体来源和支持的变量见[数据接口说明](release/EconometricAgent/数据接口使用说明.md)。

## 如何用三种模式

### 1. 日常使用 · 读懂行情

> 请比较 2026 年 12 月 21 日至 25 日光通信和沪深 300 的周表现。若使用行业代理，请写明名称。以 18 日收盘为基准，给出每日累计涨跌幅图和周收益差。

先看两条曲线是否使用同一个基准日。按百分点比较收益差，避免把成交额解释成资金净流入。改成个股组合时，请指定股票池和权重。

### 2. 深度研究 · 设计可以检验的问题

> 地方政府化债如何影响国有企业融资约束？请检索文献，区分平台国企和一般国企，分别说明财政压力缓解与隐性担保收缩的预测，给出研究计划书、变量表及证伪方案。

先核对引用，再看政策前债务暴露的定义。让 Agent 逐一说明新增借款、债务期限和融资成本的单位与数据来源。查看导出的 Markdown 计划书和研究包。研究假设、待获取字段与已估出的结果应分别阅读。

### 3. 学术专家 · 复核识别与推断

> 股票回购增持再贷款可能怎样影响流动性？用买卖价差衡量，区分政策发布时间和公司实际获贷时间，比较 10 日和 40 日事件窗口，并说明其他同期冲击。

个股事件图可用于探索。若要提出因果解释，还应确认政策暴露、比较对象与识别假设。点击「专家研究流程」，上传表格，检查样本与变量映射，核对设计后点「确认并估计」。重点阅读诊断、稳健性和结论等级。[流程与边界](release/EconometricAgent/docs/Expert_Mode_Workflow.md)

**多期 DID 示例。** 上传 `examples/expert_did_demo.csv`，选择交错 DID。

| 页面字段 | 示例列 | 含义 |
|---|---|---|
| 个体 | `firm` | 企业标识 |
| 时间 | `year` | 年份 |
| 首次处理期 | `first_year` | 首次受政策影响的年份，0 代表从未处理 |
| 结果 | `output` | 模拟产出 |
| 聚类 | `city` | 城市层级，实际研究按政策和误差结构决定 |

分别使用从未处理组和尚未处理组，比较事件时间路径、前趋势和个别批次的影响。核对每个单位的首次处理时间是否恒定。网页与离线脚本的聚类和窗口设置可能不同。

**内生性与工具变量示例。** 安装依赖后执行 `python tools/offline_demo.py --iv`。脚本模拟一个受共同因素影响的解释变量，并指定一个独立生成的工具变量。结构系数真值为 2，固定种子下 2SLS 估计约 2.0039。检查第一阶段 F、Wu–Hausman 检验和 Anderson–Rubin 区间。真实研究仍需解释工具为何只通过目标变量影响结果。

## 排查与开发

| 情况 | 处理方法 |
|---|---|
| 找不到 `econ_agent` | 确认服务启动目录为 `release/EconometricAgent`，安装和启动用同一个 Python |
| 行情为空或符号异常 | 核对交易日、证券代码、权限、复权和所选数据源 |
| IMA 连接成功但无文献 | 确认所选库的授权与 ID，缩短检索词，查验是否取得可引用原文 |
| 输出的数字值得复查 | 查看本机 `hub_runs` 中对应任务的脚本、结果、来源和重放记录，注意隐私 |
| 要运行完整测试 | 在应用目录用同一环境执行 `python -m pytest tests -q` |
| 要构建桌面程序 | 阅读[构建说明](EVALUATION.md#Windows-桌面版)及[构建脚本](packaging_tools/build_exe.py)，使用干净目录和自备运行时 |

原课程评测使用冻结源码。公开版仅调整了期刊库标识与对应测试夹具，记录在 [public_changes.json](phase4_eval/public_changes.json)。离线示例不调用模型，不复跑付费评测。
