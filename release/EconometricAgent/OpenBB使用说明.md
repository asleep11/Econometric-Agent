# 通用聊天的 OpenBB 行情接入

Windows 解压后双击 start_openbb.bat，macOS 或 Linux 运行 bash start_openbb.sh。首次启动会安装项目指定的依赖并初始化 OpenBB。选择「联网取数」，使用支持工具调用的模型。离线模式不会发起行情请求。

可先问「请用 OpenBB 获取中证500从2024年3月4日到2024年3月31日的日收盘点位。列出实际来源、首末日期和样本条数。若失败，请说明原因。」

通用研究工具 get_series 接受以下参数。

```json
{"id":"index:sh000905","start":"2024-03-04","end":"2024-03-31","provider":"openbb"}
```

- 省略 provider 或传 auto，优先使用 OpenBB 的 yfinance 扩展。缺少扩展、请求失败、日期重复或覆盖不足时再尝试 AKShare。一次请求只采用一个来源，不拼接两种口径。
- 传 openbb 或 akshare 时，本次工具调用只请求指定来源。自然语言指令由模型解析，可从日志核对实际参数。
- 此选择适用于 index: 沪深指数和 stock: A 股日线。宏观、期货等沿用原目录。指数按点位记录，个股在 OpenBB 下仅做拆股调整，在 AKShare 下不复权。均不代表含分红总收益。
- OpenBB 的指数目录不含部分沪深代码。程序通过 obb.equity.price.historical 传入原指数代码（中证500为 000905.SS），不替换为 ETF。能否获取完整历史由上游数据源决定。
- 在 hub_runs 下对应运行的 tool_log.json 查看 market_data，包含供应商尝试顺序、错误类别、成功接口及口径。成功序列保存在 s*.csv。覆盖检查只筛查明显缺口，未逐日对照交易所日历。

此增量版另修复部分完成状态的 LangGraph 路由。未增加策略回测或重做完整研究流程。
