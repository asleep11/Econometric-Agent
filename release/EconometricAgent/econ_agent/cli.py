"""Command line entry point: `econ-agent <command> --case <dir>`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__, fetch, integrate, models, news, packaging, plots, report, review, robustness, schemas, validate
from .case import Case
from .estimate import InsufficientWindow, PipelinePaused, run_estimate

COMMON = dict(frequency="1d", unit="decimal", timezone="Asia/Shanghai", price_basis="price_return",
              available_by="trading_day_close", provider_preference="openbb,akshare,yfinance")


def _case(args) -> Case:
    case = Case(args.case)
    if not case.config_path.exists():
        raise SystemExit(f"not a case directory (missing case_config.json): {case.root}")
    return case


# --------------------------------------------------------------------------- init
def cmd_init_case(args) -> int:
    root = Path(args.case).resolve()
    root.mkdir(parents=True, exist_ok=True)
    T = pd.Timestamp(args.event_date)
    start = (T - pd.Timedelta(days=int(args.history_days))).strftime("%Y-%m-%d")
    T_str = T.strftime("%Y-%m-%d")
    cfg = {
        "case_id": root.name,
        "event_date": T_str,
        "main_window": int(args.main_window),
        "sensitivity_windows": [int(w) for w in args.windows.split(",") if w.strip()],
        "se_type": args.se_type,
        "price_basis": args.price_basis,
        "product": args.product,
        "stock_name": args.stock_name,
        "market_name": args.market_name,
        "industry_name": args.industry_name,
    }
    rows = [
        dict(variable="stock_return", instrument=args.stock, asset_class="equity", market="CN",
             start_date=start, end_date=T_str, required=True,
             purpose="被解释变量：个股日收益率", missing_handling="暂停归因，核验代码、停牌及价格口径", **COMMON),
        dict(variable="market_return", instrument=args.market, asset_class="index", market="CN",
             start_date=start, end_date=T_str, required=True,
             purpose="市场基准：宽基指数日收益率", missing_handling="缺失时只报告个股涨跌，不能估计市场贡献", **COMMON),
    ]
    if args.industry:
        rows.append(dict(variable="industry_return", instrument=args.industry, asset_class="index", market="CN",
                         start_date=start, end_date=T_str, required=False,
                         purpose="行业基准：检查行业共同波动", missing_handling="保留主分析，注明未完成行业检验", **COMMON))
    if getattr(args, "peer", None):
        rows.append(dict(variable="peer_return", instrument=args.peer, asset_class="peer_portfolio", market="CN",
                         start_date=start, end_date=T_str, required=False,
                         purpose="同行等权基准（自动剔除个股自身，避免机械重叠）",
                         missing_handling="保留主分析，注明未完成同行检验", **COMMON))
    case = Case(root)
    if case.config_path.exists() and not args.force:
        raise SystemExit(f"case already exists: {root} (use --force to overwrite config & request)")
    case.save_config(cfg)
    schemas.write_request(case.request_path, rows)
    (root / "inputs").mkdir(exist_ok=True)
    if not case.events_input_path.exists():
        pd.DataFrame(columns=["event_id", "title", "first_public_at", "timezone", "source", "source_url"]).to_csv(
            case.events_input_path, index=False, encoding="utf-8")
    print(f"case initialised: {root}")
    print(f"  event_date={T_str}  request window {start}..{T_str}  variables={[r['variable'] for r in rows]}")
    print(f"  next: econ-agent run-all --case \"{root}\"")
    return 0


# --------------------------------------------------------------------------- stages
def cmd_fetch(args) -> int:
    case = _case(args)
    out = fetch.run_fetch(case, refresh=args.refresh)
    for a in out["attempts"]:
        print(f"  {a['variable']:<16} {a['status']:<14} {a.get('provider', '')} {a.get('snapshot_id', '')} {a.get('notes', a.get('detail', ''))}")
    return 0 if all(a["status"] != "failed" for a in out["attempts"]) else 1


def cmd_integrate(args) -> int:
    s = integrate.run_integrate(_case(args))
    print(f"integrate: sample={s['n_sample']} fit={s['n_fit']} event={s['n_event']} "
          f"excluded={s['excluded_intervals']} industry_present={s['industry_present']} snapshot={s['composite_snapshot_id']}")
    return 0


def cmd_validate(args) -> int:
    st = validate.run_validate(_case(args))
    print(f"validate: status={st['status']} ({st['status_label']})")
    for r in st["reasons"]:
        print(f"  - {r}")
    return 0 if st["status"] != schemas.STATUS_PAUSE else 2


def cmd_estimate(args) -> int:
    case = _case(args)
    try:
        row = run_estimate(case)
    except (PipelinePaused, InsufficientWindow) as exc:
        print(f"estimate blocked: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"estimate: {row['run_id']} n={row['n']} beta={row['beta']:.3f} intercept={row['intercept'] * 100:+.2f}% "
          f"benchmark_contrib={row['benchmark_contribution'] * 100:+.2f}% unexplained={row['unexplained_return'] * 100:+.2f}% "
          f"p={row['p_value']:.4f}")
    return 0


def cmd_robustness(args) -> int:
    case = _case(args)
    try:
        out = robustness.run_robustness(case)
    except PipelinePaused as exc:
        print(f"robustness blocked: {exc}", file=sys.stderr)
        return 2
    for s in out["specs"]:
        detail = s.get("reason", "") if s["status"] != "ok" else f"unexplained={s['unexplained_return'] * 100:+.2f}% p={s['p_value']:.4f}"
        print(f"  window={s['window']:<4} benchmark={s['benchmark']:<9} se={s['se_type']:<9} {s['status']:<8} {detail}")
    if out["reversals"]:
        print(f"  WARNING: {len(out['reversals'])} spec(s) change the conclusion vs main")
    return 0


def cmd_plot(args) -> int:
    try:
        paths = plots.run_plots(_case(args))
    except PipelinePaused as exc:
        print(f"plot blocked: PipelinePaused: {exc}", file=sys.stderr)
        return 2
    for p in paths:
        print(f"figure: {p}")
    return 0


def cmd_report(args) -> int:
    try:
        out = report.run_report(_case(args))
    except PipelinePaused as exc:
        print(f"report blocked: PipelinePaused: {exc}", file=sys.stderr)
        return 2
    print(f"report: {out['report']}")
    print(f"readme: {out['readme']}")
    return 0


def cmd_status(args) -> int:
    case = _case(args)
    if not case.data_status_path.exists():
        print("no data_status.json yet (run validate)")
        return 1
    print(json.dumps(case.read_json(case.data_status_path), ensure_ascii=False, indent=2))
    return 0


def cmd_fetch_news(args) -> int:
    case = _case(args)
    out = news.fetch_case_events(case, lookback_days=args.lookback, lookahead_days=args.lookahead,
                                 offline=args.offline)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_review(args) -> int:
    case = _case(args)
    out = review.run_full_review(case, preserve_existing=not args.overwrite)
    for role in ("data_auditor", "compute_verifier", "method_reviewer"):
        print(f"  {role:<18} {out[role]['verdict']}")
    return 0 if out["overall_pass"] else 2


def cmd_package(args) -> int:
    case = _case(args)
    out_zip = Path(args.output) if args.output else None
    p = packaging.build_replication_package(case, output_zip=out_zip)
    print(f"package: {p}")
    return 0


def cmd_analyze(args) -> int:
    case = _case(args)
    task = args.task
    try:
        if task == "describe":
            out = models.run_descriptive_analysis(case)
        elif task == "forecast":
            out = models.run_volatility_forecast(case, horizon=args.horizon, oos_days=args.oos_days)
        elif task == "did":
            out = models.run_causal_event_study(case, pre_window=args.pre_window)
        elif task == "var":
            out = models.run_var_for_case(case, maxlags=args.maxlags, horizon=args.horizon)
        else:
            return cmd_run_all(argparse.Namespace(case=args.case, offline=args.offline, refresh=False))
    except (PipelinePaused, InsufficientWindow, ValueError) as exc:
        print(f"analyze blocked: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"analyze[{task}]: {out.get('artifacts', {}).get('report', 'ok')}")
    return 0


def cmd_serve(args) -> int:
    from .server import run_server

    run_server(host=args.host, port=args.port, project_root=Path(args.project_root).resolve())
    return 0


def cmd_run_all(args) -> int:
    case = _case(args)
    cfg = case.load_config()
    if not args.offline:
        fetch.run_fetch(case, refresh=args.refresh)

    max_ext = int(cfg.get("max_history_extensions", 3))
    ext_days = int(cfg.get("history_extension_days", 60))
    extensions = 0
    while True:
        summary = integrate.run_integrate(case)
        st = validate.run_validate(case)
        if st["status"] != schemas.STATUS_PAUSE:
            break
        if (not args.offline) and ("insufficient_fit_rows" in st["reason_codes"]) and extensions < max_ext:
            extensions += 1
            fetch.extend_request_history(case, ext_days)
            print(f"validate paused (insufficient_fit_rows): extending history by {ext_days}d "
                  f"(attempt {extensions}/{max_ext}) and refetching")
            fetch.run_fetch(case)
            continue
        break

    print(f"integrate: sample={summary['n_sample']} fit={summary['n_fit']} event={summary['n_event']}")
    print(f"validate: status={st['status']} ({st['status_label']})")
    for r in st["reasons"]:
        print(f"  - {r}")
    if st["status"] == schemas.STATUS_PAUSE:
        print("pipeline paused: see data_checks.md; no estimate was produced.")
        return 2

    row = run_estimate(case)
    print(f"estimate: {row['run_id']} beta={row['beta']:.3f} unexplained={row['unexplained_return'] * 100:+.2f}% "
          f"p={row['p_value']:.4f} (adopted)")
    rob = robustness.run_robustness(case)
    print(f"robustness: {sum(1 for s in rob['specs'] if s['status'] == 'ok')} ok, "
          f"{sum(1 for s in rob['specs'] if s['status'] == 'skipped')} skipped, {len(rob['reversals'])} reversal(s)")
    for p in plots.run_plots(case):
        print(f"figure: {p}")
    out = report.run_report(case)
    print(f"report: {out['report']}")
    return 0


def cmd_hub(args) -> int:
    import json as _json
    from pathlib import Path as _Path

    from .datahub import catalog as hc, documents as hd, events as he, hub as hh, research as hr

    if args.hub_cmd == "ask":
        out = hr.run(args.question, _Path(args.project_root), offline=args.offline,
                     progress=lambda s, st, d: print(f"[{s}:{st}] {d}"))
        print(out["answer"])
        return 0 if out["ok"] else 2
    if args.hub_cmd == "catalog":
        for v in hc.search(args.query):
            print(f"{v.key:<20} {v.frequency:<9} {v.category:<11} {v.name}  [{' / '.join(s.label for s in v.sources)}]")
        return 0
    if args.hub_cmd == "fetch":
        if args.key not in hc.BY_KEY:
            print(f"unknown variable {args.key!r}; run `econ-agent hub catalog`")
            return 2
        r = hh.fetch_variable(args.key, args.start, args.end, region=args.region, project_root=_Path(args.project_root))
        for a in r.attempts:
            print(("OK  " if a["ok"] else "FAIL") + f" {a['source']} {a['reason']}")
        if r.ok:
            print(f"snapshot {r.snapshot_id}: {len(r.frame)} rows {r.frame['date'].min()}..{r.frame['date'].max()}")
            print(r.frame.tail(5).to_string(index=False))
        return 0 if r.ok else 2
    if args.hub_cmd == "docs":
        rows, attempts = hd.search(args.query, region=args.region, start=args.start, end=args.end,
                                   limit=args.limit, include_fed=args.fed)
        for a in attempts:
            print(("OK  " if a["ok"] else "FAIL") + f" {a['source']} n={a['n']} {a['reason']}")
        for d in rows:
            print(f"{d['date']}  [{d['level']}] {d['issuer'][:20]}  {d['doc_number']}  {d['title']}\n    {d['url']}")
        return 0 if rows else 2
    if args.hub_cmd == "verify-fed":
        out = he.verify_fed(args.year, args.month, args.claimed)
        print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
        return 0 if out["status"] in ("confirmed", "premise_wrong") else 2
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="econ-agent", description="Econometric Agent deterministic engine")
    p.add_argument("--version", action="version", version=f"econ-agent {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_text):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--case", required=True, help="case directory (cases/<case_id>)")
        sp.set_defaults(func=fn)
        return sp

    sp = add("init-case", cmd_init_case, "create case_config.json, data_request.csv, inputs/events.csv")
    sp.add_argument("--event-date", required=True)
    sp.add_argument("--stock", required=True)
    sp.add_argument("--market", default="000300.SH")
    sp.add_argument("--industry", default=None)
    sp.add_argument("--peer", default=None, help="semicolon-separated peer tickers (self auto-excluded)")
    sp.add_argument("--history-days", type=int, default=420)
    sp.add_argument("--main-window", type=int, default=120)
    sp.add_argument("--windows", default="60,250")
    sp.add_argument("--se-type", default="hac", choices=["hac", "hc3", "classical"])
    sp.add_argument("--price-basis", default="price_return", choices=["price_return", "total_return"])
    sp.add_argument("--product", default="daily_price")
    sp.add_argument("--stock-name", default="个股")
    sp.add_argument("--market-name", default="市场指数")
    sp.add_argument("--industry-name", default="行业指数")
    sp.add_argument("--force", action="store_true")

    sp = add("fetch", cmd_fetch, "fetch data_request.csv via OpenBB-first with akshare fallback")
    sp.add_argument("--refresh", action="store_true")
    add("integrate", cmd_integrate, "build analysis_sample.parquet, exclusions, aligned events")
    add("validate", cmd_validate, "write data_checks.md + data_status.json")
    add("estimate", cmd_estimate, "run the main OLS and append to specification_ledger.csv")
    add("robustness", cmd_robustness, "alternative windows / SE / industry benchmark -> sensitivity.md")
    add("plot", cmd_plot, "draw figures")
    add("report", cmd_report, "write report.md + README.md")
    add("status", cmd_status, "print data_status.json")
    sp = add("run-all", cmd_run_all, "fetch (unless --offline) and run every stage")
    sp.add_argument("--offline", action="store_true", help="use existing snapshots only")
    sp.add_argument("--refresh", action="store_true")

    sp = add("fetch-news", cmd_fetch_news, "fetch timestamped news & announcements into inputs/events.csv")
    sp.add_argument("--lookback", type=int, default=3)
    sp.add_argument("--lookahead", type=int, default=3)
    sp.add_argument("--offline", action="store_true")

    sp = add("review", cmd_review, "run automated 3-agent review (data/compute/method)")
    sp.add_argument("--overwrite", action="store_true")

    sp = add("package", cmd_package, "export reproducible replication .zip bundle")
    sp.add_argument("--output", default=None)

    sp = add("analyze", cmd_analyze, "run extended econometric models (describe/forecast/did/var)")
    sp.add_argument("--task", required=True, choices=["attribution", "describe", "forecast", "did", "var"])
    sp.add_argument("--offline", action="store_true")
    sp.add_argument("--horizon", type=int, default=5)
    sp.add_argument("--oos-days", type=int, default=40)
    sp.add_argument("--pre-window", type=int, default=5)
    sp.add_argument("--maxlags", type=int, default=5)

    sp = sub.add_parser("hub", help="v0.7.1 data hub: ask, fetch variables, search government documents")
    hsub = sp.add_subparsers(dest="hub_cmd", required=True)
    h = hsub.add_parser("ask", help="plan + fetch + verify + describe for a natural-language question")
    h.add_argument("question")
    h.add_argument("--offline", action="store_true")
    h.add_argument("--project-root", default=".")
    h = hsub.add_parser("catalog", help="list fetchable variables")
    h.add_argument("query", nargs="?", default="")
    h = hsub.add_parser("fetch", help="fetch one variable")
    h.add_argument("key")
    h.add_argument("--start", required=True)
    h.add_argument("--end", required=True)
    h.add_argument("--region", default=None, help="province full name for regional variables, e.g. 广东省")
    h.add_argument("--project-root", default=".")
    h = hsub.add_parser("docs", help="search central/local government documents")
    h.add_argument("query")
    h.add_argument("--region", default=None, help="e.g. 广东 / 广州; other regions search the central library")
    h.add_argument("--start", default=None)
    h.add_argument("--end", default=None)
    h.add_argument("--limit", type=int, default=10)
    h.add_argument("--fed", action="store_true", help="also list Federal Reserve monetary press releases")
    h = hsub.add_parser("verify-fed", help="check what the FOMC did in a month")
    h.add_argument("--year", type=int, required=True)
    h.add_argument("--month", type=int, required=True)
    h.add_argument("--claimed", choices=["hike", "cut", "hold"], default=None)
    sp.set_defaults(func=cmd_hub)

    sp_srv = sub.add_parser("serve", help="launch HTML chat web interface and REST/SSE API server")
    sp_srv.add_argument("--host", default="127.0.0.1")
    sp_srv.add_argument("--port", type=int, default=8765)
    sp_srv.add_argument("--project-root", default=".")
    sp_srv.set_defaults(func=cmd_serve)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
