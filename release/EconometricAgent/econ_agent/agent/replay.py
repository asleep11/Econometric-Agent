"""Run generated code only in a fresh Monty worker, without mounts or callbacks."""
import hashlib
import json
from pathlib import Path

def evaluate(code,data):
    from pydantic_monty import Monty
    if not isinstance(code,str) or not 1<=len(code)<=24000:
        raise ValueError("代码长度应为1至24000字符")
    limits={"max_feed_duration_secs":8,"max_turn_duration_secs":8,"max_memory":96*1024**2,
            "max_recursion_depth":100,"max_total_sleep_secs":0}
    with Monty(max_processes=1,request_timeout=12) as pool:
        with pool.checkout(limits=limits) as session:
            result=session.feed_run(code,inputs={"data":data},print_callback=lambda *args:None)
    if not isinstance(result,dict) or not isinstance(result.get("metrics"),dict) or not result["metrics"]:
        raise ValueError("最后一行须返回含非空 metrics 字典的表达式，请勿只打印")
    if result.keys()-{"metrics","curves"}:
        raise ValueError("返回字段仅支持 metrics 和 curves")
    metrics=json.dumps(result["metrics"],ensure_ascii=False,allow_nan=False)
    if len(metrics)>3400 or len(json.dumps(result,allow_nan=False))>5000000:
        raise ValueError("结果过大，请把摘要限制在3400字符内，长序列放入 curves")
    return json.loads(json.dumps(result,allow_nan=False))

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    for name in ["analysis.py.txt","data.json","result.json"]:
        if digest(folder/name)!=manifest[name]:
            raise SystemExit("文件已变化 "+name)
    actual=evaluate((folder/"analysis.py.txt").read_text(encoding="utf8"),
                    json.loads((folder/"data.json").read_text(encoding="utf8")))
    if actual!=json.loads((folder/"result.json").read_text(encoding="utf8")):
        raise SystemExit("复算结果不一致")
    print("Replay OK")
