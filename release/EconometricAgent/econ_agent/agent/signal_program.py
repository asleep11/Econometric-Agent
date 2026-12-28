"""Interpret a small causal subset of Python syntax. No eval, imports or user callables."""

import ast
import operator
import numpy as np
import pandas as pd

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Gt: operator.gt,
    ast.Lt: operator.lt,
    ast.GtE: operator.ge,
    ast.LtE: operator.le,
}
WINDOWS = {"lag", "mean", "std", "min", "max"}


def signal(code, close, *, variables=None):
    if not isinstance(code, str) or len(code) > 800:
        raise ValueError("程序须为 800 字以内的 Python 公式")
    tree = ast.parse(code.strip())
    if len(list(ast.walk(tree))) > 160 or not tree.body or not isinstance(tree.body[-1], ast.Expr):
        raise ValueError("最后一行必须是仓位表达式，程序最多 160 个语法节点")
    env = {"close": close, "ret": close.pct_change(fill_method=None)}
    if variables is not None:
        env = dict(variables)

    def scalar(n):
        if isinstance(n, ast.Constant) and type(n.value) in (float, int) and abs(n.value) <= 1e6:
            return n.value
        raise ValueError("需要有限的数值常量")

    def read(n):
        if isinstance(n, ast.Constant):
            return pd.Series(float(scalar(n)), index=close.index)
        if isinstance(n, ast.Name) and n.id in env:
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -read(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](read(n.left), read(n.right)).replace([np.inf, -np.inf], np.nan)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in OPS:
            a, b = read(n.left), read(n.comparators[0])
            return OPS[type(n.ops[0])](a, b).astype(float).where(a.notna() & b.notna())
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            fn = n.func.id
            if fn in WINDOWS and len(n.args) == 2:
                v, window = read(n.args[0]), scalar(n.args[1])
                if type(window) != int or not 1 <= window <= 120:
                    raise ValueError("窗口必须为 1 至 120 期，禁止前视")
                if fn == "lag":
                    return v.shift(window)
                return getattr(v.rolling(window), fn)()
            if fn == "clip" and len(n.args) == 3:
                return read(n.args[0]).clip(scalar(n.args[1]), scalar(n.args[2]))
        raise ValueError("仅允许历史窗口、算术、比较和 clip，不允许外部调用")

    for line in tree.body[:-1]:
        if (
            not isinstance(line, ast.Assign)
            or len(line.targets) != 1
            or not isinstance(line.targets[0], ast.Name)
        ):
            raise ValueError("中间行只能给新变量赋值")
        name = line.targets[0].id
        if name in env or name.startswith("_"):
            raise ValueError("变量名重复或无效")
        env[name] = read(line.value)
    out = read(tree.body[-1].value)
    if variables is not None:
        return out
    if not out.dropna().between(0, 1).all():
        raise ValueError("仓位需在 0 和 1 之间，请使用 clip 或比较运算")
    return out
