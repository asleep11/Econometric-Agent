"""v0.7.1 data hub: discover, fetch, verify and describe data beyond single stocks.

Covers rates and bonds, futures and options, FX, national and provincial macro
statistics, policy-rate events (Fed, LPR, RRR), and central/local government
documents. Every fetched series is stored as an immutable snapshot and every
number in an answer is read back from hub_runs/<run_id>/results.json.
"""
from .catalog import CATALOG, BY_KEY, search  # noqa: F401
from .planner import make_plan  # noqa: F401
