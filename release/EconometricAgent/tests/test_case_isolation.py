from test_auto_ima import client, _make_full_project


def test_ambiguous_requests_do_not_run_demo(tmp_path):
    root, _ = _make_full_project(tmp_path)
    c = client(root)
    for msg, active in [
        ("怎么理解？", None),
        ("请分析 Oracle 的负债", "300308_2026-12-18"),
        ("新易盛跌了多少？", "300308_2026-12-18"),
        ("中际旭创今天跌了多少？", None),
        ("帮我分析大盘", None),
    ]:
        data = c.post("/api/chat", json={"message": msg, "active_case_id": active}).json()
        assert data["case_id"] is None and "中际旭创" not in data["reply"]
        assert "日期" in data["reply"]


def test_switch_stock_without_snapshot(tmp_path):
    root, _ = _make_full_project(tmp_path)
    data = client(root).post("/api/chat", json={
        "message": "新易盛 2026-12-18 跌了多少？",
        "active_case_id": "300308_2026-12-18", "offline": True,
    }).json()
    assert data["case_id"] == "300502_2026-12-18"
    assert "暂停" in data["reply"] and "中际旭创" not in data["reply"]
