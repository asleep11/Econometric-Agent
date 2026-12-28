(() => {
  const el = id => document.getElementById(id);
  const show = connected => {
    el("openIfindBtn").textContent = "同花顺 iFinD：" + (connected ? "已连接" : "未连接");
  };
  const call = async (path, options) => {
    const res = await fetch("/api/ifind/" + path, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "请求失败");
    show(data.connected);
  };
  el("openIfindBtn").addEventListener("click", () => { el("ifindMsg").textContent = ""; el("ifindDialog").showModal(); });
  el("ifindClose").addEventListener("click", () => el("ifindDialog").close());
  el("ifindDisconnect").addEventListener("click", async () => {
    try { await call("disconnect", { method: "POST" }); el("ifindMsg").textContent = "已断开"; }
    catch (e) { el("ifindMsg").textContent = e.message; }
  });
  el("ifindForm").addEventListener("submit", async event => {
    event.preventDefault();
    const token = el("ifindToken").value;
    el("ifindToken").value = "";
    el("ifindMsg").textContent = "正在测试连接…";
    try {
      await call("connect", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: token }) });
      el("ifindMsg").textContent = "连接成功";
    } catch (e) { el("ifindMsg").textContent = e.message; }
  });
  call("status").catch(() => {});
})();
