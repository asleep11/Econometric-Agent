(() => {
  const el = id => document.getElementById(id);
  const form = el("form");
  let project = null;
  // A question carried over from the chat page: /static/expert.html#q=<encoded question>.
  try {
    const q = new URLSearchParams(location.hash.replace(/^#/, "")).get("q");
    if (q) form.elements.namedItem("question").value = q.slice(0, 2000);
  } catch (e) { /* a malformed fragment is ignored */ }
  const say = (text, bad) => { el("status").textContent = text; el("status").className = bad ? "err" : ""; };
  const post = async (path, body) => {
    const res = await fetch("/api/expert/" + path, { method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "请求失败");
    return data;
  };
  const toBase64 = file => new Promise((ok, fail) => {
    const reader = new FileReader();
    reader.onload = () => ok(String(reader.result).split(",")[1] || "");
    reader.onerror = () => fail(new Error("读取文件失败"));
    reader.readAsDataURL(file);
  });
  const list = text => text.split(/[,，]/).map(s => s.trim()).filter(Boolean);
  form.method_ = form.elements.namedItem("method");
  form.method_.addEventListener("change", () => document.querySelectorAll("[data-for]").forEach(
    node => { node.hidden = node.dataset.for !== form.method_.value; }));
  form.addEventListener("input", () => { project = null; el("gate").hidden = true; el("result").hidden = true; });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const method = form.method_.value;
    // `controls` appears in the fe, iv and rdd blocks. Read only the block for the chosen method;
    // otherwise the last field of that name in the page wins and the design gets another method's columns.
    const design = {};
    for (const node of form.elements) {
      const k = node.name;
      if (!k || k === "file" || k === "method" || k in design) continue;
      const owner = node.closest("[data-for]");
      if (owner && owner.dataset.for !== method) continue;
      design[k] = node.value;
    }
    design.method = method;
    design.regressors = list(design.regressors || "");
    design.controls = list(design.controls || "");
    design.instruments = list(design.instruments || "");
    const file = form.elements.namedItem("file").files[0];
    say("正在检查数据…");
    try {
      project = await post("prepare", { filename: file.name, data: await toBase64(file), design });
      const a = project.audit;
      el("summary").textContent = [
        "设计编号：" + project.design_hash.slice(0, 16),
        "识别假设：", ...project.assumptions.map(x => "  - " + x),
        `数据检查：${a.status}，${a.rows} 行，${a.units} 个个体，${a.clusters} 个聚类`,
        ...a.problems.map(x => "  问题：" + x), ...a.notes.map(x => "  注意：" + x),
      ].join("\n");
      el("gate").hidden = false;
      el("confirm").disabled = a.status === "pause";
      say(a.status === "pause" ? "数据不足，已暂停估计" : "请核对后确认", a.status === "pause");
    } catch (e) { say(e.message, true); }
  });
  el("confirm").addEventListener("click", async () => {
    if (!project) return;
    say("正在估计…");
    try {
      const res = await post("run", { project_id: project.project_id, design_hash: project.design_hash });
      el("report").textContent = res.report + "\n保存位置：hub_runs/" + project.project_id;
      el("result").hidden = false;
      say("完成，结论等级 " + res.grade);
    } catch (e) { say(e.message, true); }
  });
  el("review").addEventListener("click", async () => {
    let config = null;
    try {
      const models = await (await fetch("/api/models/bundled")).json();
      const local = JSON.parse(localStorage.getItem("econ_agent_models_v1") || "[]");
      const active = localStorage.getItem("econ_agent_active_model_v1") || models.active_model_id;
      config = [...local, ...(models.models || [])].find(m => m.id === active) || null;
    } catch (e) { config = null; }
    say("正在审查…");
    try {
      const res = await post("review", { project_id: project.project_id, model_config: config });
      el("report").textContent = res.report;
      say("审查完成，结论等级 " + res.grade);
    } catch (e) { say(e.message, true); }
  });
})();
