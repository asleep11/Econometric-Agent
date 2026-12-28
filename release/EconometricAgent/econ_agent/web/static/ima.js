(() => {
  const el = id => document.getElementById(id);
  const box = el("imaBox"), form = el("imaForm"), result = el("imaResult");
  let controller;
  el("openIma").onclick = () => box.showModal();
  el("imaClose").onclick = () => box.close();
  box.onclose = () => {
    controller?.abort();
    form.reset();
    result.replaceChildren();
    el("imaGo").disabled = false;
  };
  function add(tag,text) {
    const item = document.createElement(tag);
    item.textContent = text;
    result.append(item);
  }
  form.onsubmit = async event => {
    event.preventDefault();
    const sources = new FormData(form).getAll("source");
    const library=el("proposalIma").hidden?"":el("imaDirectId").value.trim()||el("imaLibrary").value;
    if (!sources.length && !library) { result.textContent = "请至少选择一个库"; return; }
    controller = new AbortController();
    const current = controller;
    el("imaGo").disabled = true;
    result.textContent = "正在核实共享库权限并检索…";
    try {
      const r = await fetch("/api/ima/search", {
        method:"POST", signal:current.signal, redirect:"error",
        headers:{"Content-Type":"application/json","X-IMA-Read":"1"},
        body:JSON.stringify({sources,library,client:el("imaId").value,key:el("imaKey").value,
          query:el("imaQuery").value,english:el("imaEnglish").value})
      });
      const data = await r.json();
      if (current.signal.aborted) return;
      result.replaceChildren();
      if (!r.ok) { add("p",data.error || "检索失败"); return; }
      for (const group of data.results) {
        add("h3",group.source+" · "+group.status);
        for (const hit of group.hits || []) {
          add("strong",hit.title);
          add("p",hit.snippet || "仅匹配到标题");
        }
      }
    } catch {
      if (!current.signal.aborted) result.textContent = "检索中断，请检查本地服务";
    } finally {
      if (current === controller) el("imaGo").disabled = false;
    }
  };
})();
