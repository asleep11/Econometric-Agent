/* Econometric Agent Web Chat UI + Custom Multi-Model API Manager */
(() => {
  const LS_MODELS = "econ_agent_models_v1";
  const LS_ACTIVE_MODEL = "econ_agent_active_model_v1";
  const LS_CHATS = "econ_agent_chats_v1";

  const BUILTIN_MODEL = {
    id: "builtin",
    name: "内置确定性计量引擎（免 API Key）",
    protocol: "builtin",
    base_url: "",
    api_key: "",
    model: "builtin-deterministic-v1",
    temperature: 0.0,
    extra_headers: {},
  };

  const state = {
    offline: true,
    mode: "daily",
    presets: [],
    models: loadJSON(LS_MODELS, []),
    activeModelId: localStorage.getItem(LS_ACTIVE_MODEL) || "builtin",
    cases: [],
    activeCaseId: null,
    activeCaseData: null,
    activeTab: "report",
    chats: loadJSON(LS_CHATS, []),
    activeChatId: null,
    sending: false,
    imgVersion: Date.now(),
  };

  // --- Utilities ---
  function loadJSON(key, fallback) {
    try {
      const v = localStorage.getItem(key);
      return v ? JSON.parse(v) : fallback;
    } catch { return fallback; }
  }
  function saveJSON(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); } catch {}
  }
  function escHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function maskKey(k) {
    if (!k) return "（无 Key）";
    return k.length <= 8 ? "****" : `${k.slice(0, 4)}…${k.slice(-4)}`;
  }
  function getActiveModel() {
    if (state.activeModelId === "builtin") return BUILTIN_MODEL;
    return state.models.find(m => m.id === state.activeModelId) || BUILTIN_MODEL;
  }
  function ensureChat() {
    if (!state.chats.length) {
      const id = "chat_" + Date.now();
      state.chats.push({
        id,
        title: "新研究对话",
        caseId: state.activeCaseId,
        messages: [{
          role: "assistant",
          meta: "内置确定性计量引擎 · 欢迎",
          stages: [],
          content: [
            "### 你想研究什么？",
            "直接描述问题，我会先判断需要哪些资料。只有分析个股行情时，才需要确认股票和交易日。",
            "",
            "**日常使用** 先给简答。**深度研究** 展开变量和分析思路。**学术专家** 进一步检查识别假设与复算条件。",
            "",
            "试试「什么是平行趋势？」或「各市分批实施政策，如何评估企业创新变化？」",
          ].join("\n"),
        }],
      });
      state.activeChatId = id;
      saveJSON(LS_CHATS, state.chats);
    } else if (!state.activeChatId) {
      state.activeChatId = state.chats[0].id;
    }
    return state.chats.find(c => c.id === state.activeChatId) || state.chats[0];
  }

  // --- Safe Lightweight Markdown Renderer ---
  function resolveImgSrc(src, caseId) {
    if (!src) return "";
    if (/^https?:\/\//i.test(src) || src.startsWith("/")) return src;
    const clean = src.replace(/^\.\//, "");
    if (clean.startsWith("figures/")) {
      return `/api/cases/${encodeURIComponent(caseId)}/${clean}?v=${state.imgVersion}`;
    }
    return clean;
  }

  function renderInline(text, caseId) {
    let s = escHtml(text);
    // Images: ![alt](src)
    s = s.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, url) => {
      const r = resolveImgSrc(url.trim(), caseId);
      return `<img src="${escHtml(r)}" alt="${alt}" data-zoom="1" />`;
    });
    // Links: [label](url)
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    // Inline code
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    // Bold & italic
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/(^|\s)_([^_]+)_($|\s)/g, "$1<em>$2</em>$3");
    return s;
  }

  function renderMarkdown(md, caseId) {
    const src = String(md || "").replace(/\r\n/g, "\n");
    const lines = src.split("\n");
    let out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (line.trim().startsWith("```")) {
        let code = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          code.push(lines[i]);
          i++;
        }
        i++;
        out.push(`<pre><code>${escHtml(code.join("\n"))}</code></pre>`);
        continue;
      }
      if (/^#{1,4}\s/.test(line)) {
        const level = line.match(/^#+/)[0].length;
        out.push(`<h${level}>${renderInline(line.replace(/^#+\s*/, ""), caseId)}</h${level}>`);
        i++;
        continue;
      }
      if (line.trim().startsWith("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) {
        const parseRow = row => row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
        const head = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        let tbl = "<table><thead><tr>" + head.map(h => `<th>${renderInline(h, caseId)}</th>`).join("") + "</tr></thead><tbody>";
        tbl += rows.map(r => "<tr>" + r.map(c => `<td>${renderInline(c, caseId)}</td>`).join("") + "</tr>").join("");
        tbl += "</tbody></table>";
        out.push(tbl);
        continue;
      }
      if (line.trim().startsWith(">")) {
        let bq = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          bq.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        out.push(`<blockquote>${bq.map(x => renderInline(x, caseId)).join("<br>")}</blockquote>`);
        continue;
      }
      if (/^\s*[-*]\s+/.test(line)) {
        let items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*]\s+/, ""), caseId)}</li>`);
          i++;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }
      if (/^\s*---+\s*$/.test(line)) {
        out.push("<hr>");
        i++;
        continue;
      }
      if (!line.trim()) {
        i++;
        continue;
      }
      out.push(`<p>${renderInline(line, caseId)}</p>`);
      i++;
    }
    return `<div class="md">${out.join("")}</div>`;
  }

  function renderCsvTable(csvText) {
    if (!csvText || !csvText.trim()) return "<p>（文件为空）</p>";
    const lines = csvText.trim().split(/\r?\n/);
    const parse = line => {
      const cols = []; let cur = ""; let q = false;
      for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"') {
          if (q && line[i + 1] === '"') { cur += '"'; i++; } else { q = !q; }
        } else if (ch === "," && !q) { cols.push(cur); cur = ""; }
        else { cur += ch; }
      }
      cols.push(cur);
      return cols;
    };
    const head = parse(lines[0]);
    const rows = lines.slice(1).map(parse);
    return `<div class="csv-table-wrap"><div class="md"><table><thead><tr>${head.map(h => `<th>${escHtml(h)}</th>`).join("")}</tr></thead><tbody>` +
      rows.map(r => `<tr>${r.map(c => `<td>${escHtml(c)}</td>`).join("")}</tr>`).join("") +
      `</tbody></table></div></div>`;
  }

  // --- DOM Helpers ---
  const $ = id => document.getElementById(id);

  function renderModelSelect() {
    const sel = $("activeModelSelect");
    const list = [BUILTIN_MODEL, ...state.models];
    if (!list.some(m => m.id === state.activeModelId)) {
      state.activeModelId = "builtin";
      localStorage.setItem(LS_ACTIVE_MODEL, "builtin");
    }
    sel.innerHTML = list.map(m => {
      const label = m.id === "builtin" ? `⚡ ${m.name}` : `🤖 ${m.name} (${m.model})`;
      return `<option value="${escHtml(m.id)}">${escHtml(label)}</option>`;
    }).join("");
    sel.value = state.activeModelId;
    const cur = getActiveModel();
    const badge = $("protocolBadge");
    badge.textContent = cur.protocol.toUpperCase();
    badge.className = `protocol-badge ${cur.protocol}`;
  }

  function renderCaseList() {
    const el = $("caseList");
    if (!state.cases.length) {
      el.innerHTML = '<div class="side-item-sub" style="padding:6px">暂无案例</div>';
      return;
    }
    el.innerHTML = state.cases.map(c => {
      const act = c.case_id === state.activeCaseId ? "active" : "";
      const stEmoji = c.status === "pass" ? "🟢" : (c.status === "partial" ? "🟡" : (c.status === "pause" ? "🔴" : "⚪"));
      return `<button class="side-item ${act}" data-case-id="${escHtml(c.case_id)}">
        <span>${escHtml(c.stock_name)} · ${escHtml(c.event_date || "")}</span>
        <span class="side-item-sub"><span>${escHtml(c.case_id)}</span><span>${stEmoji} ${escHtml(c.status_label)}</span></span>
      </button>`;
    }).join("");
    el.querySelectorAll("[data-case-id]").forEach(btn => {
      btn.addEventListener("click", () => selectCase(btn.dataset.caseId));
    });
  }

  function renderChatList() {
    const el = $("chatList");
    el.innerHTML = state.chats.map(c => {
      const act = c.id === state.activeChatId ? "active" : "";
      return `<button class="side-item ${act}" data-chat-id="${escHtml(c.id)}">
        <span>${escHtml(c.title)}</span>
        <span class="side-item-sub"><span>${c.messages.length} 条消息</span><span>${escHtml(c.caseId || "")}</span></span>
      </button>`;
    }).join("");
    el.querySelectorAll("[data-chat-id]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (state.sending) return;
        state.activeChatId = btn.dataset.chatId;
        const ch = ensureChat();
        selectCase(ch.caseId || null);
        renderChatList();
        renderMessages();
      });
    });
  }

  function renderStagesHtml(stages) {
    if (!stages || !stages.length) return "";

    const last = stages[stages.length - 1];
    const rows = stages.map(s => `<div class="stage-row">
      <span class="stage-pill ${escHtml(s.status)}">${escHtml(s.stage)}</span>
      <span>${escHtml(s.detail || "")}</span>
    </div>`).join("");
    return `<details class="stage-trace">
      <summary><span>LangGraph · ${stages.length} 步 · ${escHtml((last.run_id || "").slice(0, 8))}</span><span>${escHtml(last.status)}</span></summary>
      <div class="stage-list">${rows}</div>
    </details>`;
  }

  // Transient references live outside the saved messages and model history.
  const references = new WeakMap();
  function renderResearch(rec) {
    if (!rec || rec.status === "off") return "";
    const safe = x => escHtml(String(x || ""));
    const statuses = {local:"仅本机提取", no_text:"未取得可用原文", accept:"已通过模型复核",
      block:"方案被驳回", revise:"退修后仍有异议", unreviewed:"复核未完成", invalid:"模型调用或引文校验失败"};
    const checks = {industry:"行业基准比较",pretrend:"事前趋势检查",forecast_loss:"预测损失比较",none:"未追加检验"};
    const docs = rec.docs.map(d => `<details><summary>[${safe(d.ref)}] ${safe(d.title)} · ${safe(d.status)}</summary>
      ${d.passages.map(p=>`<p><b>PDF 第 ${safe(p.page)} 页</b><br>${safe(p.text)}</p>`).join("")}</details>`).join("");
    const rounds = rec.rounds.map(({plan,review},i) => {
      const options = plan.candidates.map((c,j)=>`<article>
        <strong>${j+1} · ${safe(c.method)}</strong>
        <dl>${[["估计对象",c.target],["识别假设",c.assumptions],["数据要求",c.requirements],["主要风险",c.risk]].map(([k,v])=>`<dt>${k}</dt><dd>${safe(v)}</dd>`).join("")}</dl>
        ${c.evidence.map(e=>`<blockquote>“${safe(e.quote)}”<br><small>[${safe(e.ref)}] PDF 第 ${safe(e.page)} 页</small></blockquote><div>${safe(e.interpretation)}</div>`).join("")}</article>`).join("");
      const critique = review ? `<section><b>复核 · ${({accept:"通过",revise:"退修",block:"驳回"})[review.verdict]}</b><p>${safe(review.objection)}</p>替代解释 · ${safe(review.alternative)}<br>核验建议 · ${safe(review.action)}</section>` : "<p>复核未完成。</p>";
      return `<details ${i+1===rec.rounds.length?"open":""}><summary>第 ${i+1} 轮 · 方法比较</summary>
          <div class="paper-options">${options}</div>
          <b>设计者建议方案 ${safe(plan.preferred)}</b> · ${safe(plan.reason)}<br>建议检验 · ${safe(checks[plan.check])}${critique}</details>`;
    }).join("");
    return `<section class="paper-review"><b>论文原文与研究设计 · ${safe(statuses[rec.status])}</b>
        <button type="button" class="btn btn-ghost paper-save">保存研究设计</button>
        ${rounds}${docs}<small>仅核对所引文字是否出现在对应 PDF 页，方法解释仍需核实。候选方案没有替代主回归。</small></section>`;
  }

  function panelHTML(p) {
    if (!p) return "";
    const f=n=>Number(n).toLocaleString("zh-CN",{maximumSignificantDigits:5});
    const points=p.path, min=Math.min(0,...points.map(x=>x.low)), max=Math.max(0,...points.map(x=>x.high));
    const span=max-min||1, lo=min-span*.12, hi=max+span*.12;
    const y=n=>20+158*(hi-n)/(hi-lo);
    const x=n=>80+380*(n+2)/(points.at(-1).event_time+2);
    const lines=Array.from({length:5},(_,i)=>{
      const v=lo+(hi-lo)*i/4;
      return `<line x1="65" x2="480" y1="${y(v)}" y2="${y(v)}" stroke="#d5e1ed"/><text x="57" y="${y(v)+4}" text-anchor="end">${f(v)}</text>`;
    }).join("");
    const dots=points.map(d=>{
      const a=x(d.event_time),c=d.event_time<0?"#a6620a":"#0b7583";
      return `<path d="M${a},${y(d.low)} V${y(d.high)} M${a-5},${y(d.low)}h10 M${a-5},${y(d.high)}h10" stroke="${c}" stroke-width="2"/><circle cx="${a}" cy="${y(d.estimate)}" r="4" fill="${c}"/><text x="${a}" y="198" text-anchor="middle">${d.event_time}</text>`;
    }).join("");
    const baseline=x(-1);
    return `<section class="panel-output">
       <strong>${escHtml(p.title)}</strong><p>${escHtml(p.origin)} · ${p.units} 个单位 · ${p.treated} 个处理单位 · ${p.cohorts.length} 个批次</p>
       <svg viewBox="0 0 500 210" role="img" aria-label="各相对期效应和逐点置信区间">${lines}
       <line x1="65" x2="480" y1="${y(0)}" y2="${y(0)}" stroke="#556b80" stroke-dasharray="4 4"/>
       <text x="${baseline}" y="198" text-anchor="middle">−1</text>
       <circle cx="${baseline}" cy="${y(0)}" r="4" fill="#fff" stroke="#64748b"/>${dots}</svg>
       <small>横轴为相对处理期，纵轴为 outcome 原单位。−1 是基期，−2 如有显示为事前安慰剂。竖线为 95% 逐点区间。</small>
       <div class="panel-table"><table><thead><tr><th>相对期</th><th>估计值</th><th>标准误</th><th>95% 区间</th></tr></thead><tbody>
       ${points.map(d=>`<tr><td>${d.event_time}</td><td>${f(d.estimate)}</td><td>${f(d.se)}</td><td>[${f(d.low)}, ${f(d.high)}]</td></tr>`).join("")}</tbody></table></div>
       ${p.warnings.map(w=>`<p class="panel-warning">${escHtml(w)}</p>`).join("")}
       <p>${escHtml(p.boundary)} ${escHtml(p.inference)}</p>
       <button class="btn btn-primary download-panel" type="button">下载复现包 ZIP</button>
       <small>包含原始面板和独立 Python 脚本，请在刷新网页前保存。</small>
    </section>`;
  }

  function researchCard(evidence) {
    if (!evidence) return "";
    const panel=panelHTML(evidence.panel);
    if (evidence.research?.status==="off" && !evidence.rows.length && !evidence.decisions.length) return panel;
    const safe = x => escHtml(String(x || ""));
    const decisions = evidence.decisions.map(d => `
      <section><strong>${safe(d.method)}</strong>
      <div>${safe(d.check)}</div><div>${safe(d.assessment)}</div>
      <small>${d.refs.length ? '相关条目 '+d.refs.map(safe).join('、') : '按既有规则选择，缺少匹配的期刊线索'}</small></section>`).join("");
    const rows = evidence.rows.map((row,i) => `
      <section><strong>${i+1} · ${safe(row.source)} / ${safe(row.query)}</strong>
      <div>${safe(row.status)}${row.task==="background"?" · 仅作行业背景":""}</div>
      ${row.items.map((hit,j)=>`<p><b>[${i+1}.${j+1}] ${safe(hit.title)}</b><br>${safe(hit.snippet)||"仅匹配标题"}<br>
        <small>${hit.cues?.length ? "片段提及 "+hit.cues.map(safe).join("、") : ""}</small></p>`).join("")}</section>`).join("");
    return panel+`<div class="method-card"><strong>研究方法与依据</strong>${renderResearch(evidence.research)}${decisions}
        ${rows ? `<details><summary>查看检索词和原始片段 · ${evidence.rows.length} 组</summary>${rows}</details>` : ""}
        <small>检索片段不等于论文结论。方法卡仅保留到页面刷新。</small></div>`;
  }

  function renderMessages() {
    const chat = ensureChat();
    const el = $("chatMessages");
    el.innerHTML = chat.messages.map((m, idx) => {
      if (m.role === "user") {
        return `<div class="msg user">
          <div class="msg-meta">你</div>
          <div class="msg-bubble">${escHtml(m.content).replace(/\n/g, "<br>")}</div>
        </div>`;
      }
      return `<div class="msg assistant" data-msg-idx="${idx}">
        <div class="msg-meta">${escHtml(m.meta || "Econometric Agent")}</div>
        <div class="msg-bubble">
          ${renderStagesHtml(m.stages)}
          ${renderMarkdown(m.content, m.caseId || state.activeCaseId)}
          ${m.proposal && m.content.startsWith("# ") ? '<button type="button" class="btn btn-ghost save-proposal">下载研究报告 Markdown</button>' : ""}
          ${/^[a-f0-9]{32}$/.test(m.archive||"") ? '<a class="btn btn-ghost" download href="/api/research-data/'+m.archive+'">下载数据与分析 ZIP</a>' : ""}
          ${researchCard(references.get(m))}
          ${m.action==="panel" ? '<button type="button" class="btn btn-primary attach-data">补充研究数据</button>' : ""}
          ${m.action==="paper" ? '<button type="button" class="btn btn-primary attach-paper">补充论文</button>' : ""}
          ${m.gate1 ? '<button type="button" class="btn btn-primary enter-expert">进入专家流程（门1）</button>' : ""}
        </div>
      </div>`;
    }).join("");
    el.scrollTop = el.scrollHeight;
  }

  function renderInspector() {
    const d = state.activeCaseData;
    $("runReviewBtn").disabled = $("submitEventBtn").disabled = !d;
    if (!d) {
      $("activeCaseTag").textContent = "当前案例：未选择";
      $("eventCaseId").textContent = "未选择";
      $("downloadPkgLink").href = "#";
      $("downloadPkgLink").style.pointerEvents = "none";
      $("downloadPkgLink").style.opacity = "0.45";
      $("inspCaseTitle").textContent = "等待研究结果";
      $("inspectorBody").innerHTML = "<p>当前请求暂无结果。</p>";
      return;
    }
    $("inspCaseTitle").textContent = d.case_id;
    $("activeCaseTag").textContent = `当前案例：${d.case_id}`;
    $("eventCaseId").textContent = d.case_id;
    $("downloadPkgLink").href = d.deliverable_valid ? `/api/cases/${encodeURIComponent(d.case_id)}/package` : "#";
    $("downloadPkgLink").style.opacity = d.deliverable_valid ? "1" : "0.45";
    $("downloadPkgLink").style.pointerEvents = d.deliverable_valid ? "auto" : "none";

    const badges = [`<span class="badge ${escHtml(d.status)}">数据: ${escHtml(d.status_label)}</span>`];
    if (!d.deliverable_valid) {
      badges.push(`<span class="badge blocking">产物已锁定(暂停/过期)</span>`);
    }
    if (d.news_manifest && (d.news_manifest.status === "all_failed" || d.news_manifest.status === "partial_failed")) {
      badges.push(`<span class="badge warning">新闻:${escHtml(d.news_manifest.status)}</span>`);
    }
    if (d.auto_review) {
      const ar = d.auto_review;
      badges.push(`<span class="badge ${ar.data_auditor.blocking === 0 ? "pass" : "blocking"}">数据规则:${ar.data_auditor.blocking}阻塞</span>`);
      badges.push(`<span class="badge ${ar.compute_verifier.blocking === 0 ? "pass" : "blocking"}">计算规则:${ar.compute_verifier.blocking}阻塞</span>`);
      badges.push(`<span class="badge ${ar.method_reviewer.blocking === 0 ? "pass" : "blocking"}">方法规则:${ar.method_reviewer.blocking}阻塞</span>`);
    }
    $("inspBadges").innerHTML = badges.join("");

    const body = $("inspectorBody");
    const a = d.artifacts || {};
    switch (state.activeTab) {
      case "report":
        body.innerHTML = renderMarkdown(a["report.md"] || "（暂无 report.md）", d.case_id);
        break;
      case "sensitivity":
        body.innerHTML = renderMarkdown(a["sensitivity.md"] || "（暂无 sensitivity.md）", d.case_id);
        break;
      case "ledger":
        body.innerHTML = renderCsvTable(a["specification_ledger.csv"]);
        break;
      case "checks":
        body.innerHTML = renderMarkdown(a["data_checks.md"] || "（暂无 data_checks.md）", d.case_id) +
          `<h4>事件对齐表 (events_aligned.csv)</h4>` + renderCsvTable(a["events_aligned.csv"]);
        break;
      case "review":
        body.innerHTML = renderMarkdown(a["review_report.md"] || "（暂无 review_report.md，点击右上角「复核」运行三审）", d.case_id);
        break;
      case "specs":
        body.innerHTML = renderMarkdown(a["research_spec.md"] || "（暂无 research_spec.md）", d.case_id) +
          "<hr>" + renderMarkdown(a["identification.md"] || "（暂无 identification.md）", d.case_id);
        break;
      case "figures":
        body.innerHTML = (d.figures || []).length
          ? d.figures.map(fn => `<div class="fig-card">
              <img src="/api/cases/${encodeURIComponent(d.case_id)}/figures/${encodeURIComponent(fn)}?v=${state.imgVersion}" alt="${escHtml(fn)}" data-zoom="1" />
              <div class="fig-cap">${escHtml(fn)}</div>
            </div>`).join("")
          : "<p>（暂无图表）</p>";
        break;
      case "extended": {
        const ext = d.extended_reports || {};
        const keys = Object.keys(ext);
        body.innerHTML = keys.length
          ? keys.map(k => renderMarkdown(ext[k], d.case_id) + "<hr>").join("")
          : "<p>（尚未运行扩展模型。可在对话框提问「波动率预测」「DID 检验」「VAR/SVAR」自动生成。）</p>";
        break;
      }
    }
  }

  function updateBundledHint(exists, count) {
    const el = $("bundledStatusText");
    if (!el) return;
    if (exists) {
      el.textContent = `已检测到随包配置 config/bundled_models.json（${count} 个模型，压缩打包会包含密钥，分享给他人前请注意保密）。`;
    } else {
      el.textContent = "默认仅存当前浏览器；如需连同 API 配置一起压缩打包，可点击右侧按钮写入项目文件。";
    }
  }

  // --- API calls ---
  async function loadHealthAndPresets() {
    try {
      const [hRes, pRes, bRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/models/presets"),
        fetch("/api/models/bundled"),
      ]);
      const h = await hRes.json();
      const p = await pRes.json();
      state.presets = p.presets || [];
      state.providers = h.providers;
      if (localStorage.getItem("econ_agent_online_v1") === "1" && Object.values(h.providers || {}).some(Boolean)) {
        state.offline = false;
        $("modeOnlineBtn").classList.add("active");
        $("modeOfflineBtn").classList.remove("active");
      }
      const provs = Object.entries(h.providers || {}).filter(([, v]) => v).map(([k]) => k).join("/") || "离线";
      $("engineMeta").textContent = `LangGraph · 计量引擎 v${h.version} · 已安装 ${provs}`;
      renderPresets();
      if (bRes.ok) {
        const b = await bRes.json();
        const bModels = Array.isArray(b.models) ? b.models : [];
        updateBundledHint(Boolean(b.exists), bModels.length);
        if (b.exists && bModels.length && state.models.length === 0) {
          state.models = bModels;
          saveJSON(LS_MODELS, state.models);
          state.activeModelId = b.active_model_id || bModels[0].id;
          localStorage.setItem(LS_ACTIVE_MODEL, state.activeModelId);
          renderModelSelect();
        }
      }
    } catch {
      $("fileBanner").classList.remove("hidden");
    }
  }

  async function loadCases() {
    try {
      const res = await fetch("/api/cases");
      const data = await res.json();
      state.cases = data.cases || [];
      renderCaseList();

    } catch {}
  }

  async function selectCase(caseId) {
    if (state.sending) return;
    state.activeCaseId = caseId;
    state.activeCaseData = null;
    renderInspector();
    if (!caseId) { renderCaseList(); return; }
    renderCaseList();
    try {
      const res = await fetch(`/api/cases/${encodeURIComponent(caseId)}`);
      if (res.ok) {
        const data = await res.json();
        if (state.sending || caseId !== state.activeCaseId) return;
        state.activeCaseData = data;
        renderInspector();
      }
    } catch {}
  }

  // --- Chat Streaming ---
  async function sendMessage(text, ima = null) {
    const msg = String(text || "").trim();
    if (!msg || state.sending) return;
    const requestedCase = state.activeCaseId;
    state.activeCaseId = null;
    ensureChat().caseId = null;
    renderCaseList();
    state.sending = true;
    state.activeCaseData = null;
    renderInspector();
    $("sendBtn").disabled = true;
    $("chatInput").value = "";

    const chat = ensureChat();
    if (chat.messages.length <= 1) {
      chat.title = msg.slice(0, 18) + (msg.length > 18 ? "…" : "");
    }
    // v0.7.2: send the message as typed. The server keeps confirmed conditions per conversation_id.
    const question = msg;
    chat.messages.push({ role: "user", content: msg });

    const curModel = getActiveModel();
    const assistantMsg = {
      role: "assistant",
      meta: document.querySelector('#modes [aria-pressed="true"]').textContent+" · "+(curModel.protocol==="builtin"?"本地引擎":curModel.name),
      caseId: state.activeCaseId,
      stages: [],
      content: "",
    };
    chat.messages.push(assistantMsg);
    renderChatList();
    renderMessages();

    try {
      // v0.8: the research agent reads the recent turns of this conversation to resolve follow-ups.
      const historyPayload = chat.messages.slice(0, -2).filter(m => m.content && (m.role === "user" || m.role === "assistant")).slice(-8).map(m => ({ role: m.role, content: String(m.content).slice(0, 1500) }));
      const resp = await fetch("/api/chat/stream", {
        redirect: "error",
        method: "POST",
        headers: { "Content-Type": "application/json", ...(ima ? {"X-IMA-Read":"1"} : {}) },
        body: JSON.stringify({
          message: question, mode:state.mode,
          ...(ima ? {ima,_proposal_parameters:ima.proposalParameters} : {}),
          history: ima?.panel ? [] : historyPayload,
          model_config: ima?.panel && ima.panel.method!=="reviewed" ? BUILTIN_MODEL : curModel,
          active_case_id: requestedCase,
          offline: state.offline,
          conversation_id: ima?.panel ? undefined : chat.id,
          context: ima?.panel ? undefined : (chat.context || undefined),
        }),
      });
      if (!resp.ok || !resp.body) {
        let detail = "";
        try { detail = (await resp.json()).error || ""; } catch {}
        throw new Error(detail || `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";
        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          let ev;
          try { ev = JSON.parse(line.slice(5).trim()); } catch { continue; }
          if (ev.type === "planning") {
            assistantMsg.proposal=ev.domain==="proposal";assistantMsg.archive=ev.archive;
            assistantMsg.action=ev.action;
            assistantMsg.gate1=!!ev.gate1;
            if(ev.action||ev.gate1) assistantMsg.question=ev.question || question;
            if(ev.plan) chat.context = ev.plan;  // echoed back next turn; the server re-validates it
          } else if (ev.type === "literature") {
            references.set(assistantMsg,ev.evidence);
          } else if (ev.type === "stage") {
            const idx = assistantMsg.stages.findIndex(s => s.stage === ev.stage);
            if (idx >= 0) assistantMsg.stages[idx] = ev;
            else assistantMsg.stages.push(ev);
            if (ev.case_id) {
              assistantMsg.caseId = ev.case_id;

            }
          } else if (ev.type === "token") {
            assistantMsg.content += ev.text || "";
          } else if (ev.type === "artifacts") {
            state.activeCaseId = ev.case_id;
            state.activeCaseData = ev.case_data;
            state.imgVersion = Date.now();
            assistantMsg.caseId = ev.case_id;
            chat.caseId = ev.case_id;
            renderInspector();
          } else if (ev.type === "done") {
            if (ima?.panel || ev.status === "stop") {
              state.activeCaseId = chat.caseId = null;
              state.activeCaseData = null;
              renderInspector();
            } else {
              await loadCases();
            }
          }
          renderMessages();
        }
      }
    } catch (err) {
      assistantMsg.content = /HTTP \d|Failed to fetch|NetworkError/.test(err.message)
        ? `> ⚠️ 请求失败：${err.message}\n\n请确认本地服务 \`python -m econ_agent serve\` 正在运行。`
        : `> ⚠️ ${err.message}\n\n修改后直接再发一次即可，已确认的研究条件不会丢失。`;
      renderMessages();
    } finally {
      state.sending = false;
      $("sendBtn").disabled = false;
      saveJSON(LS_CHATS, state.chats);
    }
  }

  // --- API Manager Modal ---
  function renderPresets() {
    const el = $("presetChips");
    el.innerHTML = state.presets.map(p =>
      `<button type="button" class="preset-chip" data-preset="${escHtml(p.id)}" title="${escHtml(p.hint)}">${escHtml(p.name)}</button>`
    ).join("");
    el.querySelectorAll("[data-preset]").forEach(btn => {
      btn.addEventListener("click", () => {
        const p = state.presets.find(x => x.id === btn.dataset.preset);
        if (!p) return;
        $("cfgId").value = "";
        $("cfgName").value = p.name;
        $("cfgProtocol").value = p.protocol;
        $("cfgBaseUrl").value = p.base_url || "";
        $("cfgModel").value = (p.models && p.models[0]) || "";
        const dl = $("remoteModelsDatalist");
        dl.innerHTML = (p.models || []).map(m => `<option value="${escHtml(m)}"></option>`).join("");
        $("apiTestFeedback").classList.add("hidden");
      });
    });
  }

  function renderSavedModels() {
    const el = $("savedModelsList");
    const cards = [BUILTIN_MODEL, ...state.models].map(m => {
      const act = m.id === state.activeModelId ? "active" : "";
      const isBuiltin = m.id === "builtin";
      return `<div class="saved-card ${act}">
        <div class="saved-info">
          <div class="saved-name">
            <span>${escHtml(m.name)}</span>
            <span class="protocol-badge ${escHtml(m.protocol)}">${escHtml(m.protocol.toUpperCase())}</span>
            ${act ? '<span class="badge pass">当前使用</span>' : ""}
          </div>
          <div class="saved-url">${isBuiltin ? "免 API Key · 离线确定性编排" : `${escHtml(m.base_url || "默认官方端点")} · ${escHtml(m.model)} · Key: ${escHtml(maskKey(m.api_key))}`}</div>
        </div>
        <div class="saved-btns">
          <button type="button" class="btn btn-ghost btn-sm" data-use-model="${escHtml(m.id)}">设为当前</button>
          ${isBuiltin ? "" : `<button type="button" class="btn btn-ghost btn-sm" data-edit-model="${escHtml(m.id)}">编辑</button>
          <button type="button" class="btn btn-danger btn-sm" data-del-model="${escHtml(m.id)}">删除</button>`}
        </div>
      </div>`;
    }).join("");
    el.innerHTML = cards;

    el.querySelectorAll("[data-use-model]").forEach(btn => btn.addEventListener("click", () => {
      state.activeModelId = btn.dataset.useModel;
      localStorage.setItem(LS_ACTIVE_MODEL, state.activeModelId);
      renderModelSelect();
      renderSavedModels();
    }));
    el.querySelectorAll("[data-edit-model]").forEach(btn => btn.addEventListener("click", () => {
      const m = state.models.find(x => x.id === btn.dataset.editModel);
      if (!m) return;
      $("cfgId").value = m.id;
      $("cfgName").value = m.name;
      $("cfgProtocol").value = m.protocol;
      $("cfgBaseUrl").value = m.base_url;
      $("cfgApiKey").value = m.api_key;
      $("cfgModel").value = m.model;
      $("cfgTemp").value = m.temperature ?? 0.2;
      $("cfgHeaders").value = m.extra_headers && Object.keys(m.extra_headers).length ? JSON.stringify(m.extra_headers) : "";
    }));
    el.querySelectorAll("[data-del-model]").forEach(btn => btn.addEventListener("click", () => {
      state.models = state.models.filter(x => x.id !== btn.dataset.delModel);
      saveJSON(LS_MODELS, state.models);
      if (state.activeModelId === btn.dataset.delModel) {
        state.activeModelId = "builtin";
        localStorage.setItem(LS_ACTIVE_MODEL, "builtin");
      }
      renderModelSelect();
      renderSavedModels();
    }));
  }

  function readApiForm() {
    let extra_headers = {};
    const rawH = $("cfgHeaders").value.trim();
    if (rawH) {
      extra_headers = JSON.parse(rawH);
    }
    return {
      id: $("cfgId").value.trim() || ("mdl_" + Date.now()),
      name: $("cfgName").value.trim() || $("cfgModel").value.trim() || "自定义模型",
      protocol: $("cfgProtocol").value,
      base_url: $("cfgBaseUrl").value.trim(),
      api_key: $("cfgApiKey").value.trim(),
      model: $("cfgModel").value.trim(),
      temperature: parseFloat($("cfgTemp").value || "0.2"),
      extra_headers,
    };
  }

  function showApiFeedback(ok, text) {
    const el = $("apiTestFeedback");
    el.className = `feedback-box ${ok ? "ok" : "err"}`;
    el.textContent = text;
    el.classList.remove("hidden");
  }

  // --- Wire Events ---
  function bindEvents() {
    $("chatMessages").addEventListener("click", event => {
      const save=event.target.closest(".save-proposal");
      if(save){
        const msg=ensureChat().messages[Number(save.closest("[data-msg-idx]").dataset.msgIdx)];
        const a=document.createElement("a");
        a.href=URL.createObjectURL(new Blob([msg.content],{type:"text/markdown;charset=utf-8"}));
        a.download="Research_Proposal_"+Date.now()+".md";a.click();
        setTimeout(()=>URL.revokeObjectURL(a.href),3000);return;
      }
      const button = event.target.closest(".paper-save");
      if (!button) return;
      const card=button.closest(".method-card").cloneNode(true);
      card.querySelectorAll("button").forEach(b=>b.remove());
      card.querySelectorAll("details").forEach(d=>d.open=true);
      card.style.cssText="position:fixed;left:-20000px;top:0;width:800px;";
      document.body.appendChild(card);
      const report=card.innerText;
      card.remove();
      const url=URL.createObjectURL(new Blob(["\ufeff",report],{type:"text/plain;charset=utf-8"}));
      const link=document.createElement("a");
      link.href=url;
      link.download="Research_Design_"+Date.now()+".txt";
      link.click();
      setTimeout(()=>URL.revokeObjectURL(url),5000);
    });
    $("openIma").addEventListener("click", () => {
      $("researchQuestion").value = $("chatInput").value;
      $("imaAuto").disabled = state.sending;
      if(state.mode==="deep")$("readPapers").checked=true;
    });
    const files = $("localPapers");
    function updatePaperMode() {
      const local = files.files.length > 0;
      const proposal=state.mode==="deep" && !isPanel;
      $("proposalIma").hidden=!proposal || local;
      $("automaticHint").hidden=proposal;
      const model = getActiveModel();
      if (local) $("readPapers").checked = true;
      $("readPapers").disabled = local;
      $("paperConsent").disabled = !$("readPapers").checked || model.protocol==="builtin";
      if ($("paperConsent").disabled) $("paperConsent").checked=false;
      $("paperModel").textContent = model.protocol === "builtin" ?
        "当前为内置引擎，支持本机提取。要启用模型审稿，请先在顶部选择模型。" :
        "接收方为 "+model.name+" / "+model.model+" · "+String(model.base_url).split("?")[0].split("/").slice(0,3).join("/");
      $("paperHint").textContent=local?"已选择 "+files.files.length+" 篇。分析时跳过 ima，仅在本机解析 PDF。":"每篇不超过 12 MiB，支持可复制文字的 PDF。";
      $("imaAuto").textContent=proposal?"读取文献并起草 Proposal":local?"读取并分析":"检索并分析";
    }
    let isPanel=false;
    const field=$("panelMethod");
    function panelMode(){
      const byModel=isPanel && field.value==="reviewed";
      $("panelSetup").hidden=!isPanel;
      $("imaTitle").textContent=isPanel?"补充研究数据 · 政策评估":"文献检索与研究设计";
      $("imaForm").classList.toggle("panel-direct",isPanel&&!byModel);
      $("imaForm").classList.toggle("panel-active",isPanel);
      $("designOnly").disabled=isPanel;
      if(isPanel) $("designOnly").checked=false;
      if(byModel) $("readPapers").checked=true;
      $("panelInfo").textContent=byModel?"首选方案和审稿人必须确认同一种已支持的估计器。模型可见面板结构和数量摘要，看不到 CSV 数据行。":"使用固定估计器，跳过文献、模型和行情接口。默认处理一经发生便持续。";
      updatePaperMode();
      if(isPanel) $("imaAuto").textContent=byModel?"审稿后执行":"执行本机估计";
      $("panelDemo").disabled=state.sending;
    }
    $("modes").onclick=e=>{
      const selected=e.target.closest("button[data-mode]");
      if(!selected || state.sending)return;
      state.mode=selected.dataset.mode;
      for(const b of $("modes").querySelectorAll("button")) b.setAttribute("aria-pressed",String(b===selected));
      $("openIma").textContent=state.mode==="deep"?"先查 IMA / 导入论文":"文献与研究设计";
      $("modeNote").textContent={daily:"直观图表+简明结论：大盘全景(指数/资金流/Beta)、个股行业与Alpha、房价(默认全国)/衣着/国债多模型预测",deep:"联网后自动取数、初步回归并提出下一步。外部模型接收摘要，写“不做回归”可跳过。",expert:"检查识别假设、替代解释与复算条件"}[state.mode];
    };
    $("chatMessages").addEventListener("click", e=>{
      const btn=e.target.closest(".attach-data,.attach-paper,.enter-expert");
      if(!btn || state.sending)return;
      const m=ensureChat().messages[Number(btn.closest("[data-msg-idx]").dataset.msgIdx)];
      if(btn.classList.contains("enter-expert")){
        // Gate 1 is a separate page; carry the question over in the URL fragment, never the data.
        location.href="/static/expert.html#q="+encodeURIComponent(m.question||"");
        return;
      }
      $("openIma").click();
      isPanel=m.action==="panel";
      $("researchQuestion").value=m.question || "";
      $("designOnly").checked=!isPanel;
      panelMode();
      $("imaBox").scrollTop=0;
    });
    let checkSeq=0, nextCursor="", seenCursors=new Set();
    function resetLibrary(){
      $("imaMap").open=false;
      $("imaFields").textContent="";$("imaDirectId").value="";
      for(const k of ["imaIdPath","imaNamePath"])$(k).replaceChildren(new Option("自动识别",""));
      nextCursor="";seenCursors.clear();$("imaNext").hidden=true;checkSeq++;$("imaState").textContent="";
      $("imaLibrary").replaceChildren(new Option("使用上方勾选的知识库",""));$("imaCheck").disabled=false;
    }
    $("imaId").addEventListener("input",resetLibrary);
    $("imaKey").addEventListener("input",resetLibrary);
    $("imaFilter").addEventListener("input",resetLibrary);
    $("imaCheck").onclick=()=>loadLibraries(false);
    $("imaNext").onclick=()=>loadLibraries(true);
    $("imaApply").onclick=()=>loadLibraries(false,true);
    function selectedLibrary(){return $("imaDirectId").value.trim() || $("imaLibrary").value;}
    async function loadLibraries(append,apply=false){
      const idPath=append||apply?$("imaIdPath").value:"", namePath=append||apply?$("imaNamePath").value:"";
      if(!append)resetLibrary();
      const seq=checkSeq, cursor=nextCursor;
      $("imaNext").hidden=true;
      $("imaCheck").disabled=true;$("imaState").textContent="连接中…";
      try{
        const resp=await fetch("/api/ima/libraries",{method:"POST",redirect:"error",headers:{"Content-Type":"application/json","X-IMA-Read":"1"},
          body:JSON.stringify({once:true,cursor,idPath,namePath,query:$("imaFilter").value.trim(),client:$("imaId").value.trim(),key:$("imaKey").value.trim()})});
        const data=await resp.json();
        if(seq!==checkSeq)return;
        if(!resp.ok){$("imaState").textContent=data.error;return;}
        const paths=data.paths||[];
        $("imaFields").textContent="字段名（不含值） "+paths.join(", ");
        for(const [k,v] of [["imaIdPath",idPath],["imaNamePath",namePath]]){
          $(k).replaceChildren(new Option("自动识别",""));
          for(const path of new Set([...paths,...(v?[v]:[])]))$(k).add(new Option(path,path));
          $(k).value=v;
        }
        $("imaMap").open=data.raw>data.items.length;
        const list=$("imaLibrary"), known=new Set(Array.from(list.options,x=>x.value));
        for(const x of data.items)if(!known.has(x.id)){list.add(new Option(x.name,x.id));known.add(x.id);}
        seenCursors.add(cursor);
        const repeated=data.cursor && seenCursors.has(data.cursor);
        nextCursor=repeated?"":data.cursor;
        $("imaNext").hidden=!nextCursor;
        $("imaState").textContent="已连接。本页返回 "+data.raw+" 条，识别 "+data.items.length+" 条，累计可选 "+(list.options.length-1)+" 个库。"+
          (data.raw>data.items.length?"部分记录缺少可识别的库名或 ID。":"")+
          (repeated?"分页游标重复，已停止。":nextCursor?"可加载下一页。":"已到末页。")+
          (list.options.length===1?"请查看字段诊断。响应中的列表数为 "+data.arrays+"。":"请从下拉框选择目标库。");
      }catch{if(seq===checkSeq)$("imaState").textContent="无法连接，请检查本地服务。";}
      finally{if(seq===checkSeq)$("imaCheck").disabled=false;}
    };
    $("imaBox").addEventListener("close",()=>{resetLibrary();isPanel=false;panelMode();});
    field.onchange=panelMode;
    function asBase64(file){
      return new Promise((resolve,reject)=>{
        const r=new FileReader();r.onerror=reject;r.onload=()=>resolve(r.result.split(",")[1]);r.readAsDataURL(file);
      });
    }
    $("panelDemo").onclick=async()=>{
      const control=new AbortController();
      $("imaBox").addEventListener("close",()=>control.abort(),{once:true});
      $("panelDemo").disabled=true;
      try {
        const r=await fetch("/static/demo_panel.csv",{signal:control.signal});
        if(!r.ok) throw Error();
        const data=await asBase64(await r.blob());
        if(control.signal.aborted)return;
        $("imaBox").close();
        sendMessage("模拟数据 · 分期 DID，使用从未处理组，估计至第 2 期",{once:true,panel:{method:"did_never",horizon:2,data}});
      } catch { $("imaResult").textContent="示例读取失败，请检查服务。"; }
      finally { $("panelDemo").disabled=false; }
    };
    $("chatMessages").addEventListener("click",event=>{
      const btn=event.target.closest(".download-panel");
      if(!btn)return;
      const msg=ensureChat().messages[Number(btn.closest("[data-msg-idx]").dataset.msgIdx)];
      const data=references.get(msg)?.panel?.archive;
      if(!data)return;
      const url=URL.createObjectURL(new Blob([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],{type:"application/zip"}));
      const a=document.createElement("a");a.href=url;a.download="DID_replication_"+Date.now()+".zip";a.click();
      setTimeout(()=>URL.revokeObjectURL(url),5000);
    });
    files.onchange=()=>{ $("designOnly").checked=!isPanel && files.files.length>0; panelMode(); };
    $("readPapers").onchange=updatePaperMode;
    $("openIma").addEventListener("click",updatePaperMode);
    $("imaAuto").onclick = async () => {
      let q = $("researchQuestion").value.trim();
      const direct=isPanel && field.value!=="reviewed";
      const csv=$("panelCSV").files[0], horizon=$("panelH").valueAsNumber;
      if(isPanel){
        if(!csv || !csv.size || csv.size>3145728 || !Number.isInteger(horizon) || horizon<0 || horizon>10){
          $("imaResult").textContent="请上传不超过 3 MiB 的 CSV，末期为 0 至 10 的整数。";return;
        }
        if(direct)q="分期 DID · "+field.selectedOptions[0].textContent+"，估计至第 "+horizon+" 期";
        else if(!$("paperConsent").checked || !$("readPapers").checked){
          $("imaResult").textContent="请先选择可用模型并授权提取和复核原文，或选用离线模板。";return;
        }
      }
      const sources = new FormData($("imaForm")).getAll("source");
      const client = $("imaId").value.trim(), key = $("imaKey").value.trim();
      const isProposal=state.mode==="deep" && !isPanel;
      if(isProposal && (!$("readPapers").checked || !$("paperConsent").checked || getActiveModel().protocol==="builtin")){
        $("imaResult").textContent="请先选择可用模型，并授权本轮读取原文和模型复核。";return;
      }
      if(isProposal && selectedLibrary() && !sources.length)sources.push("cn");
      const picked = direct?[]:Array.from(files.files);
      if (!q || (!direct && !picked.length && (!client || !key || !sources.length))) {
        $("imaResult").textContent = "请填写研究问题。使用 ima 时需填写两项凭证并选择来源。";
        return;
      }
      if(picked.length>2 || picked.some(f=>!f.size || f.size>12*1024*1024 || !/\.pdf$/i.test(f.name))){
        $("imaResult").textContent = "限一至两篇有效 PDF，每篇不超过 12 MiB。";return;
      }
      const option={once:true,designOnly:$("designOnly").checked,readPapers:$("readPapers").checked,modelConsent:$("paperConsent").checked};
      if(isProposal)option.proposalParameters={zh:$("imaQuery").value.trim(),en:$("imaEnglish").value.trim(),library:selectedLibrary()};
      const dialog=$("imaBox");
      const cancel=new AbortController();
      dialog.addEventListener("close",()=>cancel.abort(),{once:true});
      $("imaAuto").disabled=true;
      try {
        if(isPanel) option.panel={method:field.value,horizon,data:await asBase64(csv)};
        if (picked.length) {
          option.pdfs=await Promise.all(picked.map(f=>new Promise((resolve,reject)=>{
            const reader=new FileReader();
            reader.onerror=reject;
            reader.onload=()=>resolve({name:f.name,data:reader.result.split(",")[1]});
            reader.readAsDataURL(f);
          })));
        } else if(!direct) Object.assign(option,{client,key,sources});
        if (cancel.signal.aborted || !dialog.open) return;
        dialog.close();
        sendMessage(q,option);
      } catch {
        $("imaResult").textContent="文件读取失败，请重新选择 PDF。";
      } finally { $("imaAuto").disabled=false; }
    };
    $("closeData").onclick=()=>$("dataDialog").close();
    $("dataOnly").onclick=async()=>{
      const q=$("chatInput").value.trim(),report=$("dataReport"),link=$("downloadData");
      $("dataDialog").showModal();
      link.hidden=true;
      if(state.offline){report.textContent="请先点击顶部「联网取数」。";return;}
      if(!q){report.textContent="先在输入框填写研究问题，例如 2020-2025 年湖北化债、地方债与融资行为，或 300308 财报与动量因子。";return;}
      $("dataOnly").disabled=true;
      report.textContent="正在查询公开数据源并核对日期，请稍候…";
      try{
        const r=await fetch("/api/research-data",{method:"POST",redirect:"error",headers:{"Content-Type":"application/json","X-IMA-Read":"1"},body:JSON.stringify({question:q,online:true})});
        const result=await r.json();
        report.textContent=result.summary||result.error||"未取得响应";
        if(/^[a-f0-9]{32}$/.test(result.token||"")){link.href="/api/research-data/"+result.token;link.hidden=false;}
      }catch{report.textContent="请求失败，请检查本地后台与数据组件。";}
      finally{$("dataOnly").disabled=false;}
    };
    $("modeOfflineBtn").addEventListener("click", () => {
      state.offline = true;
      try { localStorage.setItem("econ_agent_online_v1", "0"); } catch {}
      $("modeOfflineBtn").classList.add("active");
      $("modeOnlineBtn").classList.remove("active");
    });
    $("modeOnlineBtn").addEventListener("click", () => {
      if (!state.providers || !Object.values(state.providers).some(Boolean)) {
        window.alert("未检测到行情组件。请关闭旧服务，双击 install_data.bat 安装，再用原启动脚本启动，刷新后重试。");
        return;
      }
      if (!state.providers.akshare && !state.providers.openbb && !window.confirm("OpenBB 组件不完整。可双击 start_openbb.bat 安装。现在仅使用备用数据源吗？")) return;
      state.offline = false;
      try { localStorage.setItem("econ_agent_online_v1", "1"); } catch {}
      $("modeOnlineBtn").classList.add("active");
      $("modeOfflineBtn").classList.remove("active");
    });
    $("activeModelSelect").addEventListener("change", e => {
      state.activeModelId = e.target.value;
      localStorage.setItem(LS_ACTIVE_MODEL, state.activeModelId);
      renderModelSelect();
    });
    $("toggleInspectorBtn").addEventListener("click", () => {
      document.querySelector(".workspace").classList.toggle("inspector-collapsed");
    });
    $("newChatBtn").addEventListener("click", () => {
      if (state.sending) return;
      selectCase(null);
      const id = "chat_" + Date.now();
      state.chats.unshift({ id, title: "新研究对话", caseId: state.activeCaseId, messages: [] });
      state.activeChatId = id;
      saveJSON(LS_CHATS, state.chats);
      renderChatList();
      renderMessages();
    });
    document.querySelectorAll(".prompt-chip").forEach(btn => {
      btn.addEventListener("click", () => sendMessage(btn.dataset.prompt));
    });
    $("chatForm").addEventListener("submit", e => {
      e.preventDefault();
      sendMessage($("chatInput").value);
    });
    $("chatInput").addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage($("chatInput").value);
      }
    });

    // Inspector tabs
    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        state.activeTab = btn.dataset.tab;
        renderInspector();
      });
    });

    // Manual Review button
    $("runReviewBtn").addEventListener("click", async () => {
      if (!state.activeCaseId) return;
      $("runReviewBtn").disabled = true;
      try {
        const res = await fetch(`/api/cases/${encodeURIComponent(state.activeCaseId)}/review`, { method: "POST" });
        const data = await res.json();
        if (data.case_data && data.case_data.case_id === state.activeCaseId) {
          state.activeCaseData = data.case_data;
          state.activeTab = "review";
          document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === "review"));
          renderInspector();
        }
      } finally { $("runReviewBtn").disabled = false; }
    });

    // Event drawer
    $("toggleEventDrawerBtn").addEventListener("click", () => $("eventDrawer").classList.toggle("hidden"));
    $("closeEventDrawerBtn").addEventListener("click", () => $("eventDrawer").classList.add("hidden"));
    $("submitEventBtn").addEventListener("click", async () => {
      const title = $("evTitle").value.trim();
      const first_public_at = $("evTime").value.trim();
      if (!title || !first_public_at) {
        $("eventFeedback").textContent = "请填写公告标题和首次公开时间。";
        return;
      }
      const res = await fetch(`/api/cases/${encodeURIComponent(state.activeCaseId)}/events`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title, first_public_at,
          source: $("evSource").value.trim() || "manual",
          source_url: $("evUrl").value.trim(),
          rerun: true,
        }),
      });
      const data = await res.json();
      if (data.ok) {
        state.activeCaseData = data.case_data;
        $("eventFeedback").textContent = `已录入并重新对齐（共 ${data.added.total_events} 条公告）`;
        $("evTitle").value = "";
        renderInspector();
      } else {
        $("eventFeedback").textContent = `失败：${data.error}`;
      }
    });

    // API Modal
    $("openApiModalBtn").addEventListener("click", () => {
      renderSavedModels();
      $("apiModal").classList.remove("hidden");
    });
    $("closeApiModalBtn").addEventListener("click", () => $("apiModal").classList.add("hidden"));
    $("toggleKeyBtn").addEventListener("click", () => {
      const inp = $("cfgApiKey");
      inp.type = inp.type === "password" ? "text" : "password";
      $("toggleKeyBtn").textContent = inp.type === "password" ? "显示" : "隐藏";
    });
    $("resetApiFormBtn").addEventListener("click", () => {
      $("cfgId").value = ""; $("cfgName").value = ""; $("cfgBaseUrl").value = "";
      $("cfgApiKey").value = ""; $("cfgModel").value = ""; $("cfgTemp").value = "0.2";
      $("cfgHeaders").value = ""; $("apiTestFeedback").classList.add("hidden");
    });
    $("fetchModelsBtn").addEventListener("click", async () => {
      let cfg;
      try { cfg = readApiForm(); } catch (e) { showApiFeedback(false, "Headers JSON 格式错误：" + e.message); return; }
      showApiFeedback(true, "正在向端点请求模型列表……");
      try {
        const res = await fetch("/api/models/fetch-list", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_config: cfg }),
        });
        const data = await res.json();
        if (data.ok && data.models.length) {
          $("remoteModelsDatalist").innerHTML = data.models.map(m => `<option value="${escHtml(m)}"></option>`).join("");
          if (!$("cfgModel").value) $("cfgModel").value = data.models[0];
          showApiFeedback(true, `成功获取 ${data.models.length} 个模型，已在模型输入框下拉列表中列出！`);
        } else {
          showApiFeedback(false, `未能获取模型列表：${data.error || "接口返回空列表"}`);
        }
      } catch (e) {
        showApiFeedback(false, "请求失败：" + e.message);
      }
    });
    $("testApiBtn").addEventListener("click", async () => {
      let cfg;
      try { cfg = readApiForm(); } catch (e) { showApiFeedback(false, "Headers JSON 格式错误：" + e.message); return; }
      if (!cfg.model) { showApiFeedback(false, "请先填写模型名称（Model ID）。"); return; }
      showApiFeedback(true, "正在测试 API 连通性……");
      try {
        const res = await fetch("/api/models/test", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_config: cfg }),
        });
        const data = await res.json();
        if (data.ok) {
          showApiFeedback(true, `✅ 连接成功（${data.latency_ms} ms）· 回复：${data.reply_preview}`);
        } else {
          showApiFeedback(false, `❌ 连接失败（${data.latency_ms} ms）：${data.error}`);
        }
      } catch (e) {
        showApiFeedback(false, "请求失败：" + e.message);
      }
    });
    $("saveApiBtn").addEventListener("click", () => {
      let cfg;
      try { cfg = readApiForm(); } catch (e) { showApiFeedback(false, "Headers JSON 格式错误：" + e.message); return; }
      if (!cfg.model) { showApiFeedback(false, "请填写模型名称（Model ID）。"); return; }
      const idx = state.models.findIndex(m => m.id === cfg.id);
      if (idx >= 0) state.models[idx] = cfg; else state.models.push(cfg);
      saveJSON(LS_MODELS, state.models);
      state.activeModelId = cfg.id;
      localStorage.setItem(LS_ACTIVE_MODEL, cfg.id);
      renderModelSelect();
      renderSavedModels();
      showApiFeedback(true, `已保存「${cfg.name}」并设为当前模型！`);
    });
    $("exportBundledBtn").addEventListener("click", async () => {
      if (!state.models.length) {
        showApiFeedback(false, "请先填写并点击「保存并设为当前模型」，再写入随包配置。");
        return;
      }
      try {
        const res = await fetch("/api/models/bundled", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ models: state.models, active_model_id: state.activeModelId }),
        });
        const data = await res.json();
        if (res.ok && data.ok) {
          updateBundledHint(true, data.count);
          showApiFeedback(true, `已将 ${data.count} 个模型配置写入 ${data.path}。注意：打包分享前请确认是否愿意共享其中的 API Key。`);
        } else {
          showApiFeedback(false, `写入失败：${data.error || res.status}`);
        }
      } catch (e) {
        showApiFeedback(false, "写入失败：" + e.message);
      }
    });
    $("clearBundledBtn").addEventListener("click", async () => {
      try {
        const res = await fetch("/api/models/bundled", { method: "DELETE" });
        const data = await res.json();
        if (res.ok && data.ok) {
          updateBundledHint(false, 0);
          showApiFeedback(true, "已清除项目内的 config/bundled_models.json，当前分享包不再包含任何密钥。");
        } else {
          showApiFeedback(false, `清除失败：${data.error || res.status}`);
        }
      } catch (e) {
        showApiFeedback(false, "清除失败：" + e.message);
      }
    });

    // Image lightbox
    document.body.addEventListener("click", e => {
      const t = e.target;
      if (t && t.tagName === "IMG" && t.dataset.zoom === "1") {
        $("lightboxImg").src = t.src;
        $("lightbox").classList.remove("hidden");
      }
    });
    $("lightbox").addEventListener("click", () => $("lightbox").classList.add("hidden"));
  }

  // --- Boot ---
  async function init() {
    if (window.location.protocol === "file:") {
      $("fileBanner").classList.remove("hidden");
    }
    bindEvents();
    renderModelSelect();
    if (state.chats.length && state.chats[0].messages.length) {
      state.chats.unshift({id:"chat_"+Date.now(),title:"新研究对话",caseId:null,messages:[]});
    }
    ensureChat();
    renderInspector();
    renderChatList();
    renderMessages();
    await loadHealthAndPresets();
    await loadCases();
  }
  init();
})();
