// 打标台 & 样本管理日志面板
(() => {
  const byId = (id) => document.getElementById(id);

  const CAT_LABELS = {
    archive: "压缩包 / CRC",
    scan: "识别任务",
    copy: "复制样本",
    undo: "撤销复制",
    pm: "PM 插件",
    train: "模型训练",
    sample_edit: "样本编辑",
    sample_boxes: "样本画框",
    sample_convert: "正负互转",
    sample_delete: "样本删除",
    sample_dedup: "查重扫描",
    sample_health: "健康检查",
    sample_restore: "回收站恢复",
    sample_trash: "回收站清理",
    system: "系统 / 接口异常",
  };
  const SCOPE_LABELS = { tag: "打标台", samples: "样本管理" };
  const LEVEL_LABELS = { info: "正常", warn: "警告", error: "错误" };

  const L = {
    scope: "all",
    category: "",
    level: "all",
    q: "",
    offset: 0,
    limit: 60,
    total: 0,
    items: [],
    loading: false,
    clearing: false,
    requestSeq: 0,
    controller: null,
    renderedFilter: null,
  };

  function currentFilter() {
    return { scope: L.scope, category: L.category, level: L.level, q: L.q };
  }

  function sameFilter(a, b) {
    return !!a && a.scope === b.scope && a.category === b.category
      && a.level === b.level && a.q === b.q;
  }

  function hasCurrentResults() {
    return sameFilter(L.renderedFilter, currentFilter());
  }

  function syncActionButtons() {
    const ready = !L.loading && !L.clearing && hasCurrentResults();
    const clearBtn = byId("logsClearBtn");
    const moreBtn = byId("logsMoreBtn");
    if (clearBtn) clearBtn.disabled = !ready || L.total <= 0;
    if (moreBtn) moreBtn.disabled = !ready;
  }

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function statTone(key, val) {
    const k = String(key);
    const n = Number(val);
    if (!Number.isFinite(n) || n <= 0) return "";
    if (k.includes("失败") || k.includes("删除") || k.includes("错误")) return "err";
    if (k.includes("CRC") || k.includes("异常") || k.includes("复核") || k.includes("跳过")) return "warn";
    if (k.includes("成功") || k.includes("有鞋") || k.includes("对齐")) return "ok";
    return "";
  }

  function renderItem(it) {
    const lv = it.level || "info";
    const sc = it.scope || "tag";
    const cat = CAT_LABELS[it.category] || it.category || "其他";
    const stats = it.stats && typeof it.stats === "object" ? Object.entries(it.stats) : [];
    const pills = stats
      .filter(([, v]) => v !== null && v !== undefined && v !== "")
      .map(([k, v]) => {
        const tone = statTone(k, v);
        return `<span class="log-pill ${tone}"><span>${esc(k)}</span><b>${esc(v)}</b></span>`;
      })
      .join("");
    const details = Array.isArray(it.details) ? it.details : [];
    const detHtml = details.length
      ? `<details class="log-details">
           <summary>查看明细（${details.length} 条）</summary>
           <ul class="log-detail-list">${details.map((d) => `<li>${esc(d)}</li>`).join("")}</ul>
         </details>`
      : "";
    return `
      <div class="log-row lv-${esc(lv)}">
        <div class="log-row-head">
          <span class="log-badge lv-${esc(lv)}">${esc(LEVEL_LABELS[lv] || lv)}</span>
          <span class="log-tag scope-${esc(sc)}">${esc(SCOPE_LABELS[sc] || sc)}</span>
          <span class="log-tag cat">${esc(cat)}</span>
          <b class="log-title">${esc(it.title)}</b>
          <span class="log-ts">${esc(it.ts)}</span>
        </div>
        ${it.summary ? `<div class="log-summary">${esc(it.summary)}</div>` : ""}
        ${pills ? `<div class="log-pills">${pills}</div>` : ""}
        ${detHtml}
      </div>`;
  }

  function updateScopeTabs(counts) {
    document.querySelectorAll("#logsScopeTabs .log-tab").forEach((btn) => {
      const sc = btn.dataset.scope || "all";
      btn.classList.toggle("active", sc === L.scope);
      const c = counts && typeof counts[sc] === "number" ? counts[sc] : null;
      const base = btn.dataset.label || btn.textContent;
      btn.textContent = c !== null ? `${base}（${c}）` : base;
    });
    const warnStat = byId("logsWarnStat");
    if (warnStat && counts) {
      const w = counts.warn || 0;
      const e = counts.error || 0;
      warnStat.textContent = `警告 ${w} · 错误 ${e}`;
    }
  }

  function renderList(append = false) {
    const box = byId("logsList");
    if (!box) return;
    if (!L.items.length) {
      box.innerHTML = `<div class="log-empty">暂无符合条件的日志记录</div>`;
    } else if (append) {
      box.insertAdjacentHTML("beforeend", L.items.slice(L.offset).map(renderItem).join(""));
    } else {
      box.innerHTML = L.items.map(renderItem).join("");
    }
    const moreBtn = byId("logsMoreBtn");
    if (moreBtn) {
      const remain = L.total - L.items.length;
      moreBtn.hidden = remain <= 0;
      moreBtn.textContent = `加载更多（剩余 ${remain} 条）`;
    }
    const info = byId("logsInfo");
    if (info) {
      info.textContent = `共 ${L.total} 条，当前显示 ${L.items.length} 条`;
    }
  }

  async function fetchLogs(append = false) {
    if (L.clearing || (append && (L.loading || !hasCurrentResults()))) return;
    const filter = currentFilter();
    const seq = ++L.requestSeq;
    L.controller?.abort();
    const controller = new AbortController();
    L.controller = controller;
    L.loading = true;
    syncActionButtons();
    const off = append ? L.items.length : 0;
    const qs = new URLSearchParams({ ...filter, limit: String(L.limit), offset: String(off) });
    try {
      const r = await fetch(`/api/logs?${qs.toString()}`, { signal: controller.signal });
      const d = await r.json();
      if (seq !== L.requestSeq || !sameFilter(filter, currentFilter())) return;
      if (!r.ok || !d.ok) throw new Error(d.error || "加载日志失败");
      L.total = d.total || 0;
      if (append) {
        L.offset = L.items.length;
        L.items = L.items.concat(d.items || []);
      } else {
        L.offset = 0;
        L.items = d.items || [];
      }
      L.renderedFilter = filter;
      updateScopeTabs(d.counts);
      renderList(append);
    } catch (e) {
      if (seq !== L.requestSeq || !sameFilter(filter, currentFilter())) return;
      const box = byId("logsList");
      if (box && !append) {
        L.renderedFilter = null;
        box.innerHTML = `<div class="log-empty">日志加载失败：${esc(e.message)}</div>`;
        const info = byId("logsInfo");
        if (info) info.textContent = "";
        const moreBtn = byId("logsMoreBtn");
        if (moreBtn) moreBtn.hidden = true;
      }
    } finally {
      if (seq === L.requestSeq) {
        L.controller = null;
        L.loading = false;
        syncActionButtons();
      }
    }
  }

  function describeFilter({ scope, category, level, q }) {
    const parts = [`模块：${SCOPE_LABELS[scope] || "全部"}`];
    if (category) parts.push(`类型：${CAT_LABELS[category] || category}`);
    if (level !== "all") parts.push(`级别：${level === "warn_error" ? "仅警告与错误" : LEVEL_LABELS[level] || level}`);
    if (q) parts.push(`关键词：“${q}”`);
    return parts.join(" / ");
  }

  async function clearCurrentFilter() {
    if (L.loading || L.clearing || !hasCurrentResults() || L.total <= 0) return;
    const filter = currentFilter();
    if (!confirm(`确定清空当前筛选条件下的 ${L.total} 条日志？\n（${describeFilter(filter)}）\n清空后不可恢复。`)) return;
    L.clearing = true;
    L.renderedFilter = null;
    syncActionButtons();
    try {
      const r = await fetch("/api/logs/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(filter),
      });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error((typeof d.detail === "string" && d.detail) || d.error || `HTTP ${r.status}`);
    } catch (e) {
      alert(`清空失败：${e.message}`);
    } finally {
      L.clearing = false;
      fetchLogs(false);
    }
  }

  function init() {
    document.querySelectorAll("#logsScopeTabs .log-tab").forEach((tb) => {
      tb.addEventListener("click", () => {
        L.scope = tb.dataset.scope || "all";
        fetchLogs(false);
      });
    });
    const catSel = byId("logsCat");
    if (catSel) {
      catSel.addEventListener("change", () => {
        L.category = catSel.value;
        fetchLogs(false);
      });
    }
    const lvSel = byId("logsLevel");
    if (lvSel) {
      lvSel.addEventListener("change", () => {
        L.level = lvSel.value;
        fetchLogs(false);
      });
    }
    let searchTimer = null;
    const qInput = byId("logsSearch");
    if (qInput) {
      qInput.addEventListener("input", () => {
        const next = qInput.value.trim();
        if (next !== L.q) L.renderedFilter = null;
        L.q = next;
        syncActionButtons();
        clearTimeout(searchTimer);
        searchTimer = setTimeout(() => fetchLogs(false), 220);
      });
    }
    const refreshBtn = byId("logsRefreshBtn");
    if (refreshBtn) refreshBtn.addEventListener("click", () => fetchLogs(false));
    const clearBtn = byId("logsClearBtn");
    if (clearBtn) clearBtn.addEventListener("click", clearCurrentFilter);
    const moreBtn = byId("logsMoreBtn");
    if (moreBtn) moreBtn.addEventListener("click", () => fetchLogs(true));

    syncActionButtons();
    if (location.pathname.startsWith("/logs")) {
      fetchLogs(false);
    }
  }

  window.loadLogsPage = () => fetchLogs(false);
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
