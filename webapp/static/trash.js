// Batch 2：样本回收站抽屉、恢复冲突处理与批量失败项单独重试
(function () {
  const $ = (id) => document.getElementById(id);

  const T = {
    open: false,
    items: [],
    loading: false,
    pendingRetry: null, // { title, retryFn, failedItems }
  };

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtBytes(n) {
    const v = Number(n || 0);
    if (v < 1024) return `${v} B`;
    if (v < 1024 * 1024) return `${(v / 1024).toFixed(1)} KB`;
    if (v < 1024 * 1024 * 1024) return `${(v / 1024 / 1024).toFixed(2)} MB`;
    return `${(v / 1024 / 1024 / 1024).toFixed(2)} GB`;
  }

  function notify(msg) {
    if (typeof window.toast === "function") window.toast(msg);
  }

  const OP_LABELS = {
    delete: "删除样本",
    convert: "正负互转",
    update: "覆盖标签",
    boxes: "覆盖画框",
  };

  async function loadTrash() {
    if (T.loading) return;
    T.loading = true;
    try {
      const r = await fetch("/api/samples/trash");
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.error || d.detail || "读取回收站失败");
      T.items = d.items || [];
      const sum = $("trashSummary");
      if (sum) {
        sum.textContent = `共 ${d.total || 0} 条可恢复事务 · 过期 ${d.expired_count || 0} 条 · 占用 ${fmtBytes(d.total_bytes || 0)}（默认保留 ${d.ttl_days || 14} 天，不自动清理）`;
      }
      renderList();
    } catch (e) {
      notify("加载回收站失败：" + (e.message || e));
    } finally {
      T.loading = false;
    }
  }

  function renderList() {
    const empty = $("trashEmpty");
    const list = $("trashList");
    if (!empty || !list) return;
    if (!T.items.length) {
      empty.hidden = false;
      list.hidden = true;
      list.innerHTML = "";
      return;
    }
    empty.hidden = true;
    list.hidden = false;
    list.innerHTML = T.items.map((it) => {
      const opLbl = OP_LABELS[it.op] || it.op || "操作";
      const badge = it.expired
        ? '<span class="ux-badge warn">已过期可清理</span>'
        : '<span class="ux-badge info">可恢复</span>';
      const linked = it.linked_count ? ` · 含关联副本 ${it.linked_count}` : "";
      return `
        <div class="ux-row" data-tx="${esc(it.tx_id)}">
          <div class="ux-row-main">
            <div class="ux-row-title">
              ${badge}
              <span class="ux-op">${esc(opLbl)}</span>
              <span>${esc(it.summary)}</span>
            </div>
            <div class="ux-row-sub">
              <span>${esc(it.created_at)}</span>
              <span>到期：${esc(it.expires_at)}</span>
              <span>影响 ${it.affected_count} 条${linked}</span>
              <span>备份 ${fmtBytes(it.size_bytes)}</span>
            </div>
          </div>
          <div class="ux-row-actions">
            <button class="btn green small" data-restore="${esc(it.tx_id)}" type="button">恢复</button>
            <button class="btn ghost small" data-del="${esc(it.tx_id)}" type="button">彻底删除</button>
          </div>
        </div>
      `;
    }).join("");
  }

  async function restoreTx(txId, policy = "abort") {
    try {
      const r = await fetch(`/api/samples/trash/${encodeURIComponent(txId)}/restore`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conflict_policy: policy }),
      });
      const d = await r.json();
      if (r.status === 409 && (Array.isArray(d.conflicts) || Array.isArray(d.missing_backups))) {
        const items = [].concat(d.missing_backups || [], d.conflicts || []);
        const hasMissing = Array.isArray(d.missing_backups) && d.missing_backups.length > 0;
        openConflictPrompt(txId, items, d.error || "检测到恢复冲突或备份缺失", hasMissing);
        return;
      }
      if (!r.ok || !d.ok) {
        throw new Error(d.error || d.detail || "恢复失败");
      }
      const parts = [];
      if (d.restored_pos) parts.push(`正样本 ${d.restored_pos}`);
      if (d.restored_neg) parts.push(`负样本 ${d.restored_neg}`);
      if ((d.renamed || []).length) parts.push(`重命名 ${d.renamed.length}`);
      if ((d.skipped || []).length) parts.push(`跳过 ${d.skipped.length}`);
      if ((d.remaining_items || []).length) parts.push(`剩余未恢复 ${d.remaining_items.length}`);
      notify(`恢复完成：${parts.join(" · ") || "已还原"}`);
      await loadTrash();
      if (typeof window.ehSamplesReload === "function") window.ehSamplesReload();
    } catch (e) {
      notify("恢复失败：" + (e.message || e));
    }
  }

  function openConflictPrompt(txId, conflicts, errMsg, hasMissing = false) {
    const box = $("trashConflictBox");
    if (!box) return;
    const rows = conflicts.slice(0, 12).map((c) =>
      `<li><b>[${esc(c.kind === "pos" ? "正样本" : "负样本")}]</b> ${esc(c.rel)} — ${esc(c.reason)}</li>`
    ).join("");
    const more = conflicts.length > 12 ? `<li class="hint">… 其余 ${conflicts.length - 12} 项</li>` : "";
    box.hidden = false;
    box.innerHTML = `
      <div class="ux-conflict-head">${esc(errMsg)}</div>
      <ul class="ux-conflict-list">${rows}${more}</ul>
      <div class="ux-conflict-actions">
        ${hasMissing ? "" : '<button class="btn primary small" data-pol="rename" type="button">保留两者（自动重命名）</button>'}
        ${hasMissing ? "" : '<button class="btn red small" data-pol="overwrite" type="button">覆盖现有条目</button>'}
        <button class="btn ghost small" data-pol="skip" type="button">${hasMissing ? "跳过缺失项并仅恢复可用项" : "跳过冲突项"}</button>
        <button class="btn ghost small" data-pol="cancel" type="button">取消</button>
      </div>
    `;
    box.onclick = async (ev) => {
      const btn = ev.target.closest("button[data-pol]");
      if (!btn) return;
      const pol = btn.dataset.pol;
      box.hidden = true;
      box.innerHTML = "";
      if (pol !== "cancel") {
        await restoreTx(txId, pol);
      }
    };
  }

  async function deleteTx(txId) {
    try {
      const r = await fetch(`/api/samples/trash/${encodeURIComponent(txId)}`, { method: "DELETE" });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.error || d.detail || "删除失败");
      notify(`已清理回收站记录，释放 ${fmtBytes(d.freed_bytes || 0)}`);
      await loadTrash();
    } catch (e) {
      notify("删除回收站记录失败：" + (e.message || e));
    }
  }

  async function purgeExpired() {
    try {
      const r = await fetch("/api/samples/trash/purge_expired", { method: "POST" });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.error || d.detail || "清理失败");
      notify(d.purged_count
        ? `已清理 ${d.purged_count} 条过期/已恢复记录，释放 ${fmtBytes(d.freed_bytes || 0)}`
        : "没有需要清理的过期记录");
      await loadTrash();
    } catch (e) {
      notify("清理过期记录失败：" + (e.message || e));
    }
  }

  function openModal() {
    const m = $("trashModal");
    if (!m) return;
    T.open = true;
    m.hidden = false;
    const cbox = $("trashConflictBox");
    if (cbox) { cbox.hidden = true; cbox.innerHTML = ""; }
    loadTrash();
  }

  function closeModal() {
    const m = $("trashModal");
    if (!m) return;
    T.open = false;
    m.hidden = true;
  }

  // 批量失败项单独重试面板
  function renderBatchRetry() {
    const bar = $("samplesRetryBar");
    if (!bar) return;
    const pr = T.pendingRetry;
    if (!pr || !pr.failedItems || !pr.failedItems.length) {
      bar.hidden = true;
      bar.innerHTML = "";
      return;
    }
    const retryable = pr.failedItems.filter((x) => x.retryable !== false);
    const itemsHtml = pr.failedItems.slice(0, 8).map((x) =>
      `<li><code>${esc(x.rel)}</code>：${esc(x.error || x.code || "失败")}${x.retryable === false ? "（不可重试）" : ""}</li>`
    ).join("");
    const more = pr.failedItems.length > 8 ? `<li>… 其余 ${pr.failedItems.length - 8} 项</li>` : "";
    bar.hidden = false;
    bar.innerHTML = `
      <div class="ux-retry-head">
        <span><b>${esc(pr.title)}</b> 有 ${pr.failedItems.length} 项失败（可重试 ${retryable.length} 项，已成功项不会重跑）</span>
        <div class="ux-retry-btns">
          ${retryable.length ? '<button id="retryFailedOnlyBtn" class="btn primary small" type="button">仅重试失败项</button>' : ""}
          <button id="retryDismissBtn" class="btn ghost small" type="button">关闭提示</button>
        </div>
      </div>
      <ul class="ux-retry-list">${itemsHtml}${more}</ul>
    `;
    const rbtn = $("retryFailedOnlyBtn");
    if (rbtn) {
      rbtn.onclick = async () => {
        rbtn.disabled = true;
        const rels = retryable.map((x) => x.rel);
        try {
          await pr.retryFn(rels);
        } finally {
          rbtn.disabled = false;
        }
      };
    }
    const dbtn = $("retryDismissBtn");
    if (dbtn) {
      dbtn.onclick = () => {
        T.pendingRetry = null;
        renderBatchRetry();
      };
    }
  }

  window.ehShowBatchRetry = function (title, failedItems, retryFn) {
    const list = Array.isArray(failedItems) ? failedItems : [];
    if (!list.length) {
      T.pendingRetry = null;
      renderBatchRetry();
      return;
    }
    T.pendingRetry = { title, failedItems: list, retryFn };
    renderBatchRetry();
  };

  window.ehOpenTrash = openModal;

  function init() {
    const btn = $("samplesTrashBtn");
    if (btn) btn.addEventListener("click", openModal);
    const closeBtn = $("trashCloseBtn");
    if (closeBtn) closeBtn.addEventListener("click", closeModal);
    const bg = $("trashBg");
    if (bg) bg.addEventListener("click", closeModal);
    const refBtn = $("trashRefreshBtn");
    if (refBtn) refBtn.addEventListener("click", loadTrash);
    const purgeBtn = $("trashPurgeBtn");
    if (purgeBtn) purgeBtn.addEventListener("click", purgeExpired);
    const list = $("trashList");
    if (list) {
      list.addEventListener("click", (ev) => {
        const rb = ev.target.closest("button[data-restore]");
        if (rb) { restoreTx(rb.dataset.restore, "abort"); return; }
        const db = ev.target.closest("button[data-del]");
        if (db) { deleteTx(db.dataset.del); return; }
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
