// Batch 3：训练实验追溯、续训指纹强校验与模型发布历史/回滚
(function () {
  const $ = (id) => document.getElementById(id);

  const E = {
    tab: "experiments", // experiments | releases
    targetFilter: "",
    exps: [],
    releases: [],
    active: {},
  };

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function notify(msg) {
    if (typeof window.toast === "function") window.toast(msg);
  }

  const TARGET_NAMES = { det: "检测器", gate: "门控", attr: "属性" };
  const MODE_NAMES = { finetune: "增量微调", retrain: "全量重训" };

  async function loadData() {
    try {
      const q = E.targetFilter ? `?target=${encodeURIComponent(E.targetFilter)}` : "";
      const [r1, r2] = await Promise.all([
        fetch("/api/studio/experiments" + q),
        fetch("/api/studio/releases"),
      ]);
      const d1 = await r1.json();
      const d2 = await r2.json();
      if (r1.ok && d1.ok) E.exps = d1.items || [];
      if (r2.ok && d2.ok) {
        E.releases = d2.items || [];
        E.active = d2.active || {};
      }
      render();
    } catch (e) {
      notify("读取实验与发布记录失败：" + (e.message || e));
    }
  }

  function render() {
    const body = $("expBody");
    const tabExp = $("expTabExps");
    const tabRel = $("expTabRels");
    if (tabExp) tabExp.classList.toggle("active", E.tab === "experiments");
    if (tabRel) tabRel.classList.toggle("active", E.tab === "releases");
    if (!body) return;

    if (E.tab === "experiments") {
      if (!E.exps.length) {
        body.innerHTML = '<div class="dup-empty">暂无实验记录（新启动的训练会自动记录数据指纹、切分版本、底座与代码版本；历史旧记录无快照显示「未知」）。</div>';
        return;
      }
      body.innerHTML = E.exps.map((it) => {
        const stCls = it.status === "done" ? "info" : (it.status === "failed" ? "error" : "warn");
        const passed = it.passed === true ? "通过门禁" : (it.passed === false ? "未过门禁" : "未知");
        return `
          <div class="ux-row">
            <div class="ux-row-main">
              <div class="ux-row-title">
                <span class="ux-badge ${stCls}">${esc(it.status)}</span>
                <b>${esc(TARGET_NAMES[it.target] || it.target)} · ${esc(MODE_NAMES[it.mode] || it.mode)}</b>
                <code class="ux-code">${esc(it.exp_id)}</code>
              </div>
              <div class="ux-row-sub">
                <span>时间：${esc(it.created_at)}</span>
                <span>数据指纹：<code>${esc(it.data_fingerprint)}</code></span>
                <span>考卷：${esc(it.split_version)} (<code>${esc(it.split_sha256)}</code>)</span>
                <span>底座：${esc(it.base_model)}</span>
                <span>代码：<code>${esc(it.code_commit)}</code></span>
                <span>候选：${esc(it.candidate_name)} (<code>${esc(it.candidate_sha256)}</code> · ${esc(passed)})</span>
              </div>
            </div>
          </div>
        `;
      }).join("");
      return;
    }

    // releases tab
    const actTxt = Object.entries(E.active || {})
      .map(([k, v]) => `${TARGET_NAMES[k] || k}: ${v || "未知"}`)
      .join(" · ");
    const actBar = `<div class="ux-active-bar">当前线上权重：${esc(actTxt || "未知")}</div>`;
    if (!E.releases.length) {
      body.innerHTML = actBar + '<div class="dup-empty">暂无发布与回滚记录。</div>';
      return;
    }
    body.innerHTML = actBar + E.releases.map((r) => {
      const canRb = r.prev_exists && r.prev_model && r.prev_model !== "未知";
      const actBadge = r.action === "rollback"
        ? '<span class="ux-badge warn">回滚</span>'
        : '<span class="ux-badge info">热更新</span>';
      return `
        <div class="ux-row">
          <div class="ux-row-main">
            <div class="ux-row-title">
              ${actBadge}
              <b>${esc(TARGET_NAMES[r.target] || r.target)}</b>
              <span>${esc(r.prev_model)} → ${esc(r.new_model)}</span>
              ${r.is_current ? '<span class="ux-badge info">当前线上</span>' : ""}
            </div>
            <div class="ux-row-sub">
              <span>${esc(r.timestamp)}</span>
              <span>实验：<code>${esc(r.exp_id)}</code></span>
              <span>SHA-256：<code>${esc(String(r.new_sha256 || "未知").slice(0, 12))}</code></span>
              ${r.note ? `<span>备注：${esc(r.note)}</span>` : ""}
            </div>
          </div>
          <div class="ux-row-actions">
            <button class="btn ghost small" data-rollback="${esc(r.release_id)}" ${canRb ? "" : "disabled"} title="${canRb ? "回滚到上一版本权重" : "上一版本权重文件缺失，不可回滚"}" type="button">回滚至 ${esc(r.prev_model)}</button>
          </div>
        </div>
      `;
    }).join("");
  }

  async function doRollback(releaseId) {
    const release = E.releases.find((item) => item.release_id === releaseId);
    if (!release || !release.prev_exists || !release.prev_model || release.prev_model === "未知") return;
    const target = TARGET_NAMES[release.target] || release.target;
    const current = E.active[release.target] || "未知";
    const ok = await window.ehConfirm(
      `确定回滚${target}权重？\n当前线上：${current}\n回滚目标：${release.prev_model}\n确认后将校验目标权重并重新加载推理管线。`,
      { title: `回滚${target}模型`, tone: "warn", okText: "确认回滚" },
    );
    if (!ok) return;
    try {
      const r = await fetch("/api/studio/rollback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ release_id: releaseId }),
      });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.detail || d.error || "回滚失败");
      notify(`已回滚 ${TARGET_NAMES[d.target] || d.target} 至 ${d.model}`);
      await loadData();
    } catch (e) {
      notify("回滚失败：" + (e.message || e));
    }
  }

  // 供 studio.js 在点击「续训」前调用强校验
  window.ehCheckResumeBeforeStart = async function (target, mode, epochs, closeMosaicPct) {
    try {
      const r = await fetch("/api/studio/resume_check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target,
          mode,
          epochs: epochs || null,
          close_mosaic_pct: closeMosaicPct != null ? closeMosaicPct : null,
        }),
      });
      const d = await r.json();
      if (!r.ok || !d.ok) return { compatible: true, blocking: false, diffs: [], message: "" };
      return d;
    } catch (_) {
      return { compatible: true, blocking: false, diffs: [], message: "" };
    }
  };

  function openModal(tab) {
    const m = $("expModal");
    if (!m) return;
    if (tab === "experiments" || tab === "releases") {
      E.tab = tab;
    }
    m.hidden = false;
    loadData();
  }

  function closeModal() {
    const m = $("expModal");
    if (!m) return;
    m.hidden = true;
  }

  window.ehOpenExperiments = openModal;

  function init() {
    const btn = $("trainExpBtn");
    if (btn) btn.addEventListener("click", () => openModal("experiments"));
    const expTabBtn = $("trainExpTabBtn");
    if (expTabBtn) expTabBtn.addEventListener("click", () => openModal("experiments"));
    const relTabBtn = $("trainRelTabBtn");
    if (relTabBtn) relTabBtn.addEventListener("click", () => openModal("releases"));
    const closeBtn = $("expCloseBtn");
    if (closeBtn) closeBtn.addEventListener("click", closeModal);
    const bg = $("expBg");
    if (bg) bg.addEventListener("click", closeModal);
    const refBtn = $("expRefreshBtn");
    if (refBtn) refBtn.addEventListener("click", loadData);
    const tabExp = $("expTabExps");
    if (tabExp) tabExp.addEventListener("click", () => { E.tab = "experiments"; render(); });
    const tabRel = $("expTabRels");
    if (tabRel) tabRel.addEventListener("click", () => { E.tab = "releases"; render(); });
    const sel = $("expTargetSel");
    if (sel) sel.addEventListener("change", () => { E.targetFilter = sel.value || ""; loadData(); });
    const body = $("expBody");
    if (body) {
      body.addEventListener("click", (ev) => {
        const rb = ev.target.closest("button[data-rollback]");
        if (rb) doRollback(rb.dataset.rollback);
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
