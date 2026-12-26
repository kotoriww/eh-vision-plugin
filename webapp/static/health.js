/* 样本管理：只读数据健康检查 MVP（严禁自动修改数据） */
(function () {
  "use strict";

  const byId = (id) => document.getElementById(id);

  const SEV_LABELS = { error: "错误", warn: "警告", info: "提示" };

  const H = {
    open: false,
    status: "idle",
    jobId: "",
    severity: "all",
    issueType: "",
    kind: "all",
    q: "",
    page: 1,
    pageSize: 50,
    filteredTotal: 0,
    issues: [],
    summary: {},
    issueLabels: {},
    timer: null,
    reqSeq: 0,
    starting: false,
    cancelling: false,
    pollErrors: 0,
  };

  let searchTimer = null;

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function stopPoll() {
    if (H.timer) {
      clearTimeout(H.timer);
      H.timer = null;
    }
  }

  function buildFilterQs(extra = {}) {
    const p = new URLSearchParams();
    p.set("severity", H.severity);
    if (H.issueType) p.set("issue_type", H.issueType);
    if (H.kind && H.kind !== "all") p.set("kind", H.kind);
    if (H.q) p.set("q", H.q);
    for (const [k, v] of Object.entries(extra)) {
      p.set(k, String(v));
    }
    return p.toString();
  }

  function syncControls() {
    const running = H.status === "running" || H.status === "cancelling";
    const startBtn = byId("healthStartBtn");
    const cancelBtn = byId("healthCancelBtn");
    const modeSel = byId("healthModeSel");
    const expJson = byId("healthExportJson");
    const expCsv = byId("healthExportCsv");
    if (startBtn) {
      startBtn.disabled = running || H.starting;
      startBtn.textContent = running ? "检查中…" : (H.status === "done" ? "重新检查" : "开始检查");
    }
    if (cancelBtn) {
      cancelBtn.hidden = !running;
      cancelBtn.disabled = H.cancelling || H.status === "cancelling";
      cancelBtn.textContent = H.cancelling || H.status === "cancelling" ? "正在停止…" : "停止检查";
    }
    if (modeSel) modeSel.disabled = running || H.starting;
    const canExport = H.status === "done";
    if (expJson) expJson.disabled = !canExport;
    if (expCsv) expCsv.disabled = !canExport;
  }

  function renderSummary() {
    const box = byId("healthSummary");
    if (!box) return;
    const sm = H.summary || {};
    if (!sm.checked_total && H.status !== "done") {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    const sev = sm.by_severity || {};
    const vs = sm.val_stats || {};
    const byType = sm.by_type || {};
    const valMissingCnt = Number(byType.val_missing_entry || 0);
    const modeTxt = vs.content_mode === "full"
      ? `全量哈希（SHA-256 ${vs.tier3_full_hashed || 0} 次）`
      : `分级快检（同大小命中 ${vs.tier1_size_hits || 0} · 首尾抽样 ${vs.tier2_quick_hashed || 0} · 全量确认 ${vs.tier3_full_hashed || 0}）`;
    const missingAction = valMissingCnt > 0
      ? `<button id="healthGoValMgmtBtn" class="btn ghost small hc-go-val-summary" type="button" title="健康检查保持只读；前往训练控制台验证集管理预览并处理缺失条目">验证集缺失 ${valMissingCnt} 条 · 去验证集管理</button>`
      : "";
    box.innerHTML = `
      <span class="hc-stat">已检 <b>${sm.checked_total || 0}</b>（正 ${sm.pos_total || 0} / 负 ${sm.neg_total || 0}）</span>
      <span class="hc-stat err">错误 <b>${sev.error || 0}</b></span>
      <span class="hc-stat warn">警告 <b>${sev.warn || 0}</b></span>
      <span class="hc-stat">耗时 <b>${sm.elapsed_sec || 0}s</b></span>
      <span class="hc-stat hint">验证集：${vs.split_exists ? `正 ${vs.pos_val_count || 0} / 负 ${vs.neg_val_count || 0}` : "未生成切分"} · ${esc(modeTxt)}</span>
      ${missingAction}
    `;
    const goBtn = byId("healthGoValMgmtBtn");
    if (goBtn) {
      goBtn.addEventListener("click", () => {
        const missingItem = (H.issues || []).find((x) => x.issue_type === "val_missing_entry");
        const inferredKind = (missingItem && ((missingItem.detail && missingItem.detail.split_kind) || missingItem.kind))
          || (H.kind === "neg" ? "neg" : "pos");
        const targetKind = inferredKind === "neg" ? "neg" : "pos";
        closeHealthModal();
        if (typeof window.ehOpenValSplitManager === "function") {
          window.ehOpenValSplitManager(targetKind);
        }
      });
    }
  }

  function renderList() {
    const list = byId("healthList");
    const empty = byId("healthEmpty");
    const pager = byId("healthPager");
    const pageInfo = byId("healthPageInfo");
    const prevBtn = byId("healthPrev");
    const nextBtn = byId("healthNext");
    if (!list || !empty) return;

    if (H.status === "idle") {
      list.hidden = true;
      empty.hidden = false;
      empty.textContent = "尚未执行检查。点击「开始检查」以只读方式扫描正负样本清单、图片完整性、标注框、标签、linked_pos 与训练/验证集重叠。";
      if (pager) pager.hidden = true;
      return;
    }
    if (H.status === "running" || H.status === "cancelling") {
      list.hidden = true;
      empty.hidden = false;
      empty.textContent = "正在执行只读健康检查，请稍候…";
      if (pager) pager.hidden = true;
      return;
    }
    if (H.status === "cancelled") {
      list.hidden = true;
      empty.hidden = false;
      empty.textContent = "健康检查已停止，未生成完整报告。可点击「开始检查」重新扫描。";
      if (pager) pager.hidden = true;
      return;
    }
    if (H.status === "error") {
      list.hidden = true;
      empty.hidden = false;
      empty.textContent = "检查失败：" + (H.error || "未知错误");
      if (pager) pager.hidden = true;
      return;
    }
    if (!H.issues.length) {
      list.hidden = true;
      empty.hidden = false;
      empty.textContent = H.filteredTotal === 0 && (H.summary.issue_total || 0) === 0
        ? "未发现异常，当前样本库健康。"
        : "当前筛选条件下没有匹配的异常条目。";
      if (pager) pager.hidden = true;
      return;
    }

    empty.hidden = true;
    list.hidden = false;
    list.innerHTML = H.issues.map((it, idx) => {
      const sev = it.severity || "warn";
      const sevTxt = SEV_LABELS[sev] || sev;
      const typeLabel = H.issueLabels[it.issue_type] || it.issue_type || "";
      const kindTxt = it.kind === "pos" ? "正样本" : (it.kind === "neg" ? "负样本" : "验证集");
      const isValMissing = it.issue_type === "val_missing_entry";
      const canLocate = !isValMissing && (it.kind === "pos" || it.kind === "neg") && it.rel && it.rel !== "tags.json";
      const targetKind = (it.detail && it.detail.split_kind) || (it.kind === "neg" ? "neg" : "pos");
      const targetLabel = targetKind === "neg" ? "负库" : "正库";
      return `
        <div class="hc-item hc-sev-${esc(sev)}">
          <div class="hc-item-head">
            <span class="hc-badge ${esc(sev)}">${esc(sevTxt)}</span>
            <span class="hc-badge type">${esc(typeLabel)}</span>
            <span class="hc-badge kind">${esc(kindTxt)}</span>
            <span class="hc-rel" title="${esc(it.rel)}">${esc(it.rel)}</span>
            <div class="spacer"></div>
            ${isValMissing ? `<button class="btn primary small hc-go-val-mgmt" data-kind="${esc(targetKind)}" type="button" title="跳转到训练控制台验证集管理并自动选中${esc(targetLabel)}">去验证集管理</button>` : ""}
            ${canLocate ? `<button class="btn ghost small hc-locate" data-idx="${idx}" type="button">定位条目</button>` : ""}
            <button class="btn ghost small hc-copy" data-idx="${idx}" type="button">复制路径</button>
          </div>
          <div class="hc-msg">${esc(it.message)}</div>
        </div>
      `;
    }).join("");

    list.querySelectorAll(".hc-go-val-mgmt").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetKind = btn.dataset.kind === "neg" ? "neg" : "pos";
        closeHealthModal();
        if (typeof window.ehOpenValSplitManager === "function") {
          window.ehOpenValSplitManager(targetKind);
        }
      });
    });
    list.querySelectorAll(".hc-locate").forEach((btn) => {
      btn.addEventListener("click", () => {
        const it = H.issues[Number(btn.dataset.idx)];
        if (!it) return;
        closeHealthModal();
        if (typeof window.ehLocateSample === "function") {
          window.ehLocateSample(it.kind, it.rel);
        }
      });
    });
    list.querySelectorAll(".hc-copy").forEach((btn) => {
      btn.addEventListener("click", () => {
        const it = H.issues[Number(btn.dataset.idx)];
        if (!it) return;
        const text = it.path || it.rel || "";
        if (typeof copyToClipboard === "function") {
          copyToClipboard(text, "已复制路径");
        } else if (navigator.clipboard) {
          navigator.clipboard.writeText(text).then(() => toast("已复制路径")).catch(() => {});
        }
      });
    });

    const pages = Math.max(1, Math.ceil(H.filteredTotal / H.pageSize));
    if (pager) pager.hidden = H.filteredTotal <= H.pageSize;
    if (pageInfo) pageInfo.textContent = `第 ${H.page}/${pages} 页（共 ${H.filteredTotal} 条）`;
    if (prevBtn) prevBtn.disabled = H.page <= 1;
    if (nextBtn) nextBtn.disabled = H.page >= pages;
  }

  async function fetchStatus(scheduleNext = true) {
    const seq = ++H.reqSeq;
    const offset = (H.page - 1) * H.pageSize;
    let d;
    try {
      d = await api("/api/samples/health/status?" + buildFilterQs({ offset, limit: H.pageSize }));
    } catch (e) {
      if (seq !== H.reqSeq) return;
      H.pollErrors = (H.pollErrors || 0) + 1;
      const wasRunning = H.status === "running" || H.status === "cancelling";
      if (H.pollErrors === 1 || !wasRunning) {
        toast("读取健康检查状态失败：" + e.message, true);
      }
      stopPoll();
      if (scheduleNext && H.open && wasRunning && H.pollErrors < 3) {
        const stEl = byId("healthStatusText");
        if (stEl) stEl.textContent = `状态查询暂时失败，正在重试（${H.pollErrors}/3）…`;
        H.timer = setTimeout(() => fetchStatus(true), 1200);
        syncControls();
        return;
      }
      if (wasRunning) {
        H.status = "error";
        H.error = "状态同步失败：" + e.message;
        const progWrap = byId("healthProgressWrap");
        if (progWrap) progWrap.hidden = true;
        const stEl = byId("healthStatusText");
        if (stEl) stEl.textContent = `状态同步失败：${e.message}`;
        renderList();
      }
      syncControls();
      return;
    }
    if (seq !== H.reqSeq) return;
    H.pollErrors = 0;
    H.jobId = d.job_id || "";
    H.status = d.status || "idle";
    H.error = d.error || "";
    H.summary = d.summary || {};
    H.issueLabels = d.issue_labels || H.issueLabels;
    H.filteredTotal = Number(d.filtered_total || 0);
    H.issues = d.issues || [];

    const stEl = byId("healthStatusText");
    const progWrap = byId("healthProgressWrap");
    const progFill = byId("healthProgressFill");
    const progText = byId("healthProgressText");
    const controls = byId("healthControls");

    const running = H.status === "running" || H.status === "cancelling";
    if (progWrap) progWrap.hidden = !running;
    if (running) {
      const total = Number(d.total || 0);
      const proc = Number(d.processed || 0);
      const pct = total > 0 ? Math.min(100, (proc / total) * 100) : 15;
      if (progFill) progFill.style.width = `${pct.toFixed(1)}%`;
      if (progText) {
        progText.textContent = total > 0
          ? `${d.stage || "检查中"} · ${proc}/${total}（${pct.toFixed(0)}%）`
          : (d.stage || "准备中…");
      }
      if (stEl) stEl.textContent = "只读检查进行中（不会修改任何文件或清单）";
    } else if (H.status === "done") {
      if (stEl) stEl.textContent = `上次检查完成：${d.finished_at || ""}（只读报告，未改动数据）`;
    } else if (H.status === "cancelled") {
      if (stEl) stEl.textContent = `检查已停止（${d.finished_at || ""}）`;
    } else if (H.status === "error") {
      if (stEl) stEl.textContent = `检查出错：${H.error}`;
    } else {
      if (stEl) stEl.textContent = "只读扫描正负样本清单、图像、标注框、标签、关联与验证集重叠";
    }

    if (controls) controls.hidden = H.status !== "done";
    syncControls();
    renderSummary();
    renderList();

    stopPoll();
    if (scheduleNext && H.open && running) {
      H.timer = setTimeout(() => fetchStatus(true), 400);
    }
  }

  async function startHealth() {
    if (H.starting || H.status === "running" || H.status === "cancelling") return;
    H.starting = true;
    syncControls();
    const mode = (byId("healthModeSel") && byId("healthModeSel").value) || "tiered";
    try {
      const d = await api("/api/samples/health/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content_mode: mode }),
      });
      if (!d.ok) throw new Error(d.error || "启动失败");
      if (d.already_running) {
        toast("已有健康检查正在运行，已自动续接进度");
      }
      H.page = 1;
      H.pollErrors = 0;
      H.status = d.status || "running";
      await fetchStatus(true);
    } catch (e) {
      toast("启动健康检查失败：" + e.message, true);
    } finally {
      H.starting = false;
      syncControls();
    }
  }

  async function cancelHealth() {
    if (H.cancelling) return;
    H.cancelling = true;
    syncControls();
    try {
      const d = await api("/api/samples/health/cancel", { method: "POST" });
      if (!d.ok) throw new Error(d.error || "停止失败");
      toast(d.message || "健康检查已停止");
    } catch (e) {
      toast("停止失败：" + e.message, true);
    } finally {
      H.cancelling = false;
      H.pollErrors = 0;
      await fetchStatus(true);
    }
  }

  function exportReport(format) {
    if (H.status !== "done") return;
    const url = "/api/samples/health/export?" + buildFilterQs({ format });
    window.open(url, "_blank");
  }

  function openHealthModal() {
    const modal = byId("healthModal");
    if (!modal) return;
    H.open = true;
    H.pollErrors = 0;
    modal.hidden = false;
    fetchStatus(true);
  }

  function closeHealthModal() {
    const modal = byId("healthModal");
    if (modal) modal.hidden = true;
    H.open = false;
    stopPoll();
  }

  function init() {
    const openBtn = byId("samplesHealthBtn");
    if (openBtn) openBtn.addEventListener("click", openHealthModal);
    const closeBtn = byId("healthCloseBtn");
    if (closeBtn) closeBtn.addEventListener("click", closeHealthModal);
    const bg = byId("healthBg");
    if (bg) bg.addEventListener("click", closeHealthModal);
    const startBtn = byId("healthStartBtn");
    if (startBtn) startBtn.addEventListener("click", startHealth);
    const cancelBtn = byId("healthCancelBtn");
    if (cancelBtn) cancelBtn.addEventListener("click", cancelHealth);
    const expJson = byId("healthExportJson");
    if (expJson) expJson.addEventListener("click", () => exportReport("json"));
    const expCsv = byId("healthExportCsv");
    if (expCsv) expCsv.addEventListener("click", () => exportReport("csv"));

    document.querySelectorAll("#healthSevTabs .hc-sev-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#healthSevTabs .hc-sev-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        H.severity = btn.dataset.sev || "all";
        H.page = 1;
        fetchStatus(false);
      });
    });

    const typeSel = byId("healthTypeSel");
    if (typeSel) {
      typeSel.addEventListener("change", () => {
        H.issueType = typeSel.value;
        H.page = 1;
        fetchStatus(false);
      });
    }
    const kindSel = byId("healthKindSel");
    if (kindSel) {
      kindSel.addEventListener("change", () => {
        H.kind = kindSel.value || "all";
        H.page = 1;
        fetchStatus(false);
      });
    }
    const qInput = byId("healthSearch");
    if (qInput) {
      qInput.addEventListener("input", () => {
        clearTimeout(searchTimer);
        searchTimer = setTimeout(() => {
          H.q = qInput.value.trim();
          H.page = 1;
          fetchStatus(false);
        }, 220);
      });
    }
    const prevBtn = byId("healthPrev");
    if (prevBtn) {
      prevBtn.addEventListener("click", () => {
        if (H.page <= 1) return;
        H.page -= 1;
        fetchStatus(false);
      });
    }
    const nextBtn = byId("healthNext");
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        const pages = Math.max(1, Math.ceil(H.filteredTotal / H.pageSize));
        if (H.page >= pages) return;
        H.page += 1;
        fetchStatus(false);
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
