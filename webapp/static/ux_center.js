// Batch 4：统一任务中心（刷新重连）、四类复核队列、快捷键说明、离开确认与首次引导
(function () {
  const $ = (id) => document.getElementById(id);
  const ONBOARD_KEY = "eh_onboarding_v1_done";

  const U = {
    tasks: [],
    activeCount: 0,
    taskTimer: null,
    taskOpen: false,
    reviewOpen: false,
    reviewBucket: "low_conf",
    reviewPage: 1,
    reviewCounts: {},
    onboardStep: 0,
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

  const STATUS_LABELS = {
    queued: "排队中",
    running: "运行中",
    stopping: "正在停止…",
    stopped: "已确认退出",
    done: "已完成",
    failed: "失败",
  };

  const BUCKET_LABELS = {
    low_conf: "低置信",
    conflict: "纯冲突",
    missing_label: "全空",
  };

  // ---------------- 1. 统一任务中心 + 刷新重连 ----------------
  async function pollTasks() {
    try {
      const url = U.taskOpen ? "/api/tasks" : "/api/tasks/active";
      const r = await fetch(url);
      const d = await r.json();
      if (r.ok && d.ok) {
        U.activeCount = Number(d.active_count || 0);
        if (U.taskOpen) U.tasks = d.items || [];
        updateTaskBadge();
        if (U.taskOpen) renderTasks();
      }
    } catch (_) {
      // 忽略偶发轮询抖动
    } finally {
      scheduleTaskPoll();
    }
  }

  function scheduleTaskPoll() {
    if (U.taskTimer) clearTimeout(U.taskTimer);
    const delay = (U.taskOpen || U.activeCount > 0) ? 2000 : 8000;
    U.taskTimer = setTimeout(pollTasks, delay);
  }

  function updateTaskBadge() {
    const b = $("taskCenterBadge");
    if (!b) return;
    if (U.activeCount > 0) {
      b.hidden = false;
      b.textContent = String(U.activeCount);
    } else {
      b.hidden = true;
    }
  }

  function renderTasks() {
    const list = $("taskCenterList");
    const empty = $("taskCenterEmpty");
    if (!list || !empty) return;
    if (!U.tasks.length) {
      empty.hidden = false;
      list.hidden = true;
      list.innerHTML = "";
      return;
    }
    empty.hidden = true;
    list.hidden = false;
    list.innerHTML = U.tasks.map((t) => {
      const stLbl = STATUS_LABELS[t.status] || t.status;
      const cls = t.status === "failed" ? "error" : (t.status === "running" || t.status === "done" ? "info" : "warn");
      const pct = t.total > 0 ? Math.min(100, Math.round((t.processed / t.total) * 100)) : (t.status === "done" ? 100 : 0);
      return `
        <div class="ux-row">
          <div class="ux-row-main">
            <div class="ux-row-title">
              <span class="ux-badge ${cls}">${esc(stLbl)}</span>
              <b>${esc(t.title)}</b>
              <span class="hint">${esc(t.stage || "")}</span>
            </div>
            <div class="ux-row-sub">
              <span>进度：${t.processed}/${t.total || "?"} (${pct}%)</span>
              ${t.started_at ? `<span>开始：${esc(t.started_at)}</span>` : ""}
              ${t.finished_at ? `<span>结束：${esc(t.finished_at)}</span>` : ""}
              ${t.error ? `<span class="ux-err-text">错误：${esc(t.error)}</span>` : ""}
            </div>
          </div>
          <div class="ux-row-actions">
            ${t.can_cancel ? `<button class="btn red small" data-tc-cancel="${esc(t.kind)}|${esc(t.task_id)}" type="button">${t.status === "stopping" ? "停止中…" : "停止"}</button>` : ""}
            ${t.can_retry ? `<button class="btn primary small" data-tc-retry="${esc(t.kind)}|${esc(t.task_id)}" type="button">重试</button>` : ""}
          </div>
        </div>
      `;
    }).join("");
  }

  async function cancelTask(kind, taskId) {
    try {
      const r = await fetch(`/api/tasks/${encodeURIComponent(kind)}/${encodeURIComponent(taskId)}/cancel`, {
        method: "POST",
      });
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.detail || d.error || "停止失败");
      notify(d.message || "已确认停止任务");
      await pollTasks();
    } catch (e) {
      notify("停止任务失败：" + (e.message || e));
      await pollTasks();
    }
  }

  async function retryTask(kind, taskId) {
    const task = U.tasks.find((x) => x.kind === kind && String(x.task_id) === String(taskId));
    const params = (task && task.retry_params && typeof task.retry_params === "object") ? task.retry_params : {};
    try {
      if (kind === "health") {
        const mode = String(params.content_mode || "").trim();
        if (!mode) {
          notify("缺少原健康检查参数（检测模式），无法直接重试，请在样本库重新发起");
          return;
        }
        const r = await fetch("/api/samples/health/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content_mode: mode }),
        });
        const d = await r.json();
        if (!r.ok || d.ok === false) throw new Error(d.detail || d.error || "重试健康检查失败");
        notify(`已按原参数（${mode}）重新发起健康检查`);
      } else if (kind === "train") {
        const target = String(params.target || "").trim();
        if (!target) {
          notify("缺少原训练任务参数（训练目标），无法直接重试，请在训练面板重新发起");
          return;
        }
        const payload = {
          target,
          mode: params.mode || "finetune",
          epochs: params.epochs != null ? params.epochs : null,
          close_mosaic_pct: params.close_mosaic_pct != null ? params.close_mosaic_pct : null,
          lr: params.lr != null ? params.lr : null,
          resume: Boolean(params.resume),
        };
        const r = await fetch("/api/studio/train", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const d = await r.json();
        if (!r.ok || d.ok === false) throw new Error(d.detail || d.error || "重试训练失败");
        notify(`已按原参数重新发起训练（${target}/${payload.mode}）`);
      } else if (kind === "scan") {
        const mode = String(params.mode || "").trim();
        if (mode === "reprocess" && params.hid) {
          const r = await fetch(`/api/history/reprocess/${encodeURIComponent(params.hid)}`, { method: "POST" });
          const d = await r.json();
          if (!r.ok || d.ok === false) throw new Error(d.detail || d.error || "重试历史重识失败");
          notify("已按原历史记录重新发起重识任务");
        } else if (mode === "scan" && params.path) {
          const r = await fetch("/api/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: params.path }),
          });
          const d = await r.json();
          if (!r.ok || d.ok === false) throw new Error(d.detail || d.error || "重试目录扫描失败");
          notify(`已按原目录重新发起识别：${params.path}`);
        } else {
          notify("缺少原识别任务参数（目录路径或历史记录ID），无法直接重试，请重新选择目录或上传文件");
          return;
        }
      } else if (kind === "dup") {
        const r = await fetch("/api/samples/dups/scan", {
          method: "POST",
        });
        const d = await r.json();
        if (!r.ok || d.ok === false) throw new Error(d.detail || d.error || "重试查重失败");
        notify(d.already_running ? "样本全量查重已在运行中" : "已重新发起样本全量查重");
      } else {
        notify(`未知任务类型 ${kind}，无法重试`);
        return;
      }
      await pollTasks();
    } catch (e) {
      notify("重试任务失败：" + (e.message || e));
      await pollTasks();
    }
  }

  function openTaskCenter() {
    const m = $("taskCenterModal");
    if (!m) return;
    U.taskOpen = true;
    m.hidden = false;
    pollTasks();
  }

  function closeTaskCenter() {
    const m = $("taskCenterModal");
    if (!m) return;
    U.taskOpen = false;
    m.hidden = true;
  }

  // ---------------- 2. 复核队列（4 类只读筛选） ----------------
  async function loadReview() {
    try {
      const url = `/api/review/queue?bucket=${encodeURIComponent(U.reviewBucket)}&page=${U.reviewPage}&page_size=40`;
      const r = await fetch(url);
      const d = await r.json();
      if (!r.ok || !d.ok) throw new Error(d.error || d.detail || "读取复核队列失败");
      U.reviewCounts = d.counts || {};
      renderReview(d);
    } catch (e) {
      notify("加载复核队列失败：" + (e.message || e));
    }
  }

  function renderReview(d) {
    document.querySelectorAll("#reviewTabs button[data-bucket]").forEach((btn) => {
      const bk = btn.dataset.bucket;
      btn.classList.toggle("active", bk === U.reviewBucket);
      const cnt = U.reviewCounts[bk] ?? 0;
      btn.textContent = `${BUCKET_LABELS[bk] || bk}（${cnt}）`;
    });
    const list = $("reviewList");
    const empty = $("reviewEmpty");
    const pager = $("reviewPager");
    const info = $("reviewPageInfo");
    if (!list || !empty) return;
    const items = d.items || [];
    if (!items.length) {
      empty.hidden = false;
      list.hidden = true;
      list.innerHTML = "";
      if (pager) pager.hidden = true;
      return;
    }
    empty.hidden = true;
    list.hidden = false;
    list.innerHTML = items.map((it) => {
      const srcLbl = it.source === "tag" ? "打标台" : (it.kind === "pos" ? "正样本" : "负样本");
      const canLocate = it.source === "sample" && it.rel;
      return `
        <div class="ux-row">
          <div class="ux-row-main">
            <div class="ux-row-title">
              <span class="ux-badge warn">${esc(srcLbl)}</span>
              <b>${esc(it.name || it.rel)}</b>
              <span class="hint">${esc(it.reason || "")}</span>
            </div>
            <div class="ux-row-sub">
              <span>${esc(it.rel)}</span>
              ${(it.tags || []).length ? `<span>标签：${esc(it.tags.join(" / "))}</span>` : ""}
            </div>
          </div>
          <div class="ux-row-actions">
            ${canLocate ? `<button class="btn ghost small" data-rv-locate="${esc(it.kind)}|${esc(it.rel)}" type="button">定位样本</button>` : '<button class="btn ghost small" data-rv-tag="1" type="button">前往打标台</button>'}
          </div>
        </div>
      `;
    }).join("");
    const pages = Math.max(1, Math.ceil((d.total || 0) / (d.page_size || 40)));
    if (pager) pager.hidden = pages <= 1;
    if (info) info.textContent = `第 ${d.page}/${pages} 页 · 共 ${d.total} 条`;
    const prev = $("reviewPrev");
    const next = $("reviewNext");
    if (prev) prev.disabled = d.page <= 1;
    if (next) next.disabled = d.page >= pages;
  }

  function openReview() {
    const m = $("reviewModal");
    if (!m) return;
    U.reviewOpen = true;
    U.reviewPage = 1;
    m.hidden = false;
    loadReview();
  }

  function closeReview() {
    const m = $("reviewModal");
    if (!m) return;
    U.reviewOpen = false;
    m.hidden = true;
  }

  // ---------------- 3. 快捷键说明弹窗（? 键） ----------------
  function openShortcuts() {
    const m = $("shortcutsModal");
    if (m) m.hidden = false;
  }

  function closeShortcuts() {
    const m = $("shortcutsModal");
    if (m) m.hidden = true;
  }

  // ---------------- 4. 首次引导（3 步轻量卡片，localStorage 控制） ----------------
  const ONBOARD_STEPS = [
    {
      title: "1 / 3 · 打标台与样本管理",
      body: "在「打标台」扫描本地图片或压缩包并人工复核，确认后归入正/负样本；在「样本管理」集中使用分层浏览、画框编辑、全量查重、只读健康检查、回收站恢复与待复核队列。",
    },
    {
      title: "2 / 3 · 训练控制台（训练 / 实验 / 发布 / 验证集）",
      body: "顶部「训练控制台」集中管理门控 / 属性 / 检测器训练与断点续训、实验追溯、模型发布回滚与验证集补齐/重建。",
    },
    {
      title: "3 / 3 · 全局任务中心与快捷键",
      body: "顶部单一「任务中心」可跨页重连查看全部后台任务并安全停止；随时按键盘 ? 键可打开快捷键速查表。",
    },
  ];

  function renderOnboard() {
    const st = ONBOARD_STEPS[U.onboardStep] || ONBOARD_STEPS[0];
    const t = $("onboardTitle");
    const b = $("onboardBody");
    const next = $("onboardNextBtn");
    if (t) t.textContent = st.title;
    if (b) b.textContent = st.body;
    if (next) next.textContent = U.onboardStep >= ONBOARD_STEPS.length - 1 ? "开始使用" : "下一步";
  }

  function finishOnboard() {
    try { localStorage.setItem(ONBOARD_KEY, "1"); } catch (_) {}
    const m = $("onboardingModal");
    if (m) m.hidden = true;
  }

  function maybeShowOnboard() {
    try {
      if (localStorage.getItem(ONBOARD_KEY) === "1") return;
    } catch (_) {
      return;
    }
    const m = $("onboardingModal");
    if (!m) return;
    U.onboardStep = 0;
    renderOnboard();
    m.hidden = false;
  }

  // ---------------- 5. 离开确认（未保存画框修改或活跃任务） ----------------
  function hasBlockingWork() {
    const dirtyBox = typeof window.ehHasUnsavedBoxEdits === "function" && window.ehHasUnsavedBoxEdits();
    return Boolean(dirtyBox || U.activeCount > 0);
  }

  function confirmLeave(customMsg) {
    if (!hasBlockingWork()) return true;
    return window.confirm(customMsg || "当前存在未保存的画框修改或运行中的任务，确定离开当前页面？");
  }

  window.ehHasBlockingWork = hasBlockingWork;
  window.ehConfirmLeave = confirmLeave;

  window.addEventListener("beforeunload", (ev) => {
    if (!hasBlockingWork()) return;
    ev.preventDefault();
    ev.returnValue = "当前存在未保存的画框修改或运行中的任务，确定离开？";
    return ev.returnValue;
  });

  // 全局 ? 快捷键（输入框内不触发）
  document.addEventListener("keydown", (ev) => {
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (ev.target && ev.target.isContentEditable)) {
      return;
    }
    if (ev.key === "?" && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
      ev.preventDefault();
      const m = $("shortcutsModal");
      if (m && !m.hidden) closeShortcuts();
      else openShortcuts();
    } else if (ev.key === "Escape") {
      if ($("shortcutsModal") && !$("shortcutsModal").hidden) closeShortcuts();
      else if ($("onboardingModal") && !$("onboardingModal").hidden) finishOnboard();
    }
  });

  window.ehOpenTaskCenter = openTaskCenter;
  window.ehOpenReviewQueue = openReview;
  window.ehOpenShortcuts = openShortcuts;

  function init() {
    const tcBtn = $("taskCenterBtn");
    if (tcBtn) tcBtn.addEventListener("click", openTaskCenter);
    const tcClose = $("taskCenterCloseBtn");
    if (tcClose) tcClose.addEventListener("click", closeTaskCenter);
    const tcBg = $("taskCenterBg");
    if (tcBg) tcBg.addEventListener("click", closeTaskCenter);
    const tcRef = $("taskCenterRefreshBtn");
    if (tcRef) tcRef.addEventListener("click", pollTasks);
    const tcList = $("taskCenterList");
    if (tcList) {
      tcList.addEventListener("click", (ev) => {
        const cb = ev.target.closest("button[data-tc-cancel]");
        if (cb) {
          const [k, id] = cb.dataset.tcCancel.split("|");
          cancelTask(k, id);
          return;
        }
        const rb = ev.target.closest("button[data-tc-retry]");
        if (rb) {
          const [rk, rid] = rb.dataset.tcRetry.split("|");
          retryTask(rk, rid);
        }
      });
    }

    const rvBtn = $("reviewQueueBtn");
    if (rvBtn) rvBtn.addEventListener("click", openReview);
    const rvClose = $("reviewCloseBtn");
    if (rvClose) rvClose.addEventListener("click", closeReview);
    const rvBg = $("reviewBg");
    if (rvBg) rvBg.addEventListener("click", closeReview);
    const rvTabs = $("reviewTabs");
    if (rvTabs) {
      rvTabs.addEventListener("click", (ev) => {
        const b = ev.target.closest("button[data-bucket]");
        if (!b) return;
        U.reviewBucket = b.dataset.bucket;
        U.reviewPage = 1;
        loadReview();
      });
    }
    const rvPrev = $("reviewPrev");
    if (rvPrev) rvPrev.addEventListener("click", () => { if (U.reviewPage > 1) { U.reviewPage--; loadReview(); } });
    const rvNext = $("reviewNext");
    if (rvNext) rvNext.addEventListener("click", () => { U.reviewPage++; loadReview(); });
    const rvList = $("reviewList");
    if (rvList) {
      rvList.addEventListener("click", (ev) => {
        const loc = ev.target.closest("button[data-rv-locate]");
        if (loc) {
          const [kind, ...rest] = loc.dataset.rvLocate.split("|");
          const rel = rest.join("|");
          closeReview();
          if (typeof window.ehLocateSample === "function") window.ehLocateSample(kind, rel);
          return;
        }
        const tg = ev.target.closest("button[data-rv-tag]");
        if (tg) {
          closeReview();
          const navTag = $("navTagBtn");
          if (navTag) navTag.click();
        }
      });
    }

    const scBtn = $("shortcutsBtn");
    if (scBtn) scBtn.addEventListener("click", openShortcuts);
    const scClose = $("shortcutsCloseBtn");
    if (scClose) scClose.addEventListener("click", closeShortcuts);
    const scBg = $("shortcutsBg");
    if (scBg) scBg.addEventListener("click", closeShortcuts);

    const obSkip = $("onboardSkipBtn");
    if (obSkip) obSkip.addEventListener("click", finishOnboard);
    const obNext = $("onboardNextBtn");
    if (obNext) {
      obNext.addEventListener("click", () => {
        if (U.onboardStep >= ONBOARD_STEPS.length - 1) finishOnboard();
        else { U.onboardStep++; renderOnboard(); }
      });
    }

    // 刷新重连：页面启动即拉取一次活跃任务
    pollTasks();
    maybeShowOnboard();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
