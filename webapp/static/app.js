/* ===== 属性下拉统一数据源：名称、顺序、文案只在这里维护，其他页面只做使用 ===== */
const ATTR_TEXT = { skip: "跳过特征", all: "全部", keep: "不修改", none: "—" };
const ATTR_DATA = {
  h: { label: "跟高", names: ["低跟", "中跟", "高跟", "恨天高"], wood: "木履" },
  t: { label: "透明", names: ["非透明", "透明"] },
  b: { label: "鞋型", names: ["一字带", "全包", "半包"] },
  fish: { label: "鱼嘴", options: [["1", "鱼嘴"], ["0", "非鱼嘴"]] },
};

// 兼容旧代码的“首项为空”名称数组，全部由上面的统一数据源派生
const H_OPTS = ["", ...ATTR_DATA.h.names, ATTR_DATA.h.wood];
const T_OPTS = ["", ...ATTR_DATA.t.names];
const C_BASE_OPTS = [...ATTR_DATA.b.names];
const C_FISH_OPTS = ATTR_DATA.fish.options.map((o) => o[1]);

// 统一构建属性下拉：
// numeric=true → option.value 使用属性索引（样本管理接口用 -1/0/1/2…）
// numeric=false → option.value 直接使用名称（工作台卡片 / 画框编辑器）
function fillAttrSelect(sel, field, emptyText = ATTR_TEXT.none, opts = {}) {
  if (!sel) return;
  const { skip = false, wood = false, numeric = false } = opts;
  sel.innerHTML = "";
  const add = (value, text) => {
    const op = document.createElement("option");
    op.value = value;
    op.textContent = text;
    sel.appendChild(op);
  };
  add("", emptyText);
  if (skip) add("-1", ATTR_TEXT.skip);
  const d = ATTR_DATA[field];
  if (d.options) {
    for (const [v, t] of d.options) add(v, t);
  } else {
    d.names.forEach((n, i) => add(numeric ? String(i) : n, n));
  }
  if (field === "h" && wood) add(d.wood, d.wood);
}

/* ===== 框数量筛选统一数据源与匹配逻辑：打标台与样本管理共用 ===== */
const BOX_FILTER_CFG = {
  pos: { prefix: "正", noneText: "无正框", anyText: "包含正框", plusAt: 3 },
  neg: { prefix: "负", noneText: "无负框", anyText: "包含负框", plusAt: 2 },
};

function fillBoxCountSelect(sel, kind, opts = {}) {
  if (!sel) return;
  const cfg = BOX_FILTER_CFG[kind] || BOX_FILTER_CFG.pos;
  const cur = sel.value;
  const hasMax = opts.max !== undefined && opts.max !== null;
  const curNum = /^\d+$/.test(cur) ? Number(cur) : 0;
  const top = hasMax ? Math.max(0, Number(opts.max) || 0, curNum) : 0;
  const plusVal = cfg.plusAt + "+";
  sel.dataset.boxKind = kind;
  sel.innerHTML = "";
  const add = (value, text) => {
    const op = document.createElement("option");
    op.value = value;
    op.textContent = text;
    sel.appendChild(op);
  };
  add("", ATTR_TEXT.all);
  add("any", cfg.anyText);
  add("0", cfg.noneText);
  if (hasMax) {
    for (let i = 1; i <= top; i++) add(String(i), cfg.prefix + i);
    if (top >= cfg.plusAt || cur === plusVal) add(plusVal, cfg.prefix + plusVal);
  } else {
    for (let i = 1; i < cfg.plusAt; i++) add(String(i), cfg.prefix + i);
    add(plusVal, cfg.prefix + plusVal);
  }
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
}

function matchBoxCountFilter(count, spec) {
  const v = String(spec || "").trim();
  if (!v) return true;
  const n = Number(count) || 0;
  if (v === "any") return n >= 1;
  if (v.endsWith("+")) {
    const min = Number(v.slice(0, -1));
    return Number.isFinite(min) ? n >= min : true;
  }
  const exact = Number(v);
  return Number.isFinite(exact) ? n === exact : true;
}

function tagsToC(tags) {
  // 历史记录里的鞋型可能是 “一字带+鱼嘴” 这种组合串，先拆开再匹配
  const arr = (tags || []).slice(2)
    .flatMap((x) => String(x || "").split("+"))
    .filter(Boolean)
    .map((x) => (x === "半包(中间镂空)" ? "半包" : x));
  return C_BASE_OPTS.find((b) => arr.includes(b)) || "";
}

// 鱼嘴三态：1=鱼嘴，0=非鱼嘴（一字带视为明确非鱼嘴），-1=未知/遮挡
function tagsToFish(tags) {
  const arr = (tags || []).slice(2)
    .flatMap((x) => String(x || "").split("+"))
    .filter(Boolean)
    .map((x) => (x === "半包(中间镂空)" ? "半包" : x));
  if (arr.includes("鱼嘴")) return 1;
  if (arr.includes("非鱼嘴")) return 0;
  return arr.includes("一字带") ? 0 : -1;
}

/* ---------- 统一深色确认弹框（替代浏览器原生 confirm） ---------- */
let _ehConfirmQueue = Promise.resolve();

window.ehConfirm = function ehConfirm(message, opts = {}) {
  const run = () => new Promise((resolve) => {
    const modal = document.getElementById("confirmModal");
    if (!modal) {
      resolve(window.confirm(String(message || "")));
      return;
    }
    const panel = document.getElementById("confirmPanel");
    const icon = document.getElementById("confirmIcon");
    const titleEl = document.getElementById("confirmTitle");
    const subEl = document.getElementById("confirmSub");
    const bodyEl = document.getElementById("confirmBody");
    const cancelBtn = document.getElementById("confirmCancel");
    const okBtn = document.getElementById("confirmOk");
    const bg = document.getElementById("confirmBg");

    const tone = opts.tone || "info"; // info | retrain | warn | danger
    const iconMap = { info: "?", retrain: "↻", warn: "!", danger: "×" };
    panel.className = `settings-panel confirm-panel tone-${tone}`;
    icon.className = `confirm-icon ${tone}`;
    icon.textContent = opts.icon || iconMap[tone] || "?";
    titleEl.textContent = opts.title || "确认操作";
    if (opts.sub) {
      subEl.textContent = opts.sub;
      subEl.hidden = false;
    } else {
      subEl.textContent = "";
      subEl.hidden = true;
    }
    cancelBtn.textContent = opts.cancelText || "取消";
    okBtn.textContent = opts.okText || "确定";
    okBtn.className = "btn " + (
      tone === "danger" ? "red"
        : tone === "retrain" ? "retrain-ok"
          : tone === "warn" ? "warn-ok"
            : "primary"
    );

    bodyEl.innerHTML = "";
    const lines = String(message || "").split("\n").map((l) => l.trim()).filter(Boolean);
    const kvItems = [];
    const plainTop = [];
    const plainBottom = [];
    let seenKv = false;
    for (const line of lines) {
      const m = /^([^：\s]{1,8})：(.+)$/.exec(line);
      if (m) {
        seenKv = true;
        kvItems.push([m[1], m[2]]);
      } else if (!seenKv) {
        plainTop.push(line);
      } else {
        plainBottom.push(line);
      }
    }
    plainTop.forEach((line, idx) => {
      const div = document.createElement("div");
      div.className = idx === 0 && kvItems.length ? "confirm-lead" : "confirm-line";
      div.textContent = line;
      bodyEl.appendChild(div);
    });
    if (kvItems.length) {
      const list = document.createElement("div");
      list.className = "confirm-kv-list";
      for (const [k, v] of kvItems) {
        const row = document.createElement("div");
        row.className = "confirm-kv";
        const ke = document.createElement("span");
        ke.className = "confirm-kv-k";
        ke.textContent = k;
        const ve = document.createElement("span");
        ve.className = "confirm-kv-v";
        ve.textContent = v;
        row.append(ke, ve);
        list.appendChild(row);
      }
      bodyEl.appendChild(list);
    }
    for (const line of plainBottom) {
      const div = document.createElement("div");
      div.className = (line.includes("暂停") || line.includes("丢失") || line.includes("删除") || line.includes("占用"))
        ? "confirm-note"
        : "confirm-line";
      div.textContent = line;
      bodyEl.appendChild(div);
    }

    let done = false;
    const finish = (val) => {
      if (done) return;
      done = true;
      modal.hidden = true;
      okBtn.removeEventListener("click", onOk);
      cancelBtn.removeEventListener("click", onCancel);
      bg.removeEventListener("click", onCancel);
      document.removeEventListener("keydown", onKey, true);
      resolve(val);
    };
    const onOk = () => finish(true);
    const onCancel = () => finish(false);
    const onKey = (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        finish(false);
      } else if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        e.stopPropagation();
        finish(true);
      }
    };
    okBtn.addEventListener("click", onOk);
    cancelBtn.addEventListener("click", onCancel);
    bg.addEventListener("click", onCancel);
    document.addEventListener("keydown", onKey, true);

    modal.hidden = false;
    setTimeout(() => { try { okBtn.focus(); } catch (_) {} }, 0);
  });

  const next = _ehConfirmQueue.then(run, run);
  _ehConfirmQueue = next.then(() => {}, () => {});
  return next;
};

const state = {
  cards: new Map(), selected: new Set(), busy: false, training: false,
  jobId: null, jobSeq: 0, timer: null, offset: 0, shownWarns: 0, modalId: null,
  reprocId: null, reprocSeq: 0, reprocTimer: null, reprocHid: null, reprocProtected: 0,
  clearing: false,
  counts: { pos: 0, skip: 0, unc: 0 },
  rate: 0, rateAt: 0, rateProcessed: 0,
  movedPos: 0, movedNeg: 0, lastBatch: [],
  filter: "",
  searchMatches: null,
  flat: false,
  tagFilter: { q: "", h: "", t: "", b: "", g: false, fish: "", hard: false, det: false, boxes: "", negBoxes: "" },
  folders: [], folderPath: "",
  stoppedJob: null,
};

const $ = (id) => document.getElementById(id);

const CARD_SCALE_KEY = "eh_card_scale";
const CARD_SCALE_MIN = 25;
const CARD_SCALE_MAX = 250;
const CARD_SCALE_DEFAULT = 100;

let cardScale = CARD_SCALE_DEFAULT;
let settingsScaleBackup = null;

function clampCardScale(v) {
  const n = Math.round(Number(v) / 5) * 5;
  if (!Number.isFinite(n)) return CARD_SCALE_DEFAULT;
  return Math.min(CARD_SCALE_MAX, Math.max(CARD_SCALE_MIN, n));
}

function applyCardScale(scale, persist = false) {
  cardScale = clampCardScale(scale);
  document.documentElement.style.setProperty("--card-scale", String(cardScale / 100));
  $("setCardScale").value = String(cardScale);
  $("setCardScaleVal").textContent = cardScale + "%";
  if (persist) {
    try { localStorage.setItem(CARD_SCALE_KEY, String(cardScale)); } catch (e) {}
  }
}

function loadCardScale() {
  let v = CARD_SCALE_DEFAULT;
  try {
    const raw = localStorage.getItem(CARD_SCALE_KEY);
    if (raw !== null) v = raw;
  } catch (e) {}
  applyCardScale(v);
}

function toast(msg, isErr = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast" + (isErr ? " err" : "");
  t.hidden = false;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { t.hidden = true; }, isErr ? 5200 : 3000);
}

function overlay(show, text = "识别中，请稍候…") {
  $("overlayText").textContent = text;
  $("overlay").hidden = !show;
}

const zoom = { s: 1, tx: 0, ty: 0, baseW: 0, baseH: 0, drag: false, lx: 0, ly: 0 };

function applyZoom() {
  const img = $("modalImg");
  img.style.transform = `translate(${zoom.tx}px, ${zoom.ty}px) scale(${zoom.s})`;
  img.style.cursor = zoom.s > 1 ? (zoom.drag ? "grabbing" : "grab") : "zoom-in";
}

function clampPan() {
  const vw = window.innerWidth, vh = window.innerHeight;
  const mx = Math.max(0, (zoom.baseW * zoom.s - vw) / 2);
  const my = Math.max(0, (zoom.baseH * zoom.s - vh) / 2);
  zoom.tx = Math.min(mx, Math.max(-mx, zoom.tx));
  zoom.ty = Math.min(my, Math.max(-my, zoom.ty));
}

function resetZoom() {
  zoom.s = 1; zoom.tx = 0; zoom.ty = 0; zoom.drag = false;
  applyZoom();
}

function initModalZoom() {
  const modal = $("modal");
  const img = $("modalImg");
  img.addEventListener("load", () => {
    zoom.baseW = img.clientWidth;
    zoom.baseH = img.clientHeight;
    resetZoom();
  });
  modal.addEventListener("wheel", (e) => {
    if (modal.hidden) return;
    e.preventDefault();
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : 1);
    const old = zoom.s;
    const next = Math.min(8, Math.max(1, old * Math.exp(-delta * 0.0016)));
    if (Math.abs(next - old) < 0.0001) return;
    const cx = window.innerWidth / 2, cy = window.innerHeight / 2;
    const px = (e.clientX - cx - zoom.tx) / old;
    const py = (e.clientY - cy - zoom.ty) / old;
    zoom.s = next;
    zoom.tx = e.clientX - cx - px * next;
    zoom.ty = e.clientY - cy - py * next;
    if (next <= 1.0001) { zoom.tx = 0; zoom.ty = 0; }
    clampPan();
    applyZoom();
  }, { passive: false });
  img.addEventListener("pointerdown", (e) => {
    if (zoom.s <= 1 || e.button !== 0) return;
    zoom.drag = true;
    zoom.lx = e.clientX; zoom.ly = e.clientY;
    try { img.setPointerCapture(e.pointerId); } catch (err) {}
    applyZoom();
    e.preventDefault();
  });
  img.addEventListener("pointermove", (e) => {
    if (!zoom.drag) return;
    zoom.tx += e.clientX - zoom.lx;
    zoom.ty += e.clientY - zoom.ly;
    zoom.lx = e.clientX; zoom.ly = e.clientY;
    clampPan();
    applyZoom();
  });
  const endDrag = () => {
    if (!zoom.drag) return;
    zoom.drag = false;
    applyZoom();
  };
  img.addEventListener("pointerup", endDrag);
  img.addEventListener("pointercancel", endDrag);
  img.addEventListener("dblclick", resetZoom);
  img.addEventListener("dragstart", (e) => e.preventDefault());
}

window.openImageModal = function (src, opts = {}) {
  resetZoom();
  state.modalId = opts.modalId !== undefined ? opts.modalId : null;
  const splitBtn = $("modalSplitBtn");
  if (splitBtn) splitBtn.hidden = !opts.showSplit;
  $("modalImg").src = src || "";
  $("modal").hidden = false;
};

window.closeImageModal = function () {
  $("modal").hidden = true;
  resetZoom();
};

function progressStart(text) {
  $("progress").hidden = false;
  const fill = $("progressFill");
  fill.classList.remove("indeterminate");
  fill.style.width = "0%";
  $("progressText").textContent = text || "准备中…";
  state.rate = 0;
  state.rateAt = performance.now();
  state.rateProcessed = 0;
}

function formatEta(sec) {
  if (sec < 60) return `${sec} 秒`;
  const m = Math.floor(sec / 60), s = sec % 60;
  return s ? `${m} 分 ${s} 秒` : `${m} 分`;
}

function progressUpdate(d) {
  const fill = $("progressFill");
  if (d.phase === "collecting") {
    fill.classList.add("indeterminate");
    fill.style.width = "100%";
    $("progressText").textContent = `正在收集文件… 已找到 ${d.found || 0} 张`;
    $("statusText").textContent = "正在收集文件…";
    return;
  }
  fill.classList.remove("indeterminate");
  const pct = d.total ? Math.min(100, (d.processed / d.total) * 100) : 100;
  fill.style.width = `${pct.toFixed(1)}%`;
  const now = performance.now();
  if (d.processed > state.rateProcessed) {
    const dt = Math.max(0.001, (now - state.rateAt) / 1000);
    const inst = (d.processed - state.rateProcessed) / dt;
    state.rate = state.rate ? state.rate * 0.6 + inst * 0.4 : inst;
    state.rateProcessed = d.processed;
    state.rateAt = now;
  }
  let extra = "";
  if (state.rate > 0 && d.processed < d.total) {
    extra = ` · 约剩 ${formatEta(Math.max(1, Math.round((d.total - d.processed) / state.rate)))}`;
  }
  const pctStr = d.total >= 100 ? pct.toFixed(1) : pct.toFixed(0);
  $("progressText").textContent = `识别进度 ${d.processed} / ${d.total}（${pctStr}%）${extra}`;
  $("statusText").textContent = `识别中… ${d.processed}/${d.total}`;
}

function setBusy(b) {
  state.busy = b;
  const lock = b || state.training;
  for (const id of ["scanBtn", "pickBtn"]) $(id).disabled = lock;
  $("fileInput").disabled = lock;
  const stop = $("stopBtn");
  if (stop) stop.hidden = !b;
}

async function forceStop() {
  const jid = state.jobId || state.reprocId;
  if (!jid) { toast("当前没有正在进行的识别", true); return; }
  if (!(await window.ehConfirm("强制停止当前识别？已识别出的结果会保留，可随时恢复。", {
    title: "强制停止识别", tone: "danger", okText: "强制停止",
  }))) return;
  const isReprocess = !!state.reprocId && state.reprocId === jid;
  const btn = $("stopBtn");
  btn.disabled = true;
  try {
    const d = await api(`/api/job/${jid}/stop`, { method: "POST" });
    if (!d.ok) { toast(d.error || "停止失败", true); return; }
    if (d.status !== "stopping") { toast("识别任务已结束"); return; }
  } catch (e) {
    toast("停止失败：" + e.message, true);
    return;
  } finally {
    btn.disabled = false;
  }
  stopPolling();
  stopReprocess();
  clearTimeout(state.reprocTimer);
  state.reprocTimer = null;
  state.jobId = null;
  state.reprocId = null;
  state.reprocHid = null;
  state.busy = false;
  setBusy(false);
  $("progressFill").classList.remove("indeterminate");
  $("progressFill").style.width = "0%";
  $("progress").hidden = true;
  $("statusText").textContent = "已请求停止识别";
  if (isReprocess) {
    state.stoppedJob = null;
    $("resumeBtn").hidden = true;
  } else {
    state.stoppedJob = jid;
    $("resumeBtn").hidden = false;
  }
  toast(isReprocess ? "已请求停止识别" : "已请求停止，可点击「恢复识别」继续");
}

async function resumeJob() {
  const jid = state.stoppedJob;
  if (!jid) return;
  if (state.busy) { toast("正在识别中，请稍候…", true); return; }
  const btn = $("resumeBtn");
  btn.disabled = true;
  try {
    const d = await api(`/api/job/${jid}/resume`, { method: "POST" });
    if (!d.ok) { toast(d.error || "恢复失败", true); return; }
  } catch (e) {
    toast("恢复失败：" + e.message, true);
    return;
  } finally {
    btn.disabled = false;
  }
  state.stoppedJob = null;
  btn.hidden = true;
  const seq = ++state.jobSeq;
  state.jobId = jid;
  state.busy = true;
  setBusy(true);
  $("progress").hidden = false;
  progressStart("恢复识别…");
  $("statusText").textContent = "恢复识别中…";
  pollJob(jid, seq);
}

/* ===== 单用户 Web 登录鉴权：全局 401 拦截 + 首次初始化 / 登录 / 改密 ===== */
const authState = { authenticated: false, needsSetup: false, username: "admin", testMode: false, booted: false };

const _origFetch = window.fetch.bind(window);
window.fetch = async function (input, init) {
  const res = await _origFetch(input, init);
  try {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    if (res.status === 401 && url.includes("/api/") && !url.includes("/api/auth/") && !url.includes("/api/pm/")) {
      let needsSetup = authState.needsSetup;
      try {
        const cloned = await res.clone().json();
        if (typeof cloned.needs_setup === "boolean") needsSetup = cloned.needs_setup;
      } catch (_) {}
      authState.authenticated = false;
      authState.needsSetup = needsSetup;
      const ov = $("authOverlay");
      if (!ov || ov.hidden) {
        showAuthOverlay(needsSetup ? "setup" : "login");
      }
    }
  } catch (_) {}
  return res;
};

function setAuthError(msg) {
  const elErr = $("authErr");
  if (!elErr) return;
  if (msg) {
    elErr.textContent = msg;
    elErr.hidden = false;
  } else {
    elErr.textContent = "";
    elErr.hidden = true;
  }
}

const AUTH_PASSWORD_MIN = 8;

function showAuthOverlay(mode = "login", prefillUser = null) {
  const ov = $("authOverlay");
  if (!ov) return;
  const isSetup = mode === "setup";
  authState.needsSetup = isSetup;
  $("authTitle").textContent = isSetup ? "首次访问 · 设置管理员密码" : "管理员登录";
  $("authSub").textContent = isSetup
    ? "首次进入请设置登录账号与密码（默认账号 admin，后续可在设置页修改）"
    : "单用户模式，请输入账号与密码继续";
  $("authConfirmWrap").hidden = !isSetup;
  $("authPass").autocomplete = isSetup ? "new-password" : "current-password";
  $("authPass").placeholder = isSetup ? `请设置密码（至少 ${AUTH_PASSWORD_MIN} 位）` : "请输入密码";
  $("authSubmit").textContent = isSetup ? "设置密码并进入" : "登录";
  const uInput = $("authUser");
  if (prefillUser !== null) {
    uInput.value = prefillUser;
  } else if (isSetup && !uInput.value.trim()) {
    uInput.value = "admin";
  }
  $("authPass").value = "";
  $("authConfirm").value = "";
  setAuthError("");
  ov.hidden = false;
  document.body.classList.add("auth-locked");
  const btn = $("logoutBtn");
  if (btn) btn.hidden = true;
  setTimeout(() => {
    if (uInput.value.trim()) $("authPass").focus();
    else uInput.focus();
  }, 30);
}

function hideAuthOverlay() {
  const ov = $("authOverlay");
  if (ov) ov.hidden = true;
  document.body.classList.remove("auth-locked");
  const btn = $("logoutBtn");
  if (btn) {
    btn.hidden = Boolean(authState.testMode);
    btn.title = `当前账号：${authState.username || "admin"}（点击退出登录）`;
  }
}

async function onAuthReady() {
  hideAuthOverlay();
  if (!authState.booted) {
    authState.booted = true;
    loadReasons();
  }
  try {
    const s = await api("/api/status");
    if (typeof refreshModelInfo === "function") refreshModelInfo();
    else $("modelInfo").textContent = `模型：${s.model} · ${String(s.device).toUpperCase()}`;
    fillRoots(s);
  } catch (e) {
    $("modelInfo").textContent = "模型状态未知";
  }
  if (window.location.pathname === "/samples" && typeof window.openSamplesPage === "function") {
    window.openSamplesPage(true);
  } else if (window.location.pathname === "/logs" && typeof window.openLogsPage === "function") {
    window.openLogsPage(true);
  }
}

async function checkAuthOnBoot() {
  try {
    const r = await _origFetch("/api/auth/status");
    const d = await r.json();
    authState.authenticated = Boolean(d.authenticated);
    authState.needsSetup = Boolean(d.needs_setup);
    authState.username = d.username || "";
    authState.testMode = Boolean(d.test_mode);
    if (authState.authenticated) {
      await onAuthReady();
    } else {
      showAuthOverlay(authState.needsSetup ? "setup" : "login", authState.username);
    }
  } catch (e) {
    showAuthOverlay("login", "admin");
    setAuthError("无法连接服务，请确认 Web 端已启动");
  }
}

async function submitAuthForm(ev) {
  ev.preventDefault();
  const isSetup = authState.needsSetup;
  const username = ($("authUser").value || "").trim();
  const password = $("authPass").value || "";
  const confirm = $("authConfirm").value || "";
  if (!username) { setAuthError("请输入账号"); $("authUser").focus(); return; }
  if (isSetup && [...password].length < AUTH_PASSWORD_MIN) {
    setAuthError(`密码至少需要 ${AUTH_PASSWORD_MIN} 位`);
    $("authPass").focus();
    return;
  }
  if (!isSetup && !password) { setAuthError("请输入密码"); $("authPass").focus(); return; }
  if (isSetup && password !== confirm) { setAuthError("两次输入的密码不一致"); $("authConfirm").focus(); return; }
  const btn = $("authSubmit");
  btn.disabled = true;
  setAuthError("");
  try {
    const endpoint = isSetup ? "/api/auth/setup" : "/api/auth/login";
    const payload = isSetup
      ? { username, password, confirm_password: confirm }
      : { username, password };
    const r = await _origFetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let d = {};
    try { d = await r.json(); } catch (_) {}
    if (!r.ok || !d.ok) {
      setAuthError(d.detail || d.error || `操作失败（HTTP ${r.status}）`);
      return;
    }
    authState.authenticated = true;
    authState.needsSetup = false;
    authState.username = d.username || username;
    toast(isSetup ? "管理员密码已设置，欢迎使用" : "登录成功");
    await onAuthReady();
  } catch (e) {
    setAuthError("请求失败：" + e.message);
  } finally {
    btn.disabled = false;
  }
}

async function doLogout() {
  try {
    const response = await _origFetch("/api/auth/logout", { method: "POST" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
  } catch (_) {
    toast("退出登录失败，请重试", true);
    return;
  }
  authState.authenticated = false;
  closeSettings();
  if ($("historyModal")) $("historyModal").hidden = true;
  showAuthOverlay("login", authState.username === "admin" ? "admin" : "");
  toast("已退出登录");
}

async function saveAuthCredentials() {
  const newUser = ($("setAuthUser").value || "").trim();
  const curPwd = $("setAuthCurPwd").value || "";
  const newPwd = $("setAuthNewPwd").value || "";
  const confirmPwd = $("setAuthConfirmPwd").value || "";
  if (!curPwd) { toast("请先输入当前密码", true); $("setAuthCurPwd").focus(); return; }
  if (!newUser) { toast("登录账号不能为空", true); $("setAuthUser").focus(); return; }
  if (newPwd && [...newPwd].length < AUTH_PASSWORD_MIN) {
    toast(`新密码至少需要 ${AUTH_PASSWORD_MIN} 位`, true);
    $("setAuthNewPwd").focus();
    return;
  }
  if (newPwd && newPwd !== confirmPwd) { toast("两次输入的新密码不一致", true); $("setAuthConfirmPwd").focus(); return; }
  const btn = $("saveAuthBtn");
  btn.disabled = true;
  try {
    const d = await api("/api/auth/credentials", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        current_password: curPwd,
        new_username: newUser,
        new_password: newPwd,
        confirm_password: confirmPwd,
      }),
    });
    if (!d.ok) { toast(d.error || "更新失败", true); return; }
    authState.username = d.username || newUser;
    $("setAuthUser").value = authState.username;
    $("setAuthCurPwd").value = "";
    $("setAuthNewPwd").value = "";
    $("setAuthConfirmPwd").value = "";
    if ($("logoutBtn")) $("logoutBtn").title = `当前账号：${authState.username}（点击退出登录）`;
    const what = d.username_changed && d.password_changed ? "账号与密码"
      : (d.username_changed ? "账号" : "密码");
    toast(`登录${what}已更新`);
  } catch (e) {
    toast(e.message, true);
  } finally {
    btn.disabled = false;
  }
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  let data = {};
  try { data = await res.json(); } catch (e) { data = { ok: false, error: "返回解析失败" }; }
  if (!res.ok) throw new Error(data.error || data.detail || `HTTP ${res.status}`);
  return data;
}

function el(tag, cls = "", text = "") {
  const d = document.createElement(tag);
  if (cls) d.className = cls;
  if (text) d.textContent = text;
  return d;
}

function mkSelect(opts, val) {
  const s = document.createElement("select");
  for (const o of opts) {
    const op = document.createElement("option");
    op.value = o;
    op.textContent = o === "" ? ATTR_TEXT.none : o;
    s.appendChild(op);
  }
  s.value = opts.includes(val) ? val : "";
  return s;
}

function isUncertainSkip(x) {
  // 属性置信度不足被跳过（区别于真正的无鞋/低跟/读取失败）
  if (!x || !x.skip || !x.uncertain) return false;
  if (x.error || x.status === "读取失败") return false;
  if (x.status === "无法准确识别") return true;
  // 兼容旧历史：结果没有 status，但已跑过属性模型（有 base_prob）
  return Number(x.base_prob) >= 0;
}

function countBucket(x) {
  if (isUncertainSkip(x)) return "unc";
  if (x && x.skip) return "skip";
  if (x && x.uncertain) return "unc";
  return "pos";
}

function badgeFor(r) {
  if (r.split_ignored) return ["已拆分/忽略", "ignored"];
  if (isUncertainSkip(r)) return ["无法准确识别", "unc"];
  if (r.skip) return [r.skip_reason || "无鞋", "skip"];
  if (r.uncertain) return ["无法准确识别", "unc"];
  if (r.bag_aligned) return [`同组对齐·${r.bag_heel_height || ""}`, "bag"];
  if (r.g) return ["木履", "ok"];
  return [r.folder || "待确认", "ok"];
}

function applySplitIgnored(st, adjustCounts = true) {
  if (!st) return;
  if (!st.splitIgnored && adjustCounts) {
    const d = st.data;
    const b = countBucket(d);
    state.counts[b] = Math.max(0, state.counts[b] - 1);
    state.counts.skip += 1;
    updateCounts();
  }
  st.splitIgnored = true;
  st.data.split_ignored = true;
  st.data.skip = true;
  st.data.uncertain = false;
  st.data.tags = [];
  st.data.boxes = [];
  st.boxes = [];
  st.origBoxes = [];
  drawThumbBoxes(st);
  st.chk.checked = false;
  st.chk.disabled = true;
  st.el.classList.remove("selected");
  st.el.classList.add("ignored");
  st.hSel.disabled = true;
  st.tSel.disabled = true;
  st.cDisabled(true);
  st.posBtn.disabled = true;
  st.posBtn.hidden = true;
  st.splitBtn.hidden = true;
  st.undoBtn.hidden = true;
  st.splitUndoBtn.hidden = !st.data.split_undo;
  const badge = st.el.querySelector(".badge");
  if (badge) {
    badge.textContent = "已拆分/忽略";
    badge.className = "badge ignored";
    badge.title = "已拆分/忽略";
  }
  const dest = st.el.querySelector(".dest");
  if (dest) { dest.style.display = "none"; dest.textContent = ""; }
  state.selected.delete(st.data.id);
  updateBulk();
}

function markSplitIgnored(id) {
  const st = state.cards.get(id);
  if (st) applySplitIgnored(st);
}

function removeCard(id) {
  const st = state.cards.get(id);
  if (!st) return;
  if (st.draftTimer) clearTimeout(st.draftTimer);
  if (st.resizeObs) st.resizeObs.disconnect();
  const d = st.data;
  if (!st.moved) {
    const b = countBucket(d);
    state.counts[b] = Math.max(0, state.counts[b] - 1);
  }
  state.selected.delete(id);
  st.el.remove();
  state.cards.delete(id);
  state.searchMatches?.delete(id);
  renumberCards();
  updateCounts();
  scheduleFolderRefresh();
  applyFilterVisibility();
  updateBulk();
}

function replaceCard(id, data) {
  const st = state.cards.get(id);
  if (!st) return;
  const oldEl = st.el;
  if (st.draftTimer) clearTimeout(st.draftTimer);
  if (st.resizeObs) st.resizeObs.disconnect();
  if (!st.moved) {
    const oldBucket = st.splitIgnored ? "skip" : countBucket(st.data);
    state.counts[oldBucket] = Math.max(0, state.counts[oldBucket] - 1);
  }
  const idx = [...$("grid").children].indexOf(oldEl);
  const card = createCard(data, idx + 1);
  oldEl.replaceWith(card);
  state.counts[countBucket(data)] += 1;
  applyFilterVisibility();
  renumberCards();
  updateCounts();
  renderFolderView();
  updateBulk();
}

async function undoSplit(id) {
  if (state.busy) { toast("识别完成后才能操作", true); return; }
  const st = state.cards.get(id);
  if (!st || !st.splitIgnored) return;
  const go = await window.ehConfirm(
    "撤回拆分将删除本次拆出的子图，并恢复原图的识别结果。继续？", {
      title: "撤回拆分", tone: "warn", okText: "确认撤回",
    });
  if (!go) return;
  state.busy = true;
  setBusy(true);
  overlay(true, "正在撤回拆分…");
  try {
    const d = await api("/api/person/undo_split", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    if (!d.ok) { toast(d.error || "撤回失败", true); return; }
    for (const cid of d.removed || []) removeCard(cid);
    const prev = d.original || {};
    const status = prev.status === "已拆分/忽略" ? "" : (prev.status || "");
    const skipReason = prev.skip_reason === "已拆分/忽略" ? "" : (prev.skip_reason || "");
    const data = Object.assign({}, st.data, prev, {
      id, name: st.data.name, group: st.data.group,
      tags: prev.tags || [],
      orig_tags: prev.tags || [],
      boxes: prev.boxes || [], orig_boxes: prev.boxes || [],
      skip: Boolean(prev.skip),
      status,
      skip_reason: skipReason,
      split_ignored: false, split_undo: false,
      moved: false, action: null, dest: "",
    });
    replaceCard(id, data);
    syncHistory(300);
    toast(`已撤回拆分，删除 ${(d.removed || []).length} 张子图` +
      (d.re_recognized ? "，并已重新识别原图" : ""));
  } catch (e) {
    toast(e.message, true);
  } finally {
    overlay(false);
    state.busy = false;
    setBusy(false);
  }
}

async function splitPerson(id, from = "card") {
  if (state.busy) { toast("识别完成后才能操作", true); return; }
  const st = state.cards.get(id);
  if (!st) return;
  if (st.moved) { toast("该图已归档，不能拆分", true); return; }
  if (st.splitIgnored || st.data.split_ignored) {
    toast("该图已拆分并忽略", true);
    return;
  }
  // 前置无鞋过滤：首次识别 0 框时不浪费算力，手动确认后才强制拆分
  const firstBoxes = st.data.boxes || [];
  let force = false;
  if (st.data.skip || !firstBoxes.length) {
    const go = await window.ehConfirm(
      "当前首次识别为「无鞋 / 0 检测框」。\n" +
      "继续拆分将额外运行人体与 Pose 推理，是否强制拆分？", {
        title: "强制拆分确认", tone: "warn", okText: "强制拆分",
      });
    if (!go) {
      toast("未检测到鞋履，跳过拆分");
      return;
    }
    force = true;
  }
  state.busy = true;
  setBusy(true);
  overlay(true, "正在检测人物并拆分…");
  try {
    const d = await api("/api/person/split", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, force }),
    });
    if (!d.ok) { toast(d.error || "拆分失败", true); return; }
    st.data.split_undo = true;
    insertItemsAfter(id, d.items || []);
    markSplitIgnored(id);
    syncHistory(300);
    toast(d.message || "拆分完成，可在原图点「撤回拆分」");
    if (from === "viewer") { $("modal").hidden = true; resetZoom(); }
  } catch (e) {
    toast(e.message, true);
  } finally {
    overlay(false);
    state.busy = false;
    setBusy(false);
  }
}

function createCard(r, idx) {
  const card = el("div", "card");
  card.dataset.id = r.id;

  const head = el("div", "card-head");
  const chk = document.createElement("input");
  chk.type = "checkbox";
  chk.className = "sel";
  const idxEl = el("span", "idx", String(idx));
  const grow = el("span", "grow");
  const [bText, bCls] = badgeFor(r);
  const badge = el("span", "badge " + bCls, bText);
  badge.title = bText;
  head.append(chk, idxEl, grow, badge);
  head.addEventListener("click", (e) => {
    if (chk.disabled || e.target === chk) return;
    chk.checked = !chk.checked;
    chk.dispatchEvent(new Event("change"));
  });

  const tw = el("div", "thumb-wrap");
  const img = document.createElement("img");
  img.loading = "lazy";
  img.src = `/api/thumb/${r.id}`;
  img.alt = r.name;
  img.onerror = () => { img.style.opacity = ".2"; };
  const boxCanvas = el("canvas", "thumb-boxes");
  const countWrap = el("div", "box-counts");
  const countTag = el("div", "box-count zero", "正0");
  const negCountTag = el("div", "box-count neg");
  negCountTag.hidden = true;
  countWrap.append(countTag, negCountTag);
  const drawBtn = el("button", "draw-btn", "画框");
  drawBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    openBoxEditor(r.id);
  });
  tw.append(img, boxCanvas, countWrap, drawBtn);
  let clickTimer = null;
  tw.addEventListener("click", () => {
    clearTimeout(clickTimer);
    clickTimer = setTimeout(() => {
      window.openImageModal(`/api/thumb/${r.id}?size=960`, { modalId: r.id, showSplit: true });
    }, 220);
  });
  tw.addEventListener("dblclick", (e) => {
    e.preventDefault();
    e.stopPropagation();
    clearTimeout(clickTimer);
    openBoxEditor(r.id);
  });

  const body = el("div", "card-body");
  if (r.group) {
    const groupEl = el("div", "group", r.group);
    groupEl.title = r.group;
    body.appendChild(groupEl);
  }
  const nameRow = el("div", "name-row");
  const name = el("div", "name", r.name);
  name.title = r.name;
  const copyNameBtn = el("button", "copy-name-btn", "复制");
  copyNameBtn.title = "复制文件名";
  copyNameBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    copyToClipboard(r.name, "文件名已复制");
  });
  nameRow.append(name, copyNameBtn);

  const origTags = r.orig_tags || r.tags || [];
  let h0 = r.h !== undefined ? r.h : (origTags[0] || "");
  let t0 = r.t !== undefined ? r.t : (origTags[1] || "");
  let c0 = r.c !== undefined ? r.c : tagsToC(origTags);
  let f0 = r.fish !== undefined && r.fish !== null ? Number(r.fish) : tagsToFish(origTags);
  if (f0 === -1 && String(c0 || "").includes("鱼嘴")) {
    f0 = String(c0).includes("一字带") ? 0 : 1;
  }
  if (r.g || h0 === "木履") { h0 = "木履"; t0 = ""; c0 = ""; f0 = -1; }

  const hSel = mkSelect(H_OPTS, h0);
  const tSel = mkSelect(T_OPTS, t0);
  const cBoxes = {};
  const cWrap = el("div", "c-checks");
  for (const o of C_BASE_OPTS) {
    const lab = el("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = o;
    lab.append(cb, document.createTextNode(o));
    cWrap.appendChild(lab);
    cBoxes[o] = cb;
    cb.addEventListener("change", () => {
      if (cb.checked) {
        for (const b of C_BASE_OPTS) if (b !== o) cBoxes[b].checked = false;
        // 一字带与鱼嘴互斥：自动联动选中非鱼嘴
        if (o === "一字带") setFish(0);
      }
      syncHistory();
      scheduleDraft(st);
    });
  }
  const fBoxes = {};
  const fWrap = el("div", "c-checks fish-checks");
  for (const o of C_FISH_OPTS) {
    const lab = el("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = o;
    lab.append(cb, document.createTextNode(o));
    fWrap.appendChild(lab);
    fBoxes[o] = cb;
  }
  const getFish = () => fBoxes["鱼嘴"].checked ? 1
    : (fBoxes["非鱼嘴"].checked ? 0 : -1);
  const setFish = (v) => {
    const n = Number(v);
    fBoxes["鱼嘴"].checked = n === 1;
    fBoxes["非鱼嘴"].checked = n === 0;
  };
  fBoxes["鱼嘴"].addEventListener("change", () => {
    if (fBoxes["鱼嘴"].checked) {
      fBoxes["非鱼嘴"].checked = false;
      // 鱼嘴与一字带互斥：勾选鱼嘴时取消一字带
      if (cBoxes["一字带"].checked) cBoxes["一字带"].checked = false;
    }
    syncHistory();
    scheduleDraft(st);
  });
  fBoxes["非鱼嘴"].addEventListener("change", () => {
    if (fBoxes["非鱼嘴"].checked) fBoxes["鱼嘴"].checked = false;
    syncHistory();
    scheduleDraft(st);
  });
  const getC = () => C_BASE_OPTS.find((b) => cBoxes[b].checked) || "";
  const setC = (val) => {
    const parts = (val || "").split("+");
    const base = C_BASE_OPTS.find((b) => parts.includes(b)) || "";
    for (const b of C_BASE_OPTS) cBoxes[b].checked = b === base;
  };
  const cDisabled = (d) => {
    for (const b of C_BASE_OPTS) cBoxes[b].disabled = d;
    for (const o of C_FISH_OPTS) fBoxes[o].disabled = d;
  };
  setC(c0);
  setFish(f0);
  const tagRow = el("div", "tag-row");
  const wrap = (label, node) => {
    const l = el("label");
    l.appendChild(document.createTextNode(label));
    l.appendChild(node);
    return l;
  };
  tagRow.append(wrap("跟高", hSel), wrap("透明", tSel),
    wrap("鞋型", cWrap), wrap("鱼嘴", fWrap));

  const isWood = () => hSel.value === "木履";
  const syncWood = () => {
    tSel.disabled = isWood();
    cDisabled(isWood());
    if (isWood()) { tSel.value = ""; setC(""); setFish(-1); }
  };
  hSel.addEventListener("change", () => { syncWood(); syncHistory(); scheduleDraft(st); });
  syncWood();
  tSel.addEventListener("change", () => { syncHistory(); scheduleDraft(st); });

  const meta = el("div", "meta");
  const confText = r.skip && !isUncertainSkip(r)
    ? `无鞋概率 ${(r.conf * 100).toFixed(1)}%`
    : `置信度 ${(r.conf * 100).toFixed(1)}%`;
  const conf = el("span", "conf", confText);
  let extra = "";
  if (r.review_reason) extra = r.review_reason;
  else if (r.uncertain) extra = "需人工确认";
  else if (r.bag_aligned) extra = `同组对齐：${r.raw_heel_height || "?"}→${r.bag_heel_height || ""}`;
  else if (!r.skip && r.folder) extra = r.folder;
  const extraEl = el("span", (r.uncertain || r.review_reason) ? "warn" : "", extra);
  extraEl.title = extra;
  meta.append(conf, extraEl);

  const actions = el("div", "actions");
  const posBtn = el("button", "btn primary", r.inplace ? "保存修改" : "复制样本");
  posBtn.title = "按框自动归类：有正框进正样本，有负框进负样本，正负都有则正负一起加，无框默认进负样本";
  const splitBtn = el("button", "btn ghost split", "拆单人");
  splitBtn.title = "自动检测人物并拆成独立单人图";
  const undoBtn = el("button", "btn ghost", "撤销复制");
  undoBtn.hidden = true;
  const splitUndoBtn = el("button", "btn ghost", "撤回拆分");
  splitUndoBtn.hidden = true;
  actions.append(posBtn, splitBtn, undoBtn, splitUndoBtn);

  const dest = el("div", "dest");
  body.append(nameRow, tagRow, meta, actions, dest);

  const st = { data: r, el: card, hSel, tSel, cBoxes, fBoxes, getC, setC,
    getFish, setFish, cDisabled,
    chk, posBtn, splitBtn, undoBtn, splitUndoBtn, moved: false, action: null,
    badgeSnapshot: null, splitIgnored: false,
    boxRefined: !!r.box_refined, draftTimer: null,
    boxes: cloneBoxes(r.boxes), origBoxes: cloneBoxes(r.orig_boxes || r.boxes),
    negBoxes: cloneBoxes(r.neg_boxes || []), origNegBoxes: cloneBoxes(r.orig_neg_boxes || r.neg_boxes || []),
    boxCanvas, countTag, negCountTag,
    origLabels: { h: (origTags[0] || ""), t: (origTags[1] || ""),
                  c: tagsToC(origTags), f: tagsToFish(origTags),
                  g: r.orig_g !== undefined ? !!r.orig_g
                    : ((origTags[0] || "") === "木履" || !!r.g) } };
  state.cards.set(r.id, st);
  card.classList.toggle("has-boxes", (st.boxes.length + st.negBoxes.length) > 0);
  img.addEventListener("load", () => drawThumbBoxes(st));
  if (img.complete) setTimeout(() => drawThumbBoxes(st), 0);
  if (window.ResizeObserver) {
    const ro = new ResizeObserver(() => drawThumbBoxes(st));
    ro.observe(tw);
    st.resizeObs = ro;
  }

  chk.addEventListener("change", () => {
    if (chk.checked) state.selected.add(r.id); else state.selected.delete(r.id);
    card.classList.toggle("selected", chk.checked);
    updateBulk();
    syncHistory();
  });
  posBtn.addEventListener("click", () => moveOne(r.id, "auto"));
  splitBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    splitPerson(r.id, "card");
  });
  undoBtn.addEventListener("click", () => undoOne(r.id));
  splitUndoBtn.addEventListener("click", () => undoSplit(r.id));

  if (r.moved && r.action) {
    st.moved = true;
    st.action = r.action;
    st.el.classList.add("moved");
    st.chk.disabled = true;
    st.hSel.disabled = true; st.tSel.disabled = true; st.cDisabled(true);
    st.posBtn.disabled = true;
    st.posBtn.hidden = true;
    st.splitBtn.hidden = true;
    const hasLinkedNeg = r.action === "positive"
      && Array.isArray(r.neg_boxes) && r.neg_boxes.length > 0;
    st.hasLinkedNeg = hasLinkedNeg;
    st.undoBtn.hidden = false;
    st.undoBtn.textContent = r.action === "positive"
      ? "撤销复制（正样本）" : "撤销复制（负样本）";
    st.badgeSnapshot = { text: badge.textContent, cls: badge.className };
    badge.textContent = r.action === "positive"
      ? (hasLinkedNeg ? "已复制正+负样本" : "已复制正样本") : "已复制负样本";
    badge.className = "badge moved";
    dest.style.display = "block";
    dest.textContent = "→ " + (r.dest || "");
    dest.title = r.dest || "";
  }
  if (r.split_ignored) applySplitIgnored(st, false);

  card.append(head, tw, body);
  return card;
}

function payloadChanged(st) {
  const o = st.origLabels || {};
  const of = o.f === undefined ? -1 : Number(o.f);
  return !boxesEqual(st.boxes, st.origBoxes)
    || !boxesEqual(st.negBoxes, st.origNegBoxes)
    || st.hSel.value !== (o.h || "")
    || st.tSel.value !== (o.t || "")
    || st.getC() !== (o.c || "")
    || st.getFish() !== of
    || (st.hSel.value === "木履") !== !!o.g;
}

function labelsChanged(st) {
  const o = st.origLabels || {};
  const of = o.f === undefined ? -1 : Number(o.f);
  return st.hSel.value !== (o.h || "")
    || st.tSel.value !== (o.t || "")
    || st.getC() !== (o.c || "")
    || st.getFish() !== of
    || (st.hSel.value === "木履") !== !!o.g;
}

function draftPayload(st) {
  if (!st || st.moved || st.splitIgnored) return null;
  return { id: st.data.id, boxes: cloneBoxes(st.boxes),
           neg_boxes: cloneBoxes(st.negBoxes || []),
           h: st.hSel.value, t: st.tSel.value, c: st.getC(),
           fish: st.getFish(),
           g: st.hSel.value === "木履", box_refined: !!st.boxRefined,
           changed: payloadChanged(st) };
}

function scheduleDraft(st) {
  if (!st || st.moved || st.splitIgnored) return;
  clearTimeout(st.draftTimer);
  st.draftTimer = setTimeout(() => {
    st.draftTimer = null;
    const p = draftPayload(st);
    if (!p) return;
    fetch("/api/draft/save", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: [p] }),
    }).catch(() => {});
  }, 400);
}

window.addEventListener("beforeunload", () => {
  for (const st of state.cards.values()) {
    if (!st.draftTimer || st.moved) continue;
    const p = draftPayload(st);
    if (!p) continue;
    try {
      navigator.sendBeacon("/api/draft/save",
        new Blob([JSON.stringify({ items: [p] })], { type: "application/json" }));
    } catch (e) {}
  }
});

function currentPayload(id, action, guard = false) {
  const st = state.cards.get(id);
  if (!st) return null;
  const h = st.hSel.value;
  const g = h === "木履";
  return {
    id,
    action,
    h,
    t: g ? "" : st.tSel.value,
    c: g ? "" : st.getC(),
    fish: g ? -1 : st.getFish(),
    g,
    reason: $("reason").value.trim(),
    boxes: cloneBoxes(st.boxes),
    neg_boxes: cloneBoxes(st.negBoxes || []),
    orig_boxes: cloneBoxes(st.origBoxes),
    box_refined: !!st.boxRefined,
    hard_example: labelsChanged(st),
    changed: payloadChanged(st),
    base_prob: Number(st.data.base_prob != null ? st.data.base_prob : -1),
    fish_prob: Number(st.data.fish_prob != null ? st.data.fish_prob : -1),
    guard: !!guard,
  };
}

function validatePositive(p) {
  return true;
}

function updateMoveLog() {
  $("moveLog").innerHTML = `已复制正样本 <b>${state.movedPos}</b> · 已复制负样本 <b>${state.movedNeg}</b>`;
}

function markMoved(id, res, action, deferRefresh = false) {
  const st = state.cards.get(id);
  if (!st) return;
  st.moved = true;
  st.action = action;
  st.el.classList.add("moved");
  st.chk.checked = false;
  st.chk.disabled = true;
  st.el.classList.remove("selected");
  st.hSel.disabled = true; st.tSel.disabled = true; st.cDisabled(true);
  st.posBtn.disabled = true;
  st.posBtn.hidden = true;
  st.splitBtn.hidden = true;
  st.undoBtn.hidden = !!res.updated;
  st.undoBtn.textContent = action === "positive"
    ? "撤销复制（正样本）" : "撤销复制（负样本）";
  const hasLinkedNeg = action === "positive"
    && ((Array.isArray(res.neg_boxes) ? res.neg_boxes.length : (st.negBoxes || []).length) > 0);
  st.hasLinkedNeg = hasLinkedNeg;
  const badge = st.el.querySelector(".badge");
  if (badge) {
    if (!st.badgeSnapshot) st.badgeSnapshot = { text: badge.textContent, cls: badge.className };
    badge.textContent = res.updated
      ? (hasLinkedNeg ? "已保存正+负" : "已保存修改")
      : (action === "positive" ? (hasLinkedNeg ? "已复制正+负样本" : "已复制正样本") : "已复制负样本");
    badge.className = "badge moved";
  }
  const dest = st.el.querySelector(".dest");
  if (dest) {
    dest.style.display = "block";
    dest.textContent = res.updated ? "→ 已更新原图与清单" : "→ " + (res.dest || "");
    dest.title = res.dest || "";
  }
  if (action === "positive") {
    state.movedPos += 1;
    if (hasLinkedNeg) state.movedNeg += 1;
  } else {
    state.movedNeg += 1;
  }
  state.selected.delete(id);
  if (!deferRefresh) {
    updateMoveLog();
    scheduleFolderRefresh();
    updateBulk();
  }
}

function restoreCard(id, res) {
  const st = state.cards.get(id);
  if (!st) return;
  const action = st.action || (res && res.action);
  st.moved = false;
  st.action = null;
  st.el.classList.remove("moved");
  st.chk.disabled = false;
  st.chk.checked = false;
  st.el.classList.remove("selected");
  st.hSel.disabled = false; st.tSel.disabled = false; st.cDisabled(false);
  if (st.hSel.value === "木履") { st.tSel.disabled = true; st.cDisabled(true); }
  st.posBtn.disabled = false;
  st.posBtn.hidden = false;
  st.splitBtn.hidden = false;
  st.undoBtn.hidden = true;
  st.undoBtn.textContent = "撤销复制";
  // 优先恢复复制前前端保存的手工编辑框，避免撤回复制时被旧 AI 识别框覆盖
  if (st.preBoxes) {
    st.boxes = cloneBoxes(st.preBoxes);
    if (st.preOrigBoxes) st.origBoxes = cloneBoxes(st.preOrigBoxes);
    if (st.preNegBoxes) {
      st.negBoxes = cloneBoxes(st.preNegBoxes);
      st.origNegBoxes = cloneBoxes(st.preNegBoxes);
    }
    if (st.prePw && st.prePh) {
      st.data.pw = st.prePw;
      st.data.ph = st.prePh;
    } else if (res && res.pw && res.ph) {
      st.data.pw = Number(res.pw);
      st.data.ph = Number(res.ph);
    }
    delete st.preBoxes; delete st.preOrigBoxes; delete st.preNegBoxes;
    delete st.prePw; delete st.prePh;
    drawThumbBoxes(st);
    requestAnimationFrame(() => drawThumbBoxes(st));
  } else if (res && Array.isArray(res.boxes)) {
    st.boxes = cloneBoxes(res.boxes);
    st.origBoxes = cloneBoxes(res.boxes);
    if (Array.isArray(res.neg_boxes)) {
      st.negBoxes = cloneBoxes(res.neg_boxes);
      st.origNegBoxes = cloneBoxes(res.neg_boxes);
    }
    if (res.pw && res.ph) {
      st.data.pw = Number(res.pw);
      st.data.ph = Number(res.ph);
    }
    drawThumbBoxes(st);
    requestAnimationFrame(() => drawThumbBoxes(st));
  }
  const badge = st.el.querySelector(".badge");
  if (badge && st.badgeSnapshot) {
    badge.textContent = st.badgeSnapshot.text;
    badge.className = st.badgeSnapshot.cls;
  }
  st.badgeSnapshot = null;
  const dest = st.el.querySelector(".dest");
  if (dest) { dest.style.display = "none"; dest.textContent = ""; }
  const nameEl = st.el.querySelector(".name");
  if (nameEl && res && res.name) {
    nameEl.textContent = res.name;
    nameEl.title = res.name;
  }
  if (action === "positive") {
    state.movedPos = Math.max(0, state.movedPos - 1);
    if (st.hasLinkedNeg) state.movedNeg = Math.max(0, state.movedNeg - 1);
  } else if (action === "negative") {
    state.movedNeg = Math.max(0, state.movedNeg - 1);
  }
  st.hasLinkedNeg = false;
  state.selected.delete(id);
  updateMoveLog();
  scheduleFolderRefresh();
  updateBulk();
}

async function undoOne(id) {
  if (state.busy) { toast("识别完成后才能操作", true); return; }
  const st = state.cards.get(id);
  if (!st || !st.moved) return;
  state.busy = true; setBusy(true);
  try {
    const d = await api("/api/undo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    if (!d.ok) { toast(d.error || "撤销失败", true); return; }
    restoreCard(id, d);
    state.lastBatch = state.lastBatch.filter((x) => x !== id);
    updateBulk();
    syncHistory(300);
    toast(d.warning || "已撤销复制，可重新选择正/负样本");
  } catch (e) {
    toast(e.message, true);
  } finally {
    state.busy = false; setBusy(false);
  }
}

async function handleMove(results, action) {
  let ok = 0, ncmp = 0, saved = 0, skipped = 0, updated = 0;
  let posOnly = 0, negOnly = 0, bothCnt = 0;
  let scaled = false;
  const doneIds = [];
  for (const r of results) {
    if (r.ok) {
      const effAction = r.action || (action === "positive" ? "positive" : "negative");
      markMoved(r.id, r, effAction, true);
      const st = state.cards.get(r.id);
      if (st && r.boxes) {
        if (!st.preBoxes) {
          st.preBoxes = cloneBoxes(st.boxes);
          st.preOrigBoxes = cloneBoxes(st.origBoxes);
          st.preNegBoxes = cloneBoxes(st.negBoxes || []);
          st.prePw = st.data.pw; st.prePh = st.data.ph;
        }
        st.boxes = cloneBoxes(r.boxes);
        st.origBoxes = cloneBoxes(r.boxes);
        if (Array.isArray(r.neg_boxes)) {
          st.negBoxes = cloneBoxes(r.neg_boxes);
          st.origNegBoxes = cloneBoxes(r.neg_boxes);
        }
        // 压缩缩小图片时后端已按比例缩放框：同步像素宽高，否则缩略图会偏移
        if (r.pw && r.ph) {
          st.data.pw = Number(r.pw);
          st.data.ph = Number(r.ph);
        }
        drawThumbBoxes(st);
      }
      if (r.message && /(负样本副本保存失败|负样本清单被占用|未同步负副本|负副本已回滚|旧负副本未清理)/.test(r.message)) {
        toast(r.message, true);
      }
      if (Number(r.scale) < 1) scaled = true;
      if (r.updated) {
        updated += 1;
      } else {
        doneIds.push(r.id);
        if (effAction === "positive") {
          const linkedNeg = Array.isArray(r.neg_boxes) && r.neg_boxes.length > 0;
          if (linkedNeg) bothCnt += 1; else posOnly += 1;
        } else {
          negOnly += 1;
        }
      }
      ok += 1;
      if (r.compressed && !r.compressed.error) {
        ncmp += 1;
        saved += (r.compressed.old_mb || 0) - (r.compressed.new_mb || 0);
      }
    } else if (r.conflict) {
      skipped += 1;
    } else {
      toast(r.message || "操作失败", true);
    }
  }
  if (ok) {
    const extra = ncmp ? `，压缩 ${ncmp} 张省 ${saved.toFixed(1)}MB` : "";
    const skipText = skipped ? `，跳过 ${skipped} 张同名` : "";
    const zoomText = scaled ? "，已按比例缩放" : "";
    const parts = [];
    if (posOnly > 0) parts.push(`正样本 ${posOnly} 张`);
    if (bothCnt > 0) parts.push(`正+负样本 ${bothCnt} 张`);
    if (negOnly > 0) parts.push(`负样本 ${negOnly} 张`);
    const copyText = parts.length ? `已复制 ${parts.join("、")}` : "";
    const updText = updated > 0 ? `已保存 ${updated} 张修改` : "";
    const head = [copyText, updText].filter(Boolean).join("，") || `已处理 ${ok} 张`;
    const text = `${head}${extra}${skipText}${zoomText}`;
    $("statusText").textContent = text;
    toast(text);
  } else if (skipped) {
    toast(`已跳过 ${skipped} 张同名文件`);
  }
  if (ok) {
    state.lastBatch = doneIds;
    syncHistory(300);
    resetBulkTags();
    scheduleFolderRefresh();
    updateBulk();
  }
}

let conflictResolve = null;

function askConflict(names) {
  return new Promise((resolve) => {
    const list = names.slice(0, 3).join("、") + (names.length > 3 ? " 等" : "");
    $("conflictText").textContent =
      `目标文件夹已存在 ${names.length} 个同名文件：${list}。` +
      "覆盖会替换原有图片及其 tags 记录，是否覆盖？";
    $("conflictModal").hidden = false;
    conflictResolve = (choice) => {
      $("conflictModal").hidden = true;
      conflictResolve = null;
      resolve(choice);
    };
  });
}

function closeConflict(choice) {
  if (conflictResolve) conflictResolve(choice);
}

async function sendMove(payloads, mode) {
  const data = await api("/api/move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      items: payloads,
      default_reason: $("reason").value.trim(),
      on_conflict: mode,
    }),
  });
  return data.results || [];
}

let copyProgressTimer = null;

function copyLabel(action) {
  if (action === "positive") return "正样本";
  if (action === "negative") return "负样本";
  return "样本库";
}

function copyProgressStart(total, action) {
  clearTimeout(copyProgressTimer);
  $("copyProgress").hidden = false;
  const fill = $("copyFill");
  fill.classList.add("indeterminate");
  fill.style.width = "100%";
  $("copyText").textContent = `正在检查 ${total} 张 → ${copyLabel(action)}…`;
  toast(`已开始批量复制 ${total} 张到${copyLabel(action)}，请稍候…`);
}

function copyProgressRun(from, to, total, action) {
  const fill = $("copyFill");
  fill.classList.remove("indeterminate");
  fill.style.width = `${total ? Math.round(((from - 1) / total) * 100) : 0}%`;
  $("copyText").textContent =
    `正在复制并压缩 ${from}–${to} / ${total} 张 → ${copyLabel(action)}…`;
}

function copyProgressUpdate(done, total, action) {
  const fill = $("copyFill");
  fill.classList.remove("indeterminate");
  fill.style.width = `${total ? Math.round((done / total) * 100) : 100}%`;
  $("copyText").textContent = `正在复制 ${done} / ${total} 张 → ${copyLabel(action)}`;
}

function copyProgressFinish(total, action) {
  const fill = $("copyFill");
  fill.classList.remove("indeterminate");
  fill.style.width = "100%";
  $("copyText").textContent = `已完成 ${total} / ${total} 张 → ${copyLabel(action)}`;
  clearTimeout(copyProgressTimer);
  copyProgressTimer = setTimeout(() => { $("copyProgress").hidden = true; }, 1600);
}

function copyProgressHide() {
  clearTimeout(copyProgressTimer);
  $("copyProgress").hidden = true;
}

async function runMove(payloads, action, withProgress = false) {
  if (withProgress) copyProgressStart(payloads.length, action);
  try {
    const check = await sendMove(payloads, "ask");
    const conflicts = check.filter((r) => r.ok && r.conflict);
    let mode = "overwrite";
    if (conflicts.length) {
      if (withProgress) $("copyText").textContent = "发现同名文件，等待确认…";
      const choice = await askConflict(conflicts.map((r) => r.name || ""));
      if (choice === "cancel") {
        if (withProgress) copyProgressHide();
        toast("已取消复制");
        return;
      }
      mode = choice;
    }
    let results = [];
    let handled = false;
    if (withProgress) {
      // 增大分批大小，显著减少 tags.json / tags.csv 全量读写次数
      const CHUNK = 40;
      try {
        for (let i = 0; i < payloads.length; i += CHUNK) {
          const part = payloads.slice(i, i + CHUNK);
          copyProgressRun(i + 1, Math.min(i + part.length, payloads.length),
            payloads.length, action);
          const r = await sendMove(part, mode);
          results.push(...r);
          copyProgressUpdate(Math.min(i + part.length, payloads.length),
            payloads.length, action);
        }
      } catch (e) {
        // 中途某批失败时，先把前面已落盘成功的批次同步回卡片状态，避免界面仍显示未复制
        if (results.length) {
          await handleMove(results, action);
          handled = true;
        }
        throw e;
      }
    } else {
      results = await sendMove(payloads, mode);
    }
    if (!handled) await handleMove(results, action);
    if (withProgress) copyProgressFinish(payloads.length, action);
  } catch (e) {
    if (withProgress) copyProgressHide();
    throw e;
  }
}

async function moveOne(id, action) {
  if (state.busy) { toast("识别完成后才能移动", true); return false; }
  const st = state.cards.get(id);
  if (!st || st.moved) return false;
  const p = currentPayload(id, action);
  if (action === "positive" && !validatePositive(p)) return false;
  state.busy = true; setBusy(true);
  let ok = false;
  try {
    await runMove([p], action);
    const cur = state.cards.get(id);
    ok = !!(cur && cur.moved);
  } catch (e) {
    toast(e.message, true);
  } finally {
    state.busy = false; setBusy(false);
  }
  return ok;
}

async function bulkMove(action = "auto") {
  if (state.busy) { toast("识别完成后才能移动", true); return; }
  const ids = [...state.selected].filter((id) => state.cards.get(id) && !state.cards.get(id).moved);
  if (!ids.length) { toast("先勾选要移动的图片", true); return; }
  const payloads = ids.map((id) => currentPayload(id, action, action === "positive" || action === "auto")).filter(Boolean);
  if (action === "positive" && payloads.some((p) => !validatePositive(p))) return;
  state.busy = true; setBusy(true);
  try {
    await runMove(payloads, action, true);
  } catch (e) {
    toast(e.message, true);
  } finally {
    state.busy = false; setBusy(false);
  }
}

function bulkCBoxes() {
  return [...$("bulkCGroup").querySelectorAll("input")];
}

function bulkCValue() {
  const checked = bulkCBoxes().filter((b) => b.checked).map((b) => b.value);
  if (checked.includes("-1")) return "-1";
  return C_BASE_OPTS.find((b) => checked.includes(b)) || null;
}

function bulkFishValue() {
  const v = $("bulkFish").value;
  return v === "" ? null : Number(v);
}

function syncBulkWood() {
  const wood = $("bulkH").value === "木履";
  $("bulkT").disabled = wood;
  $("bulkFish").disabled = wood;
  for (const b of bulkCBoxes()) b.disabled = wood;
  if (wood) {
    $("bulkT").value = "";
    $("bulkFish").value = "";
    for (const b of bulkCBoxes()) b.checked = false;
  }
}

function applyBulkTag(field) {
  if (field === "h" && $("bulkH").value === "") return;
  if (field === "t" && $("bulkT").value === "") return;
  if (field === "f" && bulkFishValue() === null) return;
  if (field === "c" && bulkCValue() === null) return;
  let n = 0;
  for (const id of state.selected) {
    const st = state.cards.get(id);
    if (!st || st.moved) continue;
    if (field === "h") {
      const hv = $("bulkH").value;
      st.hSel.value = hv === "-1" ? "" : hv;
      st.hSel.dispatchEvent(new Event("change"));
    } else if (field === "t") {
      if (st.hSel.value === "木履") continue;
      const tv = $("bulkT").value;
      st.tSel.value = tv === "-1" ? "" : tv;
    } else if (field === "f") {
      if (st.hSel.value === "木履") continue;
      const fv = bulkFishValue();
      if (fv === null) continue;
      // 鱼嘴与一字带互斥：明确鱼嘴时清掉一字带
      if (fv === 1 && st.getC() === "一字带") st.setC("");
      st.setFish(fv);
    } else {
      if (st.hSel.value === "木履") continue;
      const cv = bulkCValue();
      if (cv === null) continue;
      st.setC(cv === "-1" ? "" : cv);
      const fv = bulkFishValue();
      if (cv !== "-1" && fv !== null) {
        if (fv === 1 && st.getC() === "一字带") st.setC("");
        st.setFish(fv);
      } else if (st.getC() === "一字带") {
        // 一字带自动联动非鱼嘴
        st.setFish(0);
      }
    }
    n += 1;
    scheduleDraft(st);
  }
  if (!n) { toast("先勾选图片", true); return; }
  const names = { h: "跟高", t: "透明", c: "鞋型", f: "鱼嘴" };
  toast(`已更新 ${n} 张的${names[field]}`);
}

function bulkConvertBoxes(targetKind) {
  const targets = [...state.selected]
    .map((id) => state.cards.get(id))
    .filter((st) => st && !st.moved && !st.splitIgnored);
  if (!targets.length) { toast("先勾选图片", true); return; }
  let cardCnt = 0;
  let boxCnt = 0;
  for (const st of targets) {
    const posList = cloneBoxes(st.boxes || []);
    const negList = cloneBoxes(st.negBoxes || []);
    if (targetKind === "pos") {
      if (!negList.length) continue;
      st.boxes = posList.concat(negList);
      st.negBoxes = [];
      boxCnt += negList.length;
    } else {
      if (!posList.length) continue;
      st.negBoxes = negList.concat(posList);
      st.boxes = [];
      boxCnt += posList.length;
    }
    st.boxRefined = true;
    st.data.boxes = cloneBoxes(st.boxes);
    st.data.neg_boxes = cloneBoxes(st.negBoxes);
    st.data.box_refined = true;
    drawThumbBoxes(st);
    scheduleDraft(st);
    cardCnt += 1;
  }
  if (!cardCnt) {
    toast(targetKind === "pos" ? "所选图片没有可转换的负框" : "所选图片没有可转换的正框", true);
    return;
  }
  syncHistory();
  toast(`已将 ${cardCnt} 张图片的 ${boxCnt} 个框转为${targetKind === "pos" ? "正框" : "负框"}`);
}

function resetBulkTags() {
  $("bulkH").value = "";
  $("bulkT").value = "";
  $("bulkFish").value = "";
  for (const b of bulkCBoxes()) b.checked = false;
  syncBulkWood();
}

function clearSelection() {
  for (const st of state.cards.values()) {
    if (st.moved) continue;
    st.chk.checked = false;
    st.el.classList.remove("selected");
  }
  state.selected.clear();
  $("selectAll").checked = false;
  resetBulkTags();
  updateBulk();
  syncHistory();
}

async function undoLastBatch() {
  if (state.busy) { toast("识别完成后才能操作", true); return; }
  const ids = state.lastBatch.filter((id) => {
    const st = state.cards.get(id);
    return st && st.moved;
  });
  if (!ids.length) { toast("没有可撤回的本次复制", true); return; }
  state.busy = true; setBusy(true);
  let ok = 0, fail = 0, lastErr = "";
  try {
    for (const id of ids) {
      try {
        const d = await api("/api/undo", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id }),
        });
        if (d.ok) { restoreCard(id, d); ok += 1; }
        else { fail += 1; lastErr = d.error || "撤销失败"; }
      } catch (e) {
        fail += 1; lastErr = e.message;
      }
    }
    if (ok) {
      state.lastBatch = ids.filter((id) => {
        const st = state.cards.get(id);
        return st && st.moved;
      });
      toast(`已撤回本次 ${ok} 张复制${fail ? `，${fail} 张失败` : ""}`);
      syncHistory(300);
      updateBulk();
    } else {
      toast(lastErr || "撤回失败", true);
    }
  } finally {
    state.busy = false; setBusy(false);
  }
}

let historyTimer = null;

function collectAdjustments() {
  const out = {};
  for (const [id, st] of state.cards) {
    out[id] = { h: st.hSel.value, t: st.tSel.value, c: st.getC(),
                fish: st.getFish() };
  }
  return out;
}

function syncHistory(delay = 700) {
  if (!state.cards.size) return;
  clearTimeout(historyTimer);
  historyTimer = setTimeout(async () => {
    try {
      await api("/api/history/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          adjustments: collectAdjustments(),
          selected: [...state.selected],
        }),
      });
    } catch (e) {}
  }, delay);
}

async function openHistory() {
  if (state.busy) { toast("识别完成后才能查看历史", true); return; }
  try {
    const d = await api("/api/history");
    renderHistory(d.entries || []);
    $("historyModal").hidden = false;
  } catch (e) {
    toast(e.message, true);
  }
}

function renderHistory(entries) {
  const box = $("historyList");
  box.innerHTML = "";
  if (!entries.length) {
    box.appendChild(el("div", "history-empty", "暂无历史记录"));
    return;
  }
  for (const h of entries) {
    const item = el("div", "history-item");
    const main = el("div", "hi-main");
    const title = el("div", "hi-title", h.source || h.label || "上传文件");
    title.title = title.textContent;
    main.append(title, el("div", "hi-sub",
      `${h.time} · 共 ${h.total} 张 · 已复制 ${h.moved} 张`));
    const openBtn = el("button", "btn primary small", "打开");
    const reBtn = el("button", "btn ghost small", "重识未处理项");
    reBtn.title = "保护已处理/已归档图片，仅用当前新模型重跑未处理项";
    const delBtn = el("button", "btn red small", "删除");
    openBtn.addEventListener("click", () => openHistoryEntry(h.id));
    reBtn.addEventListener("click", () => reprocessHistory(h.id));
    delBtn.addEventListener("click", () => deleteHistoryEntry(h.id));
    item.append(main, openBtn, reBtn, delBtn);
    box.appendChild(item);
  }
}

async function openHistoryEntry(id) {
  if (state.busy) { toast("识别完成后才能操作", true); return; }
  try {
    const d = await api(`/api/history/open/${id}`, { method: "POST" });
    if (!d.ok) { toast(d.error || "打开失败", true); return; }
    resetView();
    $("historyModal").hidden = true;
    if (d.source) $("folderPath").value = d.source;
    appendItems(d.items || []);
    for (const r of d.items || []) {
      if (!r.moved) continue;
      if (r.action === "positive") {
        state.movedPos += 1;
        if (Array.isArray(r.neg_boxes) && r.neg_boxes.length > 0) state.movedNeg += 1;
      } else if (r.action === "negative") {
        state.movedNeg += 1;
      }
    }
    for (const r of d.items || []) {
      if (!r.selected) continue;
      const st = state.cards.get(r.id);
      if (!st || st.moved) continue;
      st.chk.checked = true;
      st.el.classList.add("selected");
      state.selected.add(r.id);
    }
    updateMoveLog();
    updateBulk();
    const label = d.source || d.label || "";
    $("statusText").textContent = `已载入历史：${label}（${d.entry.time}）`;
    toast(`已载入历史记录，共 ${(d.items || []).length} 张`);
  } catch (e) {
    toast(e.message, true);
  }
}

function stopReprocess() {
  clearTimeout(state.reprocTimer);
  state.reprocTimer = null;
  state.reprocSeq += 1;
  state.reprocId = null;
  state.reprocHid = null;
}

async function reprocessHistory(hid) {
  if (state.busy) { toast("识别完成后才能操作", true); return; }
  const go = await window.ehConfirm(
    "将保护已人工改框/改标签、已归档、已存入正负样本清单的图片；\n" +
    "仅用当前最新线上模型重新识别剩余的未处理图片。继续？", {
      title: "重识未处理项", tone: "info", okText: "开始重识",
    });
  if (!go || state.busy) return;
  const seq = ++state.reprocSeq;
  state.busy = true;
  setBusy(true);
  overlay(true, "正在统计未处理项…");
  let d;
  try {
    d = await api(`/api/history/reprocess/${hid}`, { method: "POST" });
  } catch (e) {
    if (seq !== state.reprocSeq) return;
    overlay(false);
    toast(e.message, true);
    state.busy = false;
    setBusy(false);
    return;
  }
  if (seq !== state.reprocSeq) return;
  overlay(false);
  if (!d.ok) {
    toast(d.error || "启动失败", true);
    state.busy = false;
    setBusy(false);
    return;
  }
  $("historyModal").hidden = true;
  if (!d.unprocessed) {
    $("statusText").textContent =
      `已保护 ${d.protected} 张已处理图片，没有需要重识的未处理项`;
    toast(`已保护 ${d.protected} 张已处理图片，没有未处理项`);
    state.busy = false;
    setBusy(false);
    return;
  }
  state.reprocId = d.job_id;
  state.reprocHid = hid;
  state.reprocProtected = d.protected;
  progressStart(`重识未处理项 0 / ${d.unprocessed}（已保护 ${d.protected} 张）`);
  $("statusText").textContent =
    `重识中：已保护 ${d.protected} 张，未处理 ${d.unprocessed} 张`;
  pollReprocessJob(d.job_id, seq);
}

async function pollReprocessJob(jid = state.reprocId, seq = state.reprocSeq) {
  state.reprocTimer = null;
  if (!jid || state.reprocId !== jid || seq !== state.reprocSeq) return;
  let d;
  try {
    d = await api(`/api/job/${jid}?after=0`);
  } catch (e) {
    if (state.reprocId !== jid || seq !== state.reprocSeq) return;
    finishReprocessJob({ status: "error", error: e.message, processed: 0 }, jid, seq);
    return;
  }
  if (state.reprocId !== jid || seq !== state.reprocSeq) return;
  if (!d.ok) {
    finishReprocessJob({ status: "error", error: d.error || "任务不存在",
                         processed: 0 }, jid, seq);
    return;
  }
  const pct = d.total ? Math.min(100, (d.processed / d.total) * 100) : 100;
  const fill = $("progressFill");
  fill.classList.remove("indeterminate");
  fill.style.width = `${pct.toFixed(1)}%`;
  $("progressText").textContent =
    `重识未处理项 ${d.processed} / ${d.total}（${pct.toFixed(0)}%）· 已保护 ${state.reprocProtected} 张`;
  $("statusText").textContent =
    `重识中：已保护 ${state.reprocProtected} 张，已完成 ${d.processed}/${d.total} 张`;
  if (d.status === "running") {
    state.reprocTimer = setTimeout(() => pollReprocessJob(jid, seq), 450);
    return;
  }
  finishReprocessJob(d, jid, seq);
}

async function finishReprocessJob(d, expectedJobId = undefined, expectedSeq = undefined) {
  if (expectedSeq !== undefined && expectedSeq !== state.reprocSeq) return;
  if (expectedJobId !== undefined && state.reprocId !== expectedJobId) return;
  const hid = state.reprocHid;
  const prot = state.reprocProtected;
  const done = d.processed || 0;
  stopReprocess();
  const postReprocSeq = state.reprocSeq;
  const postJobSeq = state.jobSeq;
  if (d.status === "done") {
    state.busy = false;
    setBusy(false);
    if (hid) {
      try { await openHistoryEntry(hid); } catch (e) {}
    }
    if (state.reprocSeq !== postReprocSeq || state.jobSeq !== postJobSeq) return;
    $("statusText").textContent =
      `已保护 ${prot} 张已处理图片，已用新模型重新识别 ${done} 张未处理图片`;
    toast(`已保护 ${prot} 张，已用新模型重识 ${done} 张`);
  } else if (d.status === "cancelled") {
    $("statusText").textContent = "重识已取消";
    toast("重识已取消");
  } else {
    $("statusText").textContent = "重识失败";
    toast(d.error || "重识失败", true);
  }
  if (state.reprocSeq !== postReprocSeq || state.jobSeq !== postJobSeq) return;
  $("progress").hidden = true;
  state.busy = false;
  setBusy(false);
}

async function deleteHistoryEntry(id) {
  if (!(await window.ehConfirm("删除这条历史记录并清理闲置的上传文件、解压缓存、拆分图和缩略图？如果打标台打开了这条记录，也会关闭这批图片。", {
    title: "删除历史记录", tone: "danger", okText: "删除",
  }))) return;
  try {
    const result = await api(`/api/history/delete/${id}`, { method: "POST" });
    if (!result.ok) { toast(result.error || "删除失败", true); return; }
    if (result.workspace_cleared) {
      resetView();
      $("statusText").textContent = "就绪";
    }
    const d = await api("/api/history");
    renderHistory(d.entries || []);
    const cleaned = [
      [result.archive_dirs_removed, "解压目录"],
      [result.upload_dirs_removed, "上传目录"],
      [result.split_dirs_removed, "拆分目录"],
      [result.thumbnails_removed, "缩略图"],
    ].filter(([count]) => count).map(([count, label]) => `${count} 个${label}`);
    toast(cleaned.length ? `已删除历史记录，清理 ${cleaned.join("、")}` : "已删除历史记录");
  } catch (e) {
    toast(e.message, true);
  }
}

const FILTER_LABELS = {
  todo: "未操作",
  low: "低置信样本 0-50%",
  mid: "中置信样本 50-75%",
  midhigh: "中高置信样本 76-89%",
  conf: "高置信样本 ≥90%",
  review: "需人工识别（跟高复核/置信不足）",
  skip: "无鞋/跳过项",
};

function confPct(st) {
  // 置信度百分比向下取整：50.99 → 50，75.44 → 75
  return Math.floor(Number((st.data && st.data.conf) || 0) * 100);
}

function cardMatchesFilter(st, mode = state.filter) {
  if (mode === "todo") return !st.moved;
  // 需人工识别：跟高待复核 / 属性置信度不足 / 无法准确识别
  if (mode === "review") {
    return !!(st.data.h_review || st.data.review_reason
      || st.data.uncertain || isUncertainSkip(st.data));
  }
  // 无鞋/跳过项也要保留已复制卡片，避免复制后原筛选结果变空
  if (mode === "skip") return !!st.data.skip;
  // 置信度筛选：有鞋 + 无法准确识别的待确认卡片；无鞋/低跟/读取失败仍排除。
  // 已复制的卡片仍保留在置信度筛选结果中（带已复制标记），避免复制后列表跳动。
  const inConfPool = !st.data.skip || isUncertainSkip(st.data);
  if (mode === "low") return inConfPool && confPct(st) <= 50;
  if (mode === "mid") {
    const p = confPct(st);
    return inConfPool && p > 50 && p <= 75;
  }
  if (mode === "midhigh") {
    const p = confPct(st);
    return inConfPool && p > 75 && p <= 89;
  }
  if (mode === "conf") return inConfPool && confPct(st) >= 90;
  return true;
}

function hasActiveTagFilter() {
  const f = state.tagFilter || {};
  return Boolean(
    f.q || f.h !== "" || f.t !== "" || f.b !== "" || f.g
    || f.fish !== "" || f.hard || f.det || f.boxes !== ""
    || (f.negBoxes || "") !== ""
  );
}

function isAnyFilterActive() {
  return Boolean(state.filter) || hasActiveTagFilter();
}

function effectiveCardAttrs(st) {
  const hRaw = st.hSel ? st.hSel.value : "";
  const g = hRaw === "木履";
  const h = g ? "" : hRaw;
  const t = g ? "" : (st.tSel ? st.tSel.value : "");
  const b = g ? "" : (typeof st.getC === "function" ? st.getC() : "");
  const fish = g ? -1 : (typeof st.getFish === "function" ? st.getFish() : -1);
  const hard = typeof labelsChanged === "function" ? labelsChanged(st) : false;
  const det = !!st.boxRefined;
  const boxes = Array.isArray(st.boxes) ? st.boxes.length : 0;
  const negBoxes = Array.isArray(st.negBoxes) ? st.negBoxes.length : 0;
  return { h, t, b, g, fish, hard, det, boxes, negBoxes };
}

function cardMatchesTagFilter(st) {
  const f = state.tagFilter || {};
  if (!hasActiveTagFilter()) return true;
  if (f.q) {
    const q = f.q.toLowerCase();
    const hay = `${st.data.name || ""} ${st.data.dir || ""} ${st.data.rel || ""} ${st.data.group || ""}`.toLowerCase();
    if (!hay.includes(q)) return false;
  }
  const a = effectiveCardAttrs(st);
  if (f.g && !a.g) return false;
  if (f.h !== "") {
    if (f.h === "-1") { if (a.h !== "" || a.g) return false; }
    else if (f.h === "木履") { if (!a.g) return false; }
    else if (a.h !== f.h) return false;
  }
  if (f.t !== "") {
    if (f.t === "-1") { if (a.t !== "") return false; }
    else if (a.t !== f.t) return false;
  }
  if (f.b !== "") {
    if (f.b === "-1") { if (a.b !== "") return false; }
    else if (a.b !== f.b) return false;
  }
  if (f.fish !== "") {
    if (f.fish === "-1") { if (a.fish !== -1) return false; }
    else if (String(a.fish) !== f.fish) return false;
  }
  if (f.hard && !a.hard) return false;
  if (f.det && !a.det) return false;
  if (!matchBoxCountFilter(a.boxes, f.boxes)) return false;
  if (!matchBoxCountFilter(a.negBoxes, f.negBoxes)) return false;
  return true;
}

function cardMatchesAllFilters(st) {
  return cardMatchesFilter(st) && cardMatchesTagFilter(st);
}

function inTagSearchResults(st) {
  return !state.searchMatches || state.searchMatches.has(st.data.id);
}

function renderTagImgPager(totalMatched, pages) {
  const pager = $("tagImgPager");
  const fp = $("folderPager");
  if (!pager) return;
  const show = totalMatched > 0;
  pager.hidden = !show;
  if (fp) fp.classList.toggle("stacked-above", show && !fp.hidden);
  if (!show) return;
  const prevBtn = $("tagImgPrev");
  const nextBtn = $("tagImgNext");
  if (prevBtn) prevBtn.disabled = tagImgPage <= 1;
  if (nextBtn) nextBtn.disabled = tagImgPage >= pages;
  const info = $("tagImgPageInfo");
  if (info) info.textContent = `第 ${tagImgPage} / ${pages} 页 · 共 ${totalMatched} 张`;
  const psEl = $("tagImgPageSize");
  if (psEl && document.activeElement !== psEl) psEl.value = String(tagImgPageSize);
  const jumpEl = $("tagImgJump");
  if (jumpEl) {
    jumpEl.max = String(pages);
    if (document.activeElement !== jumpEl) jumpEl.value = "";
  }
  const pagesEl = $("tagImgPages");
  if (pagesEl) {
    pagesEl.innerHTML = "";
    for (const item of buildFolderPageNums(tagImgPage, pages)) {
      if (item === "…") {
        pagesEl.appendChild(el("span", "samples-ellipsis", "…"));
      } else {
        const btn = el("button", "btn ghost small samples-page" + (item === tagImgPage ? " active" : ""), String(item));
        btn.type = "button";
        btn.addEventListener("click", () => {
          if (item === tagImgPage) return;
          tagImgPage = item;
          applyFilterVisibility();
          updateBulk();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
        pagesEl.appendChild(btn);
      }
    }
  }
}

function applyFilterVisibility(resetPage = false) {
  if (resetPage) tagImgPage = 1;
  const matched = [];
  for (const card of $("grid").children) {
    const st = state.cards.get(card.dataset.id);
    if (st && folderMatch(st) && inTagSearchResults(st)) matched.push(st);
  }
  const pageStarts = [0];
  for (let end = tagImgPageSize; end < matched.length; end += tagImgPageSize) {
    // 原图在页尾时延长当前页，让拆分结果仍紧跟原图。
    const group = matched[end - 1].data.split_group;
    while (group && end < matched.length && matched[end].data.split_group === group) end += 1;
    if (end < matched.length) pageStarts.push(end);
  }
  const pages = pageStarts.length;
  if (tagImgPage > pages) tagImgPage = pages;
  if (tagImgPage < 1) tagImgPage = 1;
  const pageSet = new Set(matched.slice(pageStarts[tagImgPage - 1], pageStarts[tagImgPage]));
  for (const st of state.cards.values()) {
    const hide = !pageSet.has(st);
    if (st.el.classList.contains("filtered-out") !== hide) {
      st.el.classList.toggle("filtered-out", hide);
    }
  }
  renderTagImgPager(matched.length, pages);
}

/* ===== 多层文件夹浏览：第一层显示文件夹卡片，双击进入 ===== */
function folderParent(rel) {
  const i = String(rel || "").lastIndexOf("/");
  return i < 0 ? "" : rel.slice(0, i);
}

function folderBase(rel) {
  const s = String(rel || "");
  return s.slice(s.lastIndexOf("/") + 1);
}

function folderMatch(st, includeDescendants = false) {
  if (state.flat) return true;
  const dir = st.data.dir || "";
  return dir === state.folderPath || (includeDescendants
    && (!state.folderPath || dir.startsWith(state.folderPath + "/")));
}

function scopedCards(includeDescendants = false) {
  return [...state.cards.values()].filter((st) => folderMatch(st, includeDescendants));
}

function setFolders(list) {
  const map = new Map();
  for (const f of list || []) {
    if (!f || !f.rel) continue;
    map.set(f.rel, {
      rel: f.rel, name: f.name || folderBase(f.rel),
      total: Number(f.total) || 0, direct: Number(f.direct) || 0,
    });
  }
  state.folders = [...map.values()].sort((a, b) => a.rel.localeCompare(b.rel));
  if (state.folderPath
      && !state.folders.some((f) => f.rel === state.folderPath)) {
    state.folderPath = "";
  }
  renderFolderView();
}

function mergeFoldersFromItems(items) {
  const map = new Map(state.folders.map((f) => [f.rel, f]));
  let changed = false;
  for (const r of items || []) {
    const dir = r.dir || "";
    if (!dir) continue;
    const parts = dir.split("/");
    for (let i = 1; i <= parts.length; i++) {
      const rel = parts.slice(0, i).join("/");
      if (!map.has(rel)) {
        map.set(rel, { rel, name: parts[i - 1], total: 0, direct: 0 });
        changed = true;
      }
    }
  }
  if (changed) {
    state.folders = [...map.values()].sort((a, b) => a.rel.localeCompare(b.rel));
  }
}

function computeFolderStats() {
  const stats = new Map();
  const prefixLength = state.folderPath ? state.folderPath.length + 1 : 0;
  let directCount = 0;
  let matchedCount = 0;
  for (const st of state.cards.values()) {
    if (!folderMatch(st, true) || !inTagSearchResults(st)) continue;
    matchedCount += 1;
    const dir = st.data.dir || "";
    if (dir === state.folderPath) {
      directCount += 1;
      continue;
    }
    // 每张后代图片计入当前目录下的第一级子文件夹。
    const end = dir.indexOf("/", prefixLength);
    const rel = end < 0 ? dir : dir.slice(0, end);
    if (!stats.has(rel)) stats.set(rel, { total: 0, pos: 0, neg: 0 });
    const count = stats.get(rel);
    count.total += 1;
    if (st.moved && st.action === "positive") {
      count.pos += 1;
      if ((st.negBoxes || []).length > 0) count.neg += 1;
    } else if (st.moved && st.action === "negative") {
      count.neg += 1;
    }
  }
  return { stats, directCount, matchedCount };
}

function createFolderCard(f, total, { pos = 0, neg = 0 } = {}) {
  const card = el("div", "folder-card");
  card.dataset.rel = f.rel;
  card.title = `${f.rel}\n双击进入`;

  const isArchive = /\.(zip|rar|7z)$/i.test(f.name || "");
  const iconWrap = el("div", "folder-icon-wrap");
  iconWrap.innerHTML = isArchive
    ? '<svg viewBox="0 0 64 54" aria-hidden="true">' +
      '<rect x="6" y="8" width="52" height="40" rx="6" fill="#4c8dff" stroke="#2f66cc" stroke-width="1.6"/>' +
      '<path d="M6 19h52v5H6z" fill="#78b4ff" opacity=".85"/>' +
      '<rect x="28" y="10" width="8" height="22" rx="2" fill="#e6f0ff" opacity=".92"/>' +
      '<path d="M30 14h4v2h-4zm0 4h4v2h-4zm0 4h4v2h-4zm0 4h4v3h-4z" fill="#2f66cc"/>' +
      '</svg>'
    : '<svg viewBox="0 0 64 54" aria-hidden="true">' +
      '<path d="M4 15a5 5 0 0 1 5-5h13.5l5 6H55a5 5 0 0 1 5 5v23a5 5 0 0 1-5 5H9a5 5 0 0 1-5-5z" ' +
      'fill="#f2c14e" stroke="#cf9d2b" stroke-width="1.6" stroke-linejoin="round"/>' +
      '<path d="M4 21h56v5H4z" fill="#ffd97a" opacity=".85"/>' +
      '</svg>';

  const meta = el("div", "folder-meta");
  const name = el("div", "folder-name", f.name);
  name.textContent = f.name;
  name.title = f.name;
  const sub = el("div", "folder-sub", isArchive ? `压缩包 · ${total} 张图片` : `${total} 张图片`);
  meta.append(name, sub);

  card.append(iconWrap, meta);

  if (pos || neg) {
    const badges = el("div", "folder-badges");
    if (pos) {
      const b = el("span", "folder-badge pos", `正 ${pos}`);
      b.title = `已移动到正样本 ${pos} 张（含子文件夹）`;
      badges.appendChild(b);
    }
    if (neg) {
      const b = el("span", "folder-badge neg", `负 ${neg}`);
      b.title = `已移动到负样本 ${neg} 张（含子文件夹）`;
      badges.appendChild(b);
    }
    card.appendChild(badges);
  }
  if (tagFolderLastChild.get(state.folderPath || "") === f.rel) {
    card.classList.add("active");
  }
  card.addEventListener("click", () => {
    tagFolderLastChild.set(state.folderPath || "", f.rel);
    const grid = $("folderGrid");
    if (grid) {
      for (const elCard of grid.querySelectorAll(".folder-card.active")) elCard.classList.remove("active");
    }
    card.classList.add("active");
  });
  card.addEventListener("dblclick", () => goFolder(f.rel));
  return card;
}

const TAG_FOLDER_PS_KEY = "eh_tag_folder_page_size_v1";
const DEFAULT_TAG_FOLDER_PAGE_SIZE = 20;
const TAG_IMG_PS_KEY = "eh_tag_img_page_size_v1";
const DEFAULT_TAG_IMG_PAGE_SIZE = 60;

function clampPageSize(val, fallback) {
  const n = parseInt(val, 10);
  if (!Number.isFinite(n) || n < 1) return fallback;
  return Math.max(1, Math.min(500, n));
}

function loadTagFolderPageSize() {
  try {
    return clampPageSize(localStorage.getItem(TAG_FOLDER_PS_KEY), DEFAULT_TAG_FOLDER_PAGE_SIZE);
  } catch (e) {
    return DEFAULT_TAG_FOLDER_PAGE_SIZE;
  }
}

function saveTagFolderPageSize(val) {
  try {
    localStorage.setItem(TAG_FOLDER_PS_KEY, String(val));
  } catch (e) {}
}

function loadTagImgPageSize() {
  try {
    return clampPageSize(localStorage.getItem(TAG_IMG_PS_KEY), DEFAULT_TAG_IMG_PAGE_SIZE);
  } catch (e) {
    return DEFAULT_TAG_IMG_PAGE_SIZE;
  }
}

function saveTagImgPageSize(val) {
  try {
    localStorage.setItem(TAG_IMG_PS_KEY, String(val));
  } catch (e) {}
}

let tagFolderPage = 1;
const tagFolderPages = new Map();
const tagFolderLastChild = new Map();
let tagFolderScrollTarget = "";
let tagFolderPageSize = loadTagFolderPageSize();
let tagImgPage = 1;
let tagImgPageSize = loadTagImgPageSize();

function buildFolderPageNums(cur, total) {
  if (total <= 7) return Array.from({ length: total }, (_, i) => i + 1);
  const s = new Set([1, total, cur - 1, cur, cur + 1]);
  const arr = Array.from(s).filter((n) => n >= 1 && n <= total).sort((a, b) => a - b);
  const out = [];
  for (let i = 0; i < arr.length; i += 1) {
    if (i > 0 && arr[i] - arr[i - 1] > 1) out.push("…");
    out.push(arr[i]);
  }
  return out;
}

function renderFolderView() {
  const show = state.folders.length > 0 && !state.flat;
  $("folderNav").hidden = !show;
  const crumbs = $("folderCrumbs");
  const grid = $("folderGrid");
  const pager = $("folderPager");
  if (!show) {
    crumbs.innerHTML = "";
    grid.innerHTML = "";
    grid.hidden = true;
    if (pager) {
      pager.hidden = true;
      pager.classList.remove("stacked-above");
    }
    $("folderStat").textContent = "";
    return;
  }
  crumbs.innerHTML = "";
  const addCrumb = (label, rel, cur) => {
    const s = el("span", "crumb" + (cur ? " cur" : ""), label);
    s.title = rel || "根目录";
    if (!cur) s.addEventListener("click", () => goFolder(rel));
    crumbs.appendChild(s);
  };
  addCrumb("根目录", "", state.folderPath === "");
  const parts = state.folderPath.split("/").filter(Boolean);
  let acc = "";
  parts.forEach((p, i) => {
    crumbs.appendChild(el("span", "crumb-sep", "›"));
    acc = acc ? `${acc}/${p}` : p;
    addCrumb(p, acc, i === parts.length - 1);
  });
  $("folderUp").disabled = !state.folderPath;

  const filtering = state.searchMatches !== null;
  const { stats, directCount, matchedCount } = computeFolderStats();
  const kids = state.folders.filter(
    (f) => folderParent(f.rel) === state.folderPath && (!filtering || stats.has(f.rel)));
  const pages = Math.max(1, Math.ceil(kids.length / tagFolderPageSize));
  if (tagFolderScrollTarget) {
    const idx = kids.findIndex((f) => f.rel === tagFolderScrollTarget);
    if (idx >= 0) tagFolderPage = Math.floor(idx / tagFolderPageSize) + 1;
  }
  if (tagFolderPage > pages) tagFolderPage = pages;
  if (tagFolderPage < 1) tagFolderPage = 1;
  const start = (tagFolderPage - 1) * tagFolderPageSize;
  const pageKids = kids.slice(start, start + tagFolderPageSize);

  grid.innerHTML = "";
  for (const f of pageKids) {
    const counts = stats.get(f.rel);
    const total = (!filtering && f.total) || counts?.total || 0;
    grid.appendChild(createFolderCard(f, total, counts));
  }
  grid.hidden = kids.length === 0;
  if (pager) {
    pager.hidden = kids.length === 0;
    const imgPager = $("tagImgPager");
    pager.classList.toggle("stacked-above", !pager.hidden && Boolean(imgPager && !imgPager.hidden));
    if (kids.length > 0) {
      $("folderPrev").disabled = tagFolderPage <= 1;
      $("folderNext").disabled = tagFolderPage >= pages;
      $("folderPageInfo").textContent = `共 ${kids.length} 个文件夹 · 第 ${tagFolderPage}/${pages} 页`;
      const psEl = $("folderPageSize");
      if (psEl && document.activeElement !== psEl) psEl.value = String(tagFolderPageSize);
      const pagesEl = $("folderPages");
      pagesEl.innerHTML = "";
      for (const item of buildFolderPageNums(tagFolderPage, pages)) {
        if (item === "…") {
          pagesEl.appendChild(el("span", "samples-ellipsis", "…"));
        } else {
          const btn = el("button", "btn ghost small samples-page" + (item === tagFolderPage ? " active" : ""), String(item));
          btn.type = "button";
          btn.addEventListener("click", () => {
            if (item === tagFolderPage) return;
            tagFolderPage = item;
            renderFolderView();
          });
          pagesEl.appendChild(btn);
        }
      }
    }
  }
  const fStat = kids.length ? ` · ${kids.length} 个子文件夹` : "";
  const imageStat = filtering ? `筛选匹配 ${matchedCount} 张图片` : `${directCount} 张图片`;
  $("folderStat").textContent = `${state.folderPath || "根目录"}${fStat} · ${imageStat}`;
}

const tagDirBackStack = [];
const tagDirFwdStack = [];

function goFolder(rel, opts) {
  const prev = state.folderPath || "";
  const next = rel || "";
  if (next === prev) return;
  if (next && !state.folders.some((f) => f.rel === next)) return;
  if (!opts || !opts.fromHistory) {
    tagDirBackStack.push(prev);
    if (tagDirBackStack.length > 50) tagDirBackStack.shift();
    tagDirFwdStack.length = 0;
  }
  tagFolderPages.set(prev, tagFolderPage);
  tagFolderScrollTarget = "";
  if (next) {
    tagFolderLastChild.set(folderParent(next), next);
  }
  if (prev && (next === "" || prev.startsWith(next + "/"))) {
    const rest = next ? prev.slice(next.length + 1) : prev;
    const firstSeg = rest.split("/")[0];
    const childRel = next ? `${next}/${firstSeg}` : firstSeg;
    if (childRel) {
      tagFolderLastChild.set(next, childRel);
      tagFolderScrollTarget = childRel;
    }
  }
  state.folderPath = next;
  tagFolderPage = tagFolderPages.get(next) || 1;
  tagImgPage = 1;
  renderFolderView();
  applyFilterVisibility();
  clearSelection();
  if (tagFolderScrollTarget) {
    const targetRel = tagFolderScrollTarget;
    tagFolderScrollTarget = "";
    const fGrid = $("folderGrid");
    const activeCard = fGrid && Array.from(fGrid.querySelectorAll(".folder-card")).find((c) => c.dataset.rel === targetRel);
    if (activeCard) {
      requestAnimationFrame(() => activeCard.scrollIntoView({ block: "nearest", behavior: "smooth" }));
      return;
    }
  }
  const folderGrid = $("folderGrid");
  const grid = folderGrid.hidden ? $("grid") : folderGrid;
  const top = grid.getBoundingClientRect().top + window.scrollY - 120;
  window.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
}

function goFolderUp() {
  goFolder(folderParent(state.folderPath));
}

let folderRaf = 0;
function scheduleFolderRefresh() {
  if (folderRaf) return;
  folderRaf = requestAnimationFrame(() => {
    folderRaf = 0;
    renderFolderView();
  });
}

function bindFilterSearch(containers, button, search) {
  let timer;
  const run = () => {
    clearTimeout(timer);
    return search();
  };
  const queueTextSearch = (e) => {
    if (e.isComposing || !e.target.matches('input[type="text"], input:not([type])')) return;
    clearTimeout(timer);
    timer = setTimeout(run, 250);
  };
  button.addEventListener("click", run);
  for (const container of containers) {
    container.addEventListener("input", queueTextSearch);
    container.addEventListener("compositionend", queueTextSearch);
    container.addEventListener("change", (e) => {
      if (e.target.matches('select, input[type="checkbox"]')) run();
    });
    container.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || e.isComposing || e.keyCode === 229 || !e.target.matches("input, select")) return;
      e.preventDefault();
      run();
    });
  }
  return run;
}

function applyTagFilters() {
  state.tagFilter = {
    q: $("tagSearch").value.trim(),
    h: $("tfH").value,
    t: $("tfT").value,
    b: $("tfB").value,
    g: $("tfG").checked,
    fish: $("tfFish").value,
    hard: $("tfHard").checked,
    det: $("tfDet").checked,
    boxes: $("tfBoxes").value,
    negBoxes: $("tfNegBoxes").value,
  };
  state.searchMatches = isAnyFilterActive()
    ? new Set([...state.cards.values()].filter(cardMatchesAllFilters).map((st) => st.data.id))
    : null;
  tagFolderPage = 1;
  renderFolderView();
  applyFilterVisibility(true);
  updateBulk();
}

function setFilter(mode, search) {
  state.filter = (mode === "all" || state.filter === mode) ? "" : mode;
  search();
  const scope = scopedCards(true);
  if (!isAnyFilterActive()) {
    toast(`共 ${scope.length} 张图片`);
    return;
  }
  const n = scope.filter(inTagSearchResults).length;
  const label = state.filter ? FILTER_LABELS[state.filter] : "属性筛选";
  toast(`筛选：${label}（匹配 ${n} 张）`, n === 0);
}

function updateBulk() {
  const bar = $("bulkbar");
  const tfBar = $("tagFilterBar");
  const flatBtn = $("tagFlatBtn");
  const scope = scopedCards();
  const statsScope = scopedCards(true);
  bar.hidden = state.cards.size === 0;
  if (tfBar) tfBar.hidden = state.cards.size === 0;
  if (flatBtn) {
    flatBtn.classList.toggle("active", state.flat);
    flatBtn.textContent = state.flat ? "分层浏览" : "平铺全部";
  }
  $("selCount").textContent = `已选 ${state.selected.size}`;
  const statsSelectable = statsScope.filter((s) => !s.moved && !s.splitIgnored && !(s.data && s.data.split_ignored));
  const selectable = scope.filter((s) => !s.moved && !s.splitIgnored && !(s.data && s.data.split_ignored));
  // 置信度各档统计包含已复制卡片，与筛选结果保持一致
  const confPool = statsScope.filter(
    (s) => !s.data.skip || isUncertainSkip(s.data));
  const lowN = confPool.filter((s) => cardMatchesFilter(s, "low")).length;
  const midN = confPool.filter((s) => cardMatchesFilter(s, "mid")).length;
  const midHighN = confPool.filter((s) => cardMatchesFilter(s, "midhigh")).length;
  const confN = confPool.filter((s) => cardMatchesFilter(s, "conf")).length;
  // 无鞋/跳过统计同样包含已复制卡片，与筛选结果保持一致
  const skipN = statsScope.filter((s) => !!s.data.skip).length;
  const reviewN = statsScope.filter((s) => cardMatchesFilter(s, "review")).length;
  $("selectTodoBtn").textContent = `未操作（${statsSelectable.length}）`;
  $("selectLowBtn").textContent = `低置信样本 0-50%（${lowN}）`;
  $("selectMidBtn").textContent = `中置信样本 50-75%（${midN}）`;
  const midHighBtn = $("selectMidHighBtn");
  if (midHighBtn) midHighBtn.textContent = `中高置信样本 76-89%（${midHighN}）`;
  $("selectConfBtn").textContent = `高置信样本 ≥90%（${confN}）`;
  $("selectSkipBtn").textContent = `无鞋/跳过项（${skipN}）`;
  $("selectReviewBtn").textContent = `需人工识别（${reviewN}）`;
  $("filterAllBtn").textContent = `全部（${statsScope.length}）`;
  $("selectTodoBtn").classList.toggle("active", state.filter === "todo");
  $("selectLowBtn").classList.toggle("active", state.filter === "low");
  $("selectMidBtn").classList.toggle("active", state.filter === "mid");
  midHighBtn?.classList.toggle("active", state.filter === "midhigh");
  $("selectConfBtn").classList.toggle("active", state.filter === "conf");
  $("selectSkipBtn").classList.toggle("active", state.filter === "skip");
  $("selectReviewBtn").classList.toggle("active", state.filter === "review");
  $("filterAllBtn").classList.toggle("active", !state.filter);
  const visible = selectable.filter((s) => !s.el.classList.contains("filtered-out"));
  $("selectAll").checked = visible.length > 0
    && visible.every((s) => state.selected.has(s.data.id));
  updateMoveLog();
  const undoN = state.lastBatch.filter((id) => {
    const st = state.cards.get(id);
    return st && st.moved;
  }).length;
  const onTagPage = !$("tagPage") || !$("tagPage").hidden;
  $("floatBar").hidden = !onTagPage || state.cards.size === 0;
  $("floatCount").textContent = `已选 ${state.selected.size}`;
  $("floatPos").disabled = state.selected.size === 0;
  if ($("floatNeg")) $("floatNeg").disabled = state.selected.size === 0;
  if ($("floatBoxesToPos")) $("floatBoxesToPos").disabled = state.selected.size === 0;
  if ($("floatBoxesToNeg")) $("floatBoxesToNeg").disabled = state.selected.size === 0;
  $("floatUndo").disabled = undoN === 0;
  $("floatClearSel").disabled = state.selected.size === 0;
  $("floatUndo").textContent = undoN ? `撤回本次复制（${undoN}）` : "撤回本次复制";
}

window.syncFloatBarVisibility = function () {
  const fb = $("floatBar");
  if (!fb) return;
  const onTagPage = !$("tagPage") || !$("tagPage").hidden;
  fb.hidden = !onTagPage || state.cards.size === 0;
};

function updateCounts() {
  $("counts").innerHTML = `共 <b>${state.cards.size}</b> 张 · 有鞋 <b>${state.counts.pos}</b> · 无鞋 <b>${state.counts.skip}</b> · 待确认 <b>${state.counts.unc}</b>`;
}

function appendItems(items) {
  if (!items.length) return;
  mergeFoldersFromItems(items);
  const base = state.cards.size;
  const frag = document.createDocumentFragment();
  items.forEach((r, i) => {
    frag.appendChild(createCard(r, base + i + 1));
    state.counts[countBucket(r)] += 1;
  });
  $("grid").appendChild(frag);
  applyFilterVisibility();
  updateCounts();
  renderFolderView();
  updateBulk();
}

function renumberCards() {
  [...$("grid").querySelectorAll(".card")].forEach((el, i) => {
    const idxEl = el.querySelector(".card-head .idx");
    if (idxEl) idxEl.textContent = String(i + 1);
  });
}

function insertItemsAfter(afterId, items) {
  if (!items.length) return;
  const anchor = state.cards.get(afterId);
  const group = anchor ? (anchor.data.split_group || afterId) : null;
  if (anchor) anchor.data.split_group = group;
  const normalized = anchor ? items.map((r) => ({
    ...r,
    dir: anchor.data.dir || "",
    split_group: group,
  })) : items;
  mergeFoldersFromItems(normalized);
  const frag = document.createDocumentFragment();
  normalized.forEach((r) => {
    const card = createCard(r, 0);
    if (state.searchMatches?.has(afterId)) state.searchMatches.add(r.id);
    frag.appendChild(card);
    state.counts[countBucket(r)] += 1;
  });
  if (anchor) anchor.el.after(frag);
  else $("grid").appendChild(frag);
  applyFilterVisibility();
  renumberCards();
  updateCounts();
  renderFolderView();
  updateBulk();
}

function resetView() {
  stopPolling();
  stopReprocess();
  clearTimeout(historyTimer);
  state.jobId = null;
  state.stoppedJob = null;
  $("resumeBtn").hidden = true;
  $("grid").innerHTML = "";
  state.cards.clear();
  state.searchMatches = null;
  state.selected.clear();
  state.counts = { pos: 0, skip: 0, unc: 0 };
  state.movedPos = 0;
  state.movedNeg = 0;
  state.lastBatch = [];
  state.filter = "";
  state.folders = [];
  state.folderPath = "";
  tagFolderPages.clear();
  tagFolderLastChild.clear();
  tagDirBackStack.length = 0;
  tagDirFwdStack.length = 0;
  tagFolderScrollTarget = "";
  tagFolderPage = 1;
  tagImgPage = 1;
  renderFolderView();
  applyFilterVisibility();
  $("counts").textContent = "";
  $("bulkbar").hidden = true;
  $("floatBar").hidden = true;
  $("moveLog").innerHTML = "已复制正样本 <b>0</b> · 已复制负样本 <b>0</b>";
  $("selectTodoBtn").textContent = "未操作（0）";
  $("selectLowBtn").textContent = "低置信样本 0-50%（0）";
  $("selectMidBtn").textContent = "中置信样本 50-75%（0）";
  const midHighBtn = $("selectMidHighBtn");
  if (midHighBtn) midHighBtn.textContent = "中高置信样本 76-89%（0）";
  $("selectConfBtn").textContent = "高置信样本 ≥90%（0）";
  $("selectSkipBtn").textContent = "无鞋/跳过项（0）";
  $("selectReviewBtn").textContent = "需人工识别（0）";
  $("filterAllBtn").textContent = "全部（0）";
  copyProgressHide();
  $("progress").hidden = true;
  const fill = $("progressFill");
  fill.classList.remove("indeterminate");
  fill.style.width = "0%";
}

function stopPolling() {
  if (state.timer) { clearTimeout(state.timer); state.timer = null; }
  state.jobSeq += 1;
}

function finishJob(d, expectedJobId = undefined, expectedSeq = undefined) {
  if (expectedSeq !== undefined && expectedSeq !== state.jobSeq) return;
  if (expectedJobId !== undefined && state.jobId !== expectedJobId) return;
  stopPolling();
  state.jobId = null;
  state.busy = false;
  setBusy(false);
  if (d.warnings && d.warnings.length > state.shownWarns) {
    toast(d.warnings.slice(0, 2).join("；"), true);
    state.shownWarns = d.warnings.length;
  }
  if (d.status === "error") {
    $("progressText").textContent = "识别失败";
    $("statusText").textContent = "识别失败";
    toast(d.error || "识别失败", true);
    return;
  }
  if (d.status === "cancelled") {
    $("progress").hidden = true;
    $("statusText").textContent = "已取消";
    return;
  }
  if (!state.cards.size) {
    $("progress").hidden = true;
    $("statusText").textContent = "没有找到图片";
    toast("没有找到可识别的图片", true);
    return;
  }
  $("progressFill").classList.remove("indeterminate");
  $("progressFill").style.width = "100%";
  const secs = Number(d.elapsed || 0);
  const spent = secs > 0 ? `，总用时 ${secs.toFixed(1)} 秒` : "";
  $("progressText").textContent = `完成，共 ${state.cards.size} 张${spent}`;
  $("statusText").textContent = `识别完成：共 ${state.cards.size} 张${spent}`;
  syncHistory(300);
  setTimeout(() => { if (!state.busy) $("progress").hidden = true; }, 1600);
}

async function pollJob(jid = state.jobId, seq = state.jobSeq) {
  state.timer = null;
  if (!jid || state.jobId !== jid || seq !== state.jobSeq) return;
  let d;
  try {
    d = await api(`/api/job/${jid}?after=${state.offset}`);
  } catch (e) {
    if (state.jobId !== jid || seq !== state.jobSeq) return;
    finishJob({ status: "error", error: e.message, warnings: [] }, jid, seq);
    return;
  }
  if (state.jobId !== jid || seq !== state.jobSeq) return;
  if (!d.ok) {
    finishJob({ status: "error", error: d.error || "任务不存在", warnings: [] }, jid, seq);
    return;
  }
  const newItems = d.items || [];
  if (d.folders && d.folders.length
      && d.folders.length !== state.folders.length) {
    setFolders(d.folders);
  }
  if (newItems.length) {
    state.offset += newItems.length;
    appendItems(newItems);
  }
  progressUpdate(d);
  if (d.status === "running") {
    state.timer = setTimeout(() => pollJob(jid, seq), 180);
  } else {
    finishJob(d, jid, seq);
  }
}

async function startJob(url, opts, text, waiting = text) {
  if (state.busy) { toast("正在识别中，请稍候…", true); return; }
  const seq = state.jobSeq;
  setBusy(true);
  overlay(true, waiting);
  let d;
  try {
    d = await api(url, opts);
    if (!d.ok) throw new Error(d.error || "启动识别失败");
  } catch (e) {
    if (seq !== state.jobSeq) return;
    overlay(false);
    setBusy(false);
    toast(e.message, true);
    return;
  }
  if (seq !== state.jobSeq) return;
  overlay(false);
  resetView();
  state.jobId = d.job_id;
  state.offset = 0;
  state.shownWarns = 0;
  progressStart(text);
  $("statusText").textContent = text;
  pollJob(d.job_id, state.jobSeq);
}

async function doScan() {
  const path = $("folderPath").value.trim();
  if (!path) { toast("请先输入或选择文件夹", true); return; }
  await startJob("/api/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  }, "正在收集文件…");
}

async function doUpload() {
  const input = $("fileInput");
  if (!input.files || !input.files.length) return;
  if (state.busy) { toast("正在识别中，请稍候…", true); return; }
  const fd = new FormData();
  for (const f of input.files) fd.append("files", f);
  input.value = "";
  await startJob("/api/upload", { method: "POST", body: fd }, "文件已上传，正在解压 / 收集…", "上传中…");
}

const FP_I18N = {
  zh: {
    title: "选择文件夹", up: "上一级", go: "转到", pc: "此电脑",
    selected: "当前选择：", cancel: "取消", confirm: "选择此文件夹",
    empty: "该文件夹下没有子文件夹", notFound: "文件夹不存在",
    denied: "没有访问权限", loadFail: "读取文件夹失败",
  },
  zhTW: {
    title: "選擇資料夾", up: "上一層", go: "前往", pc: "本機",
    selected: "目前選擇：", cancel: "取消", confirm: "選擇此資料夾",
    empty: "此資料夾中沒有子資料夾", notFound: "資料夾不存在",
    denied: "沒有存取權限", loadFail: "讀取資料夾失敗",
  },
  ja: {
    title: "フォルダーの選択", up: "上へ", go: "移動", pc: "PC",
    selected: "選択中：", cancel: "キャンセル", confirm: "フォルダーの選択",
    empty: "サブフォルダーはありません", notFound: "フォルダーが見つかりません",
    denied: "アクセス権がありません", loadFail: "フォルダーを読み込めませんでした",
  },
  ko: {
    title: "폴더 선택", up: "위로", go: "이동", pc: "내 PC",
    selected: "선택:", cancel: "취소", confirm: "폴더 선택",
    empty: "하위 폴더가 없습니다", notFound: "폴더를 찾을 수 없습니다",
    denied: "액세스 권한이 없습니다", loadFail: "폴더를 읽지 못했습니다",
  },
  en: {
    title: "Select Folder", up: "Up", go: "Go", pc: "This PC",
    selected: "Selected: ", cancel: "Cancel", confirm: "Select Folder",
    empty: "No subfolders", notFound: "Folder not found",
    denied: "Access denied", loadFail: "Failed to read folder",
  },
};

const fpT = FP_I18N[(() => {
  const l = (navigator.language || "").toLowerCase();
  if (l.startsWith("zh-tw") || l.startsWith("zh-hk") || l.startsWith("zh-mo")) return "zhTW";
  if (l.startsWith("zh")) return "zh";
  if (l.startsWith("ja")) return "ja";
  if (l.startsWith("ko")) return "ko";
  return "en";
})()] || FP_I18N.en;

const fpState = { mode: "drives", current: "", parent: "", selected: "", drives: null, seq: 0, resolver: null };

function fpApplyText() {
  $("fpTitle").textContent = fpT.title;
  $("fpUp").title = fpT.up;
  $("fpGo").textContent = fpT.go;
  $("fpCancel").textContent = fpT.cancel;
  $("fpConfirm").textContent = fpT.confirm;
  $("fpLabel").textContent = fpT.selected;
}

function fpErrorText(code) {
  if (code === "denied") return fpT.denied;
  if (code === "not_found") return fpT.notFound;
  return fpT.loadFail;
}

function fpFormatSize(n) {
  if (!Number.isFinite(n) || n <= 0) return "";
  const gb = n / 1073741824;
  return gb >= 1024 ? (gb / 1024).toFixed(1) + " TB" : gb.toFixed(gb >= 100 ? 0 : 1) + " GB";
}

function fpSetSelected(path, shown) {
  fpState.selected = path || "";
  $("fpSel").textContent = fpState.selected || shown || fpT.pc;
}

function fpDriveName(dr) {
  return dr.label ? `${dr.label} (${dr.name})` : dr.name;
}

function fpNormPath(p) {
  let s = String(p || "").trim().replace(/\//g, "\\").toLowerCase();
  if (s.length > 3) s = s.replace(/\\+$/, "");
  return s;
}

function fpPathMatchesHighlight(rowPath, highlightPath) {
  const a = fpNormPath(rowPath);
  const b = fpNormPath(highlightPath);
  if (!a || !b) return false;
  if (a === b) return true;
  const prefix = a.endsWith("\\") ? a : (a + "\\");
  return b.startsWith(prefix);
}

function fpRow(name, value, onOpen, drive = false, size = "", highlighted = false) {
  const row = document.createElement("div");
  row.className = "folder-item" + (highlighted ? " last-visited" : "");
  const ic = document.createElement("span");
  ic.className = "fico" + (drive ? " drive" : "");
  const nm = document.createElement("span");
  nm.className = "fname";
  nm.textContent = name;
  row.append(ic, nm);
  if (size) {
    const sz = document.createElement("span");
    sz.className = "fsize";
    sz.textContent = size;
    row.appendChild(sz);
  }
  row.addEventListener("click", () => {
    for (const a of $("fpList").querySelectorAll(".folder-item.active, .folder-item.last-visited")) {
      a.classList.remove("active", "last-visited");
    }
    row.classList.add("active");
    fpSetSelected(value, fpState.current);
    $("fpConfirm").disabled = false;
  });
  row.addEventListener("dblclick", onOpen);
  return row;
}

async function fpRenderSide(activePath) {
  if (fpState.drives === null) {
    try {
      const d = await api("/api/fs/drives");
      fpState.drives = d.drives || [];
    } catch (e) {
      fpState.drives = [];
    }
  }
  const side = $("fpDrives");
  side.innerHTML = "";
  const pc = document.createElement("button");
  pc.type = "button";
  pc.textContent = fpT.pc;
  pc.classList.toggle("active", !activePath);
  pc.addEventListener("click", () => fpShowDrives(fpState.current));
  side.appendChild(pc);
  for (const dr of fpState.drives) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = fpDriveName(dr);
    b.title = dr.path;
    b.classList.toggle("active", !!activePath &&
      activePath.toLowerCase().startsWith(dr.path.toLowerCase()));
    b.addEventListener("click", () => fpNavigate(dr.path, fpState.current));
    side.appendChild(b);
  }
}

async function fpNavigate(path, highlightPath = "") {
  const target = (path || "").trim();
  if (!target) { fpShowDrives(highlightPath); return; }
  const seq = ++fpState.seq;
  let d;
  try {
    d = await api(`/api/fs/list?path=${encodeURIComponent(target)}`);
  } catch (e) {
    if (seq === fpState.seq) toast(e.message, true);
    return;
  }
  if (seq !== fpState.seq) return;
  if (!d.ok) {
    toast(fpErrorText(d.error), true);
    if (!fpState.current) fpShowDrives();
    return;
  }
  fpState.mode = "list";
  fpState.current = d.path;
  fpState.parent = d.parent || "";
  $("fpPath").value = d.path;
  fpSetSelected("", d.path);
  $("fpConfirm").disabled = false;
  try { localStorage.setItem("eh_last_folder", d.path); } catch (e) {}
  await fpRenderSide(d.path);
  const list = $("fpList");
  list.innerHTML = "";
  if (!d.dirs.length) {
    const em = document.createElement("div");
    em.className = "folder-empty";
    em.textContent = fpT.empty;
    list.appendChild(em);
    return;
  }
  let hiRow = null;
  for (const it of d.dirs) {
    const hi = !!highlightPath && fpPathMatchesHighlight(it.path, highlightPath);
    const row = fpRow(it.name, it.path, () => fpNavigate(it.path), false, "", hi);
    if (hi && !hiRow) hiRow = row;
    list.appendChild(row);
  }
  if (hiRow) requestAnimationFrame(() => hiRow.scrollIntoView({ block: "nearest" }));
}

async function fpShowDrives(highlightPath = "") {
  ++fpState.seq;
  fpState.mode = "drives";
  fpState.current = "";
  fpState.parent = "";
  $("fpPath").value = "";
  fpSetSelected("", "");
  $("fpConfirm").disabled = true;
  await fpRenderSide("");
  const list = $("fpList");
  list.innerHTML = "";
  if (!fpState.drives || !fpState.drives.length) {
    const em = document.createElement("div");
    em.className = "folder-empty";
    em.textContent = fpT.empty;
    list.appendChild(em);
    return;
  }
  let hiRow = null;
  for (const dr of fpState.drives) {
    const hi = !!highlightPath && fpPathMatchesHighlight(dr.path, highlightPath);
    const row = fpRow(fpDriveName(dr), dr.path, () => fpNavigate(dr.path), true, fpFormatSize(dr.free), hi);
    if (hi && !hiRow) hiRow = row;
    list.appendChild(row);
  }
  if (hiRow) requestAnimationFrame(() => hiRow.scrollIntoView({ block: "nearest" }));
}

function closeFolderPicker(value) {
  if ($("folderModal").hidden) return;
  $("folderModal").hidden = true;
  const r = fpState.resolver;
  fpState.resolver = null;
  if (r) r(value);
}

async function chooseFolder(initial) {
  if (fpState.resolver) return null;
  let start = (initial || "").trim();
  if (!start) {
    try { start = localStorage.getItem("eh_last_folder") || ""; } catch (e) {}
  }
  fpState.seq++;
  $("folderModal").hidden = false;
  $("fpSel").textContent = fpT.pc;
  $("fpPath").value = "";
  $("fpConfirm").disabled = true;
  const p = new Promise((resolve) => { fpState.resolver = resolve; });
  if (start) await fpNavigate(start);
  else await fpShowDrives();
  return p;
}

function fpDoConfirm() {
  const v = fpState.mode === "drives" ? fpState.selected : (fpState.selected || fpState.current);
  if (!v) return;
  try { localStorage.setItem("eh_last_folder", v); } catch (e) {}
  closeFolderPicker(v);
}

function fpDoUp() {
  if (fpState.mode !== "list") return;
  const fromPath = fpState.current;
  if (fpState.parent) fpNavigate(fpState.parent, fromPath);
  else fpShowDrives(fromPath);
}

function fpDoGo() {
  const v = $("fpPath").value.trim();
  if (v) fpNavigate(v);
  else fpShowDrives();
}

async function pickFolder() {
  if (state.busy) return;
  const p = await chooseFolder($("folderPath").value.trim());
  if (p) $("folderPath").value = p;
}

async function clearAll() {
  if (state.clearing) return;
  state.clearing = true;
  const btn = $("clearBtn");
  if (btn) btn.disabled = true;
  try {
    const d = await api("/api/clear", { method: "POST" });
    if (!d || d.ok === false) {
      throw new Error((d && d.error) || "清空失败");
    }
  } catch (e) {
    toast("清空失败：" + e.message, true);
    return;
  } finally {
    state.clearing = false;
    if (btn) btn.disabled = false;
  }
  stopPolling();
  stopReprocess();
  state.jobId = null;
  state.busy = false;
  setBusy(false);
  overlay(false);
  resetView();
  $("statusText").textContent = "就绪";
}

function fillRoots(s) {
  $("roots").textContent = `正样本：${s.pos_root} ｜ 负样本：${s.neg_root}`;
  $("roots").title = $("roots").textContent;
}

function closeSettings() {
  $("settingsModal").hidden = true;
  if (settingsScaleBackup !== null) {
    applyCardScale(settingsScaleBackup);
    settingsScaleBackup = null;
  }
}

function fillModelSelect(sel, names, current) {
  const list = Array.from(new Set((names || []).filter(Boolean)));
  if (current && !list.includes(current)) list.unshift(current);
  sel.innerHTML = "";
  for (const n of list) {
    const op = document.createElement("option");
    op.value = n;
    op.textContent = n;
    sel.appendChild(op);
  }
  if (current) sel.value = current;
}

async function loadModelOptions(dir, active) {
  const d = await api("/api/models/list?dir=" + encodeURIComponent(dir || ""));
  if (!d.ok) throw new Error(d.error || "读取模型列表失败");
  $("setModelsDir").value = d.dir;
  const act = active || d.active || {};
  fillModelSelect($("setGateModel"), d.models.gate, act.gate);
  fillModelSelect($("setAttrModel"), d.models.attr, act.attr);
  fillModelSelect($("setDetModel"), d.models.det, act.det);
}

async function reloadModelOptions() {
  try {
    await loadModelOptions($("setModelsDir").value.trim(), null);
  } catch (e) {
    toast("模型列表读取失败：" + e.message, true);
  }
}

async function openSettings() {
  if (state.busy) { toast("识别完成后才能修改设置", true); return; }
  try {
    const s = await api("/api/settings");
    $("setPos").value = s.pos_root;
    $("setNeg").value = s.neg_root;
    $("setThreshold").value = s.compress_threshold_mb;
    $("setMax").value = s.compress_max_mb;
    $("setApiToken").value = s.api_token || "";
    $("setModelsDir").value = s.models_dir || "";
    if ($("setAuthUser")) $("setAuthUser").value = s.auth_username || authState.username || "admin";
    if ($("setAuthCurPwd")) $("setAuthCurPwd").value = "";
    if ($("setAuthNewPwd")) $("setAuthNewPwd").value = "";
    if ($("setAuthConfirmPwd")) $("setAuthConfirmPwd").value = "";
    try {
      await loadModelOptions(s.models_dir || "", s.models || {});
    } catch (e) {
      toast("模型列表读取失败：" + e.message, true);
    }
    settingsScaleBackup = cardScale;
    applyCardScale(cardScale);
    $("settingsModal").hidden = false;
  } catch (e) {
    toast(e.message, true);
  }
}

async function pickSettingFolder(inputId) {
  const p = await chooseFolder($(inputId).value.trim());
  if (p) $(inputId).value = p;
}

async function saveSettings() {
  const pos = $("setPos").value.trim();
  const neg = $("setNeg").value.trim();
  const th = parseFloat($("setThreshold").value);
  const mx = parseFloat($("setMax").value);
  const modelsDir = $("setModelsDir").value.trim();
  const det = $("setDetModel").value;
  const gate = $("setGateModel").value;
  const attr = $("setAttrModel").value;
  if (!pos || !neg) { toast("正/负样本目录不能为空", true); return; }
  if (!(th > 0) || !(mx > 0)) { toast("压缩参数必须大于 0", true); return; }
  if (!modelsDir) { toast("模型目录不能为空", true); return; }
  if (!det || !gate || !attr) { toast("请选择门控/属性/检测器模型", true); return; }
  const btn = $("settingsSave");
  btn.disabled = true;
  overlay(true, "正在切换模型，请稍候…");
  try {
    const d = await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pos_root: pos, neg_root: neg,
        compress_threshold_mb: th, compress_max_mb: mx,
        models_dir: modelsDir, det, gate, attr,
      }),
    });
    if (!d.ok) { toast(d.error || "保存失败", true); return; }
    fillRoots(d);
    applyCardScale(cardScale, true);
    settingsScaleBackup = null;
    closeSettings();
    if (typeof refreshModelInfo === "function") refreshModelInfo();
    toast("设置已保存，模型已同步");
  } catch (e) {
    toast(e.message, true);
  } finally {
    btn.disabled = false;
    overlay(false);
  }
}

async function generateToken() {
  try {
    const d = await api("/api/token/generate", { method: "POST" });
    if (!d.ok) { toast(d.error || "生成失败", true); return; }
    $("setApiToken").value = d.api_token;
    toast("Token 已生成，旧 Token 已失效");
  } catch (e) {
    toast(e.message, true);
  }
}

async function copyToClipboard(text, okMsg = "已复制") {
  const v = String(text == null ? "" : text);
  if (!v) { toast("没有可复制的内容", true); return; }
  try {
    await navigator.clipboard.writeText(v);
    toast(okMsg);
  } catch (e) {
    // 非安全上下文（如局域网 HTTP）下 clipboard API 不可用，退回 execCommand
    const ta = document.createElement("textarea");
    ta.value = v;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    toast(okMsg);
  }
}

async function copyToken() {
  const v = $("setApiToken").value.trim();
  if (!v) { toast("尚未生成 Token", true); return; }
  try {
    await navigator.clipboard.writeText(v);
    toast("Token 已复制");
  } catch (e) {
    $("setApiToken").select();
    document.execCommand("copy");
    toast("Token 已复制");
  }
}

let savedReasons = [];

function renderReasons(list) {
  savedReasons = list.slice();
  if (!$("reason").value.trim() && savedReasons.length) {
    $("reason").value = savedReasons[0];
  }
  if (!$("reasonMenu").hidden) reasonComboRender();
}

async function loadReasons() {
  try {
    const d = await api("/api/reasons");
    renderReasons(d.reasons || []);
  } catch (e) {}
}

const reasonCombo = { items: [], active: -1, nav: false };

function reasonComboOptions(all = false) {
  if (all) return savedReasons.slice();
  const q = $("reason").value.trim().toLowerCase();
  return savedReasons.filter((r) => !q || r.toLowerCase().includes(q));
}

function reasonComboRender(all = false) {
  const menu = $("reasonMenu");
  menu.innerHTML = "";
  reasonCombo.items = reasonComboOptions(all);
  reasonCombo.active = reasonCombo.items.length ? 0 : -1;
  reasonCombo.nav = false;
  if (!reasonCombo.items.length) {
    const em = document.createElement("div");
    em.className = "combo-empty";
    em.textContent = "没有匹配项，可直接输入";
    menu.appendChild(em);
  } else {
    reasonCombo.items.forEach((r, i) => {
      const item = document.createElement("div");
      item.className = "combo-item" + (i === reasonCombo.active ? " active" : "");
      item.textContent = r;
      item.addEventListener("mousedown", (e) => e.preventDefault());
      item.addEventListener("click", () => reasonComboPick(i));
      menu.appendChild(item);
    });
  }
  menu.hidden = false;
}

function reasonComboClose() {
  $("reasonMenu").hidden = true;
  reasonCombo.active = -1;
  reasonCombo.nav = false;
}

function reasonComboPick(i) {
  if (i < 0 || i >= reasonCombo.items.length) return;
  $("reason").value = reasonCombo.items[i];
  reasonComboClose();
}

function reasonComboMove(delta) {
  if ($("reasonMenu").hidden) { reasonComboRender(true); reasonCombo.nav = true; return; }
  const n = reasonCombo.items.length;
  if (!n) return;
  reasonCombo.nav = true;
  reasonCombo.active = (reasonCombo.active + delta + n) % n;
  const menu = $("reasonMenu");
  [...menu.querySelectorAll(".combo-item")].forEach((el, i) => {
    el.classList.toggle("active", i === reasonCombo.active);
  });
  const act = menu.querySelector(".combo-item.active");
  if (act) act.scrollIntoView({ block: "nearest" });
}

function reasonRow(value = "") {
  const row = document.createElement("div");
  row.className = "reason-item";
  const idx = document.createElement("span");
  idx.className = "reason-idx";
  const inp = document.createElement("input");
  inp.className = "reason-item-input";
  inp.value = value;
  inp.placeholder = "输入原因";
  inp.maxLength = 100;
  const del = document.createElement("button");
  del.type = "button";
  del.className = "btn ghost small";
  del.textContent = "删除";
  del.addEventListener("click", () => {
    row.remove();
    renumberReasonRows();
  });
  row.append(idx, inp, del);
  return row;
}

function renumberReasonRows() {
  const rows = $("reasonRows").querySelectorAll(".reason-item");
  rows.forEach((row, i) => {
    row.querySelector(".reason-idx").textContent = String(i + 1);
  });
}

function addReasonRow(value = "") {
  const row = reasonRow(value);
  $("reasonRows").appendChild(row);
  renumberReasonRows();
  return row;
}

function openReasonConfig() {
  reasonComboClose();
  const box = $("reasonRows");
  box.innerHTML = "";
  for (const r of savedReasons) addReasonRow(r);
  if (!savedReasons.length) addReasonRow();
  $("reasonModal").hidden = false;
  const first = box.querySelector(".reason-item-input");
  if (first) first.focus();
}

function closeReasonConfig() {
  $("reasonModal").hidden = true;
}

async function saveReasons() {
  const list = [...$("reasonRows").querySelectorAll(".reason-item-input")]
    .map((i) => i.value.trim()).filter(Boolean);
  try {
    const d = await api("/api/reasons", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reasons: list }),
    });
    if (!d.ok) { toast(d.error || "保存失败", true); return; }
    renderReasons(d.reasons || []);
    closeReasonConfig();
    toast("负样本原因已保存");
  } catch (e) {
    toast(e.message, true);
  }
}

async function init() {
  loadCardScale();
  $("pickBtn").addEventListener("click", pickFolder);
  $("scanBtn").addEventListener("click", doScan);
  $("stopBtn").addEventListener("click", forceStop);
  $("resumeBtn").addEventListener("click", resumeJob);
  $("clearBtn").addEventListener("click", clearAll);
  $("fileInput").addEventListener("change", doUpload);
  $("folderPath").addEventListener("keydown", (e) => { if (e.key === "Enter") doScan(); });
  $("selectAll").addEventListener("change", (e) => {
    for (const st of state.cards.values()) {
      if (st.moved || st.splitIgnored || (st.data && st.data.split_ignored) || st.el.classList.contains("filtered-out")) continue;
      st.chk.checked = e.target.checked;
      st.el.classList.toggle("selected", e.target.checked);
      if (e.target.checked) state.selected.add(st.data.id);
      else state.selected.delete(st.data.id);
    }
    updateBulk();
    syncHistory();
  });
  $("folderUp").addEventListener("click", goFolderUp);
  if ($("folderPrev")) {
    $("folderPrev").addEventListener("click", () => {
      if (tagFolderPage <= 1) return;
      tagFolderPage -= 1;
      renderFolderView();
    });
  }
  if ($("folderNext")) {
    $("folderNext").addEventListener("click", () => {
      tagFolderPage += 1;
      renderFolderView();
    });
  }
  if ($("folderPageSize")) {
    const fps = $("folderPageSize");
    fps.value = String(tagFolderPageSize);
    const applyTagFolderPs = () => {
      const next = clampPageSize(fps.value, DEFAULT_TAG_FOLDER_PAGE_SIZE);
      tagFolderPageSize = next;
      fps.value = String(next);
      saveTagFolderPageSize(next);
      tagFolderPage = 1;
      renderFolderView();
    };
    fps.addEventListener("change", applyTagFolderPs);
    fps.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); applyTagFolderPs(); }
    });
  }
  if ($("tagImgPrev")) {
    $("tagImgPrev").addEventListener("click", () => {
      if (tagImgPage <= 1) return;
      tagImgPage -= 1;
      applyFilterVisibility();
      updateBulk();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }
  if ($("tagImgNext")) {
    $("tagImgNext").addEventListener("click", () => {
      tagImgPage += 1;
      applyFilterVisibility();
      updateBulk();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }
  if ($("tagImgJump")) {
    const tj = $("tagImgJump");
    const doTagJump = () => {
      const n = parseInt(tj.value, 10);
      if (!Number.isFinite(n) || n < 1) return;
      tagImgPage = n;
      applyFilterVisibility();
      updateBulk();
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
    tj.addEventListener("change", doTagJump);
    tj.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); doTagJump(); }
    });
  }
  if ($("tagImgPageSize")) {
    const ips = $("tagImgPageSize");
    ips.value = String(tagImgPageSize);
    const applyTagImgPs = () => {
      const next = clampPageSize(ips.value, DEFAULT_TAG_IMG_PAGE_SIZE);
      tagImgPageSize = next;
      ips.value = String(next);
      saveTagImgPageSize(next);
      tagImgPage = 1;
      applyFilterVisibility();
      updateBulk();
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
    ips.addEventListener("change", applyTagImgPs);
    ips.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); applyTagImgPs(); }
    });
  }
  if ($("tfH")) fillAttrSelect($("tfH"), "h", ATTR_TEXT.all, { skip: true, wood: true });
  if ($("tfT")) fillAttrSelect($("tfT"), "t", ATTR_TEXT.all, { skip: true });
  if ($("tfB")) fillAttrSelect($("tfB"), "b", ATTR_TEXT.all, { skip: true });
  if ($("tfFish")) fillAttrSelect($("tfFish"), "fish", ATTR_TEXT.all, { skip: true });
  if ($("tfBoxes")) fillBoxCountSelect($("tfBoxes"), "pos");
  if ($("tfNegBoxes")) fillBoxCountSelect($("tfNegBoxes"), "neg");
  const searchTag = bindFilterSearch([$("tagFilterBar")], $("tagSearchBtn"), applyTagFilters);
  if ($("tagFlatBtn")) {
    $("tagFlatBtn").addEventListener("click", () => {
      state.flat = !state.flat;
      renderFolderView();
      applyFilterVisibility(true);
      updateBulk();
    });
  }
  if ($("tagFilterReset")) {
    $("tagFilterReset").addEventListener("click", () => {
      if ($("tagSearch")) $("tagSearch").value = "";
      for (const id of ["tfH", "tfT", "tfB", "tfFish", "tfBoxes", "tfNegBoxes"]) {
        if ($(id)) $(id).value = "";
      }
      for (const id of ["tfG", "tfHard", "tfDet"]) {
        if ($(id)) $(id).checked = false;
      }
      searchTag();
    });
  }
  $("bulkPos").addEventListener("click", () => bulkMove("auto"));
  if ($("bulkNeg")) $("bulkNeg").addEventListener("click", () => bulkMove("negative"));
  $("selectTodoBtn").addEventListener("click", () => setFilter("todo", searchTag));
  $("selectLowBtn").addEventListener("click", () => setFilter("low", searchTag));
  $("selectMidBtn").addEventListener("click", () => setFilter("mid", searchTag));
  $("selectMidHighBtn")?.addEventListener("click", () => setFilter("midhigh", searchTag));
  $("selectConfBtn").addEventListener("click", () => setFilter("conf", searchTag));
  $("selectSkipBtn").addEventListener("click", () => setFilter("skip", searchTag));
  $("selectReviewBtn").addEventListener("click", () => setFilter("review", searchTag));
  $("filterAllBtn").addEventListener("click", () => setFilter("all", searchTag));
  fillAttrSelect($("bulkH"), "h", ATTR_TEXT.keep, { skip: true, wood: true });
  fillAttrSelect($("bulkT"), "t", ATTR_TEXT.keep, { skip: true });
  fillAttrSelect($("bulkFish"), "fish", ATTR_TEXT.keep, { skip: true });
  for (const b of bulkCBoxes()) {
    b.addEventListener("change", () => {
      if (b.checked) {
        for (const o of bulkCBoxes()) {
          if (o !== b) o.checked = false;
        }
        // 一字带自动联动非鱼嘴
        if (b.value === "一字带") $("bulkFish").value = "0";
      }
      applyBulkTag("c");
    });
  }
  $("bulkFish").addEventListener("change", () => applyBulkTag("f"));
  $("bulkH").addEventListener("change", () => { syncBulkWood(); applyBulkTag("h"); });
  $("bulkT").addEventListener("change", () => applyBulkTag("t"));
  if ($("floatBoxesToPos")) $("floatBoxesToPos").addEventListener("click", () => bulkConvertBoxes("pos"));
  if ($("floatBoxesToNeg")) $("floatBoxesToNeg").addEventListener("click", () => bulkConvertBoxes("neg"));
  $("floatPos").addEventListener("click", () => bulkMove("auto"));
  if ($("floatNeg")) $("floatNeg").addEventListener("click", () => bulkMove("negative"));
  $("floatUndo").addEventListener("click", undoLastBatch);
  $("floatClearSel").addEventListener("click", clearSelection);
  if ($("floatingNavDock")) {
    const dock = $("floatingNavDock");
    const POS_KEY = "eh_scroll_top_pos_v1";
    const clampPos = (x, y) => {
      const w = dock.offsetWidth || 44;
      const h = dock.offsetHeight || 138;
      const pad = 6;
      return {
        x: Math.max(pad, Math.min(window.innerWidth - w - pad, x)),
        y: Math.max(pad, Math.min(window.innerHeight - h - pad, y)),
      };
    };
    const applyPos = (x, y) => {
      const p = clampPos(x, y);
      dock.classList.add("custom-pos");
      dock.style.left = `${Math.round(p.x)}px`;
      dock.style.top = `${Math.round(p.y)}px`;
      dock.style.right = "auto";
      return p;
    };
    try {
      const saved = JSON.parse(localStorage.getItem(POS_KEY) || "null");
      if (saved && Number.isFinite(saved.x) && Number.isFinite(saved.y)) {
        applyPos(saved.x, saved.y);
      }
    } catch (_) {}

    let dragStart = null;
    let moved = false;
    dock.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      const rect = dock.getBoundingClientRect();
      dragStart = {
        pid: ev.pointerId,
        sx: ev.clientX,
        sy: ev.clientY,
        bx: rect.left,
        by: rect.top,
      };
      moved = false;
    });
    window.addEventListener("pointermove", (ev) => {
      if (!dragStart || ev.pointerId !== dragStart.pid) return;
      const dx = ev.clientX - dragStart.sx;
      const dy = ev.clientY - dragStart.sy;
      if (!moved && Math.hypot(dx, dy) > 4) {
        moved = true;
        dock.classList.add("dragging");
      }
      if (moved) {
        applyPos(dragStart.bx + dx, dragStart.by + dy);
      }
    });
    const finishDrag = (ev) => {
      if (!dragStart || ev.pointerId !== dragStart.pid) return;
      dock.classList.remove("dragging");
      if (moved) {
        const rect = dock.getBoundingClientRect();
        try {
          localStorage.setItem(POS_KEY, JSON.stringify({ x: Math.round(rect.left), y: Math.round(rect.top) }));
        } catch (_) {}
      }
      dragStart = null;
    };
    window.addEventListener("pointerup", finishDrag);
    window.addEventListener("pointercancel", finishDrag);

    const tagDirBack = () => {
      while (tagDirBackStack.length) {
        const target = tagDirBackStack.pop();
        if (target === (state.folderPath || "")) continue;
        if (target && !state.folders.some((f) => f.rel === target)) continue;
        tagDirFwdStack.push(state.folderPath || "");
        if (tagDirFwdStack.length > 50) tagDirFwdStack.shift();
        goFolder(target, { fromHistory: true });
        return;
      }
      toast("没有可返回的上一个目录");
    };
    const tagDirForward = () => {
      while (tagDirFwdStack.length) {
        const target = tagDirFwdStack.pop();
        if (target === (state.folderPath || "")) continue;
        if (target && !state.folders.some((f) => f.rel === target)) continue;
        tagDirBackStack.push(state.folderPath || "");
        if (tagDirBackStack.length > 50) tagDirBackStack.shift();
        goFolder(target, { fromHistory: true });
        return;
      }
      toast("没有可还原的目录");
    };
    const triggerDirHistory = (dir) => {
      const samplesPage = $("samplesPage");
      const tagPage = $("tagPage");
      if (samplesPage && !samplesPage.hidden) {
        if (dir === "back" && typeof window.samplesDirBack === "function") window.samplesDirBack();
        else if (dir === "forward" && typeof window.samplesDirForward === "function") window.samplesDirForward();
        return;
      }
      if (!tagPage || !tagPage.hidden) {
        if (dir === "back") tagDirBack();
        else tagDirForward();
        return;
      }
      toast("当前页面没有目录历史");
    };

    $("scrollTopBtn")?.addEventListener("click", (ev) => {
      if (moved) {
        ev.preventDefault();
        moved = false;
        return;
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    $("floatBackBtn")?.addEventListener("click", (ev) => {
      if (moved) {
        ev.preventDefault();
        moved = false;
        return;
      }
      triggerDirHistory("back");
    });
    $("floatNextBtn")?.addEventListener("click", (ev) => {
      if (moved) {
        ev.preventDefault();
        moved = false;
        return;
      }
      triggerDirHistory("forward");
    });
    window.addEventListener("resize", () => {
      if (!dock.classList.contains("custom-pos")) return;
      const rect = dock.getBoundingClientRect();
      applyPos(rect.left, rect.top);
    });
  }
  $("settingsBtn").addEventListener("click", openSettings);
  $("historyBtn").addEventListener("click", openHistory);
  $("historyBg").addEventListener("click", () => { $("historyModal").hidden = true; });
  $("historyClose").addEventListener("click", () => { $("historyModal").hidden = true; });
  $("settingsBg").addEventListener("click", closeSettings);
  $("settingsCancel").addEventListener("click", closeSettings);
  $("settingsSave").addEventListener("click", saveSettings);
  $("genToken").addEventListener("click", generateToken);
  $("copyToken").addEventListener("click", copyToken);
  $("authForm")?.addEventListener("submit", submitAuthForm);
  $("logoutBtn")?.addEventListener("click", doLogout);
  $("saveAuthBtn")?.addEventListener("click", saveAuthCredentials);
  $("setPosPick").addEventListener("click", () => pickSettingFolder("setPos"));
  $("setNegPick").addEventListener("click", () => pickSettingFolder("setNeg"));
  $("setModelsDirPick").addEventListener("click", async () => {
    await pickSettingFolder("setModelsDir");
    await reloadModelOptions();
  });
  $("setModelsDir").addEventListener("change", reloadModelOptions);
  $("setCardScale").addEventListener("input", (e) => applyCardScale(e.target.value));
  fpApplyText();
  $("folderBg").addEventListener("click", () => closeFolderPicker(null));
  $("fpCancel").addEventListener("click", () => closeFolderPicker(null));
  $("fpConfirm").addEventListener("click", fpDoConfirm);
  $("fpUp").addEventListener("click", fpDoUp);
  $("fpGo").addEventListener("click", fpDoGo);
  $("fpPath").addEventListener("keydown", (e) => { if (e.key === "Enter") fpDoGo(); });
  $("reasonCfgBtn").addEventListener("click", openReasonConfig);
  $("reasonBg").addEventListener("click", closeReasonConfig);
  $("reasonCancel").addEventListener("click", closeReasonConfig);
  $("reasonSave").addEventListener("click", saveReasons);
  $("reasonAddRow").addEventListener("click", () => {
    addReasonRow("").querySelector("input").focus();
  });
  const reasonInput = $("reason");
  reasonInput.addEventListener("focus", () => reasonComboRender(true));
  reasonInput.addEventListener("click", () => {
    if ($("reasonMenu").hidden) reasonComboRender(true);
  });
  reasonInput.addEventListener("input", () => {
    if (!$("reasonMenu").hidden) reasonComboRender(false);
  });
  reasonInput.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); reasonComboMove(1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); reasonComboMove(-1); }
    else if (e.key === "Enter" && !$("reasonMenu").hidden) {
      if (reasonCombo.nav) { e.preventDefault(); reasonComboPick(reasonCombo.active); }
      else reasonComboClose();
    } else if (e.key === "Escape" && !$("reasonMenu").hidden) {
      e.stopPropagation();
      reasonComboClose();
    } else if (e.key === "Tab") {
      reasonComboClose();
    }
  });
  $("reasonToggle").addEventListener("click", () => {
    if ($("reasonMenu").hidden) { reasonInput.focus(); reasonComboRender(true); }
    else reasonComboClose();
  });
  document.addEventListener("mousedown", (e) => {
    if (!e.target.closest("#reasonCombo")) reasonComboClose();
  });
  $("conflictOverwrite").addEventListener("click", () => closeConflict("overwrite"));
  $("conflictSkip").addEventListener("click", () => closeConflict("skip"));
  $("conflictCancel").addEventListener("click", () => closeConflict("cancel"));
  $("conflictBg").addEventListener("click", () => closeConflict("cancel"));
  $("modalBg").addEventListener("click", () => { $("modal").hidden = true; resetZoom(); });
  $("modalSplitBtn").addEventListener("click", () => splitPerson(state.modalId, "viewer"));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if ($("authOverlay") && !$("authOverlay").hidden) return;
      if (!$("folderModal").hidden) { closeFolderPicker(null); return; }
      if (!$("reasonModal").hidden) { closeReasonConfig(); return; }
      if (!$("conflictModal").hidden) { closeConflict("cancel"); return; }
      $("modal").hidden = true;
      closeSettings();
      $("historyModal").hidden = true;
      resetZoom();
    }
  });
  initModalZoom();
  await checkAuthOnBoot();
}

init();
