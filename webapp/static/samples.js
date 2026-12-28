/* 样本管理：浏览 / 筛选 / 编辑 / 删除 / 正负样本互转（依赖 app.js 的 api / toast） */
(function () {
  "use strict";

  const IMAGE_PS_KEY = "eh_samples_image_page_size_v1";
  const FOLDER_PS_KEY = "eh_samples_folder_page_size_v1";
  const DEFAULT_PAGE_SIZE = 60;
  const DEFAULT_FOLDER_PAGE_SIZE = 20;

  function clampPs(val, fallback) {
    const n = parseInt(val, 10);
    if (!Number.isFinite(n) || n < 1) return fallback;
    return Math.max(1, Math.min(500, n));
  }
  function loadPs(key, fallback) {
    try {
      return clampPs(localStorage.getItem(key), fallback);
    } catch (e) {
      return fallback;
    }
  }
  function savePs(key, val) {
    try {
      localStorage.setItem(key, String(val));
    } catch (e) {}
  }

  const S = {
    kind: "pos", page: 1, pages: 1, total: 0, pageSize: loadPs(IMAGE_PS_KEY, DEFAULT_PAGE_SIZE),
    folderPage: 1, folderPages: new Map(), folderLastChild: new Map(), scrollToFolder: "", lastFlatPage: 1,
    dirBackStack: [], dirFwdStack: [],
    folderPageSize: loadPs(FOLDER_PS_KEY, DEFAULT_FOLDER_PAGE_SIZE),
    search: "", filters: new URLSearchParams(), dir: "", flat: false, folders: [], folderTotal: 0, matchedTotal: 0,
    reasons: [], items: [], sel: new Set(), cur: null,
  };
  const V = { on: false, scale: 1, tx: 0, ty: 0, drag: null };

  const byId = (id) => document.getElementById(id);
  let loadSeq = 0;
  const boxViews = new Map();
  let boxRaf = 0;
  let boxRO = null;
  let sdWrapEl = null;

  function mk(tag, cls, text) {
    const d = document.createElement(tag);
    if (cls) d.className = cls;
    if (text !== undefined && text !== null) d.textContent = text;
    return d;
  }

  function fillTri(sel, placeholder) {
    if (!sel) return;
    sel.innerHTML = "";
    [["", placeholder], ["1", "是"], ["0", "否"]].forEach(([v, t]) => {
      const op = document.createElement("option");
      op.value = v;
      op.textContent = t;
      sel.appendChild(op);
    });
  }

  function selVal(sel, emptyVal) {
    return sel.value === "" ? emptyVal : Number(sel.value);
  }

  function imgUrl(rel, thumb) {
    return "/api/samples/img?kind=" + encodeURIComponent(S.kind) +
      "&rel=" + encodeURIComponent(rel) + (thumb ? "&thumb=1" : "");
  }

  async function postJson(url, body) {
    return api(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  /* ---------- 列表 ---------- */

  function readFilters() {
    const p = new URLSearchParams();
    const q = byId("samplesSearch").value.trim();
    if (q) p.set("q", q);
    if (S.kind === "pos") {
      if (byId("sfH").value !== "") p.set("h", byId("sfH").value);
      if (byId("sfT").value !== "") p.set("t", byId("sfT").value);
      if (byId("sfB").value !== "") p.set("b", byId("sfB").value);
      if (byId("sfG").checked) p.set("g", "1");
      if (byId("sfFish").value !== "") p.set("fish", byId("sfFish").value);
      if (byId("sfHard").checked) p.set("hard", "1");
      if (byId("sfDet").checked) p.set("det_hard", "1");
    } else {
      if (byId("sfReason").value) p.set("reason", byId("sfReason").value);
      const path = byId("sfPath").value.trim();
      if (path) p.set("path", path);
      if (byId("sfNegHard").checked) p.set("hard", "1");
    }
    const boxV = byId("sfBoxes").value;
    if (boxV !== "") p.set("boxes", boxV);
    const negBoxEl = byId("sfNegBoxes");
    if (S.kind === "pos" && negBoxEl && negBoxEl.value !== "") {
      p.set("neg_boxes", negBoxEl.value);
    }
    return p;
  }

  function buildQuery() {
    const p = new URLSearchParams(S.filters);
    p.set("kind", S.kind);
    p.set("page", String(S.page));
    p.set("page_size", String(S.pageSize));
    p.set("search", S.search || "new");
    if (S.flat) p.set("flat", "1");
    else if (S.dir) p.set("dir", S.dir);
    return p.toString();
  }

  function searchSamples() {
    S.filters = readFilters();
    S.search = "";
    S.page = 1;
    S.folderPage = 1;
    S.lastFlatPage = 1;
    return load();
  }

  async function load() {
    const seq = ++loadSeq;
    const grid = byId("samplesGrid");
    grid.innerHTML = "";
    grid.appendChild(mk("div", "samples-empty", "加载中…"));
    let data;
    try {
      data = await api("/api/samples/list?" + buildQuery());
    } catch (e) {
      if (seq !== loadSeq) return;
      grid.innerHTML = "";
      grid.appendChild(mk("div", "samples-empty", "加载失败：" + e.message));
      toast("样本列表加载失败：" + e.message, true);
      return;
    }
    if (seq !== loadSeq) return;
    S.search = data.search || "";
    S.items = data.items || [];
    S.total = data.total || 0;
    S.page = data.page || 1;
    S.pages = data.pages || 1;
    S.dir = data.dir !== undefined ? data.dir : S.dir;
    S.flat = data.flat !== undefined ? Boolean(data.flat) : S.flat;
    S.folders = data.folders || [];
    S.folderTotal = data.folder_total !== undefined ? data.folder_total : S.folders.length;
    S.matchedTotal = data.matched_total !== undefined ? data.matched_total : S.total;
    S.reasons = data.reasons || [];
    const flatBtn = byId("samplesFlatBtn");
    if (flatBtn) {
      flatBtn.classList.toggle("active", S.flat);
      flatBtn.textContent = S.flat ? "分层浏览" : "平铺全部";
    }
    syncReasonOptions();
    syncBoxOptions(data.box_max);
    updateTabs(data.pos_total, data.neg_total);
    render();
  }

  function updateTabs(posTotal, negTotal) {
    byId("samplesTabPos").textContent = "正样本" + (posTotal !== undefined ? "（" + posTotal + "）" : "");
    byId("samplesTabNeg").textContent = "负样本" + (negTotal !== undefined ? "（" + negTotal + "）" : "");
    updateCount();
  }

  function updateCount() {
    const countText = (!S.flat && (S.folders.length || S.dir))
      ? ("当前目录 " + S.total + " 张 · 匹配共 " + S.matchedTotal + " 张 · 每页 " + S.pageSize)
      : ("共 " + S.total + " 条 · 每页 " + S.pageSize);
    byId("samplesCount").textContent = countText;
  }

  function syncReasonOptions() {
    const sel = byId("sfReason");
    const cur = sel.value;
    sel.innerHTML = "";
    const all = document.createElement("option");
    all.value = "";
    all.textContent = "全部";
    sel.appendChild(all);
    const reasons = cur && !S.reasons.includes(cur) ? [...S.reasons, cur] : S.reasons;
    for (const r of reasons) {
      const op = document.createElement("option");
      op.value = r;
      op.textContent = r;
      sel.appendChild(op);
    }
    if (cur) sel.value = cur;
  }

  function syncBoxOptions(max) {
    const lab = byId("sfBoxesLabel");
    if (lab) lab.textContent = S.kind === "neg" ? "负框数量" : "正框数量";
    const negWrap = byId("sfNegBoxesWrap");
    if (negWrap) negWrap.hidden = S.kind !== "pos";
    fillBoxCountSelect(byId("sfBoxes"), S.kind, { max });
  }

  function drawBoxes(view) {
    const { img, cv, wrap, it } = view;
    const w = wrap.clientWidth, h = wrap.clientHeight;
    if (!w || !h) return;
    if (cv.width !== w) cv.width = w;
    if (cv.height !== h) cv.height = h;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    const boxes = it.boxes_norm || [];
    const negBoxes = (S.kind === "pos" ? (it.neg_boxes_norm || []) : []);
    if (!boxes.length && !negBoxes.length) return;
    const nw = img.naturalWidth || 0, nh = img.naturalHeight || 0;
    if (!nw || !nh) return;
    const s = Math.min(w / nw, h / nh);
    const dw = nw * s, dh = nh * s;
    const ox = (w - dw) / 2, oy = (h - dh) / 2;
    for (const b of boxes) {
      const x = ox + b[0] * dw, y = oy + b[1] * dh;
      const bw = (b[2] - b[0]) * dw, bh = (b[3] - b[1]) * dh;
      if (S.kind === "neg") {
        ctx.save();
        ctx.shadowColor = "rgba(0,0,0,.85)";
        ctx.shadowBlur = 3;
        ctx.fillStyle = "rgba(255,43,214,.20)";
        ctx.strokeStyle = "#ff2bd6";
        ctx.lineWidth = 2.5;
        ctx.fillRect(x, y, bw, bh);
        ctx.strokeRect(x, y, bw, bh);
        ctx.restore();
      } else {
        ctx.fillStyle = "rgba(46,204,113,.14)";
        ctx.strokeStyle = "rgba(70,240,140,.95)";
        ctx.lineWidth = 2;
        ctx.fillRect(x, y, bw, bh);
        ctx.strokeRect(x, y, bw, bh);
      }
    }
    if (negBoxes.length) {
      ctx.save();
      ctx.setLineDash([5, 3]);
      ctx.shadowColor = "rgba(0,0,0,.85)";
      ctx.shadowBlur = 3;
      for (const b of negBoxes) {
        const x = ox + b[0] * dw, y = oy + b[1] * dh;
        const bw = (b[2] - b[0]) * dw, bh = (b[3] - b[1]) * dh;
        ctx.fillStyle = "rgba(255,43,214,.20)";
        ctx.strokeStyle = "#ff2bd6";
        ctx.lineWidth = 2.5;
        ctx.fillRect(x, y, bw, bh);
        ctx.strokeRect(x, y, bw, bh);
      }
      ctx.restore();
    }
  }

  function scheduleBoxes() {
    if (boxRaf) return;
    boxRaf = requestAnimationFrame(() => {
      boxRaf = 0;
      for (const v of boxViews.values()) drawBoxes(v);
    });
  }

  function dirParent(rel) {
    if (!rel) return "";
    const i = rel.lastIndexOf("/");
    return i < 0 ? "" : rel.slice(0, i);
  }

  function goDir(dir, opts) {
    const prev = S.dir || "";
    const next = dir || "";
    if ((!opts || !opts.fromHistory) && next !== prev) {
      S.dirBackStack.push(prev);
      if (S.dirBackStack.length > 50) S.dirBackStack.shift();
      S.dirFwdStack.length = 0;
    }
    if (S.flat) {
      S.lastFlatPage = S.page;
    } else {
      S.folderPages.set(prev, S.folderPage);
    }
    S.scrollToFolder = "";
    if (next) {
      S.folderLastChild.set(dirParent(next), next);
    }
    if (prev && (next === "" || prev.startsWith(next + "/"))) {
      const rest = next ? prev.slice(next.length + 1) : prev;
      const firstSeg = rest.split("/")[0];
      const childDir = next ? (next + "/" + firstSeg) : firstSeg;
      if (childDir) {
        S.folderLastChild.set(next, childDir);
        S.scrollToFolder = childDir;
      }
    }
    S.dir = next;
    if (S.flat) {
      S.page = S.lastFlatPage || 1;
    } else {
      S.page = 1;
      S.folderPage = S.folderPages.get(S.dir) || 1;
    }
    closeDetail();
    load();
  }

  window.samplesDirBack = () => {
    while (S.dirBackStack.length) {
      const target = S.dirBackStack.pop();
      if (target === (S.dir || "")) continue;
      S.dirFwdStack.push(S.dir || "");
      if (S.dirFwdStack.length > 50) S.dirFwdStack.shift();
      goDir(target, { fromHistory: true });
      return;
    }
    if (typeof toast === "function") toast("没有可返回的上一个目录");
  };

  window.samplesDirForward = () => {
    while (S.dirFwdStack.length) {
      const target = S.dirFwdStack.pop();
      if (target === (S.dir || "")) continue;
      S.dirBackStack.push(S.dir || "");
      if (S.dirBackStack.length > 50) S.dirBackStack.shift();
      goDir(target, { fromHistory: true });
      return;
    }
    if (typeof toast === "function") toast("没有可还原的目录");
  };

  function folderPageNums(cur, total) {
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

  function renderFolders() {
    const nav = byId("samplesFolderNav");
    const crumbs = byId("samplesCrumbs");
    const upBtn = byId("samplesFolderUp");
    const stat = byId("samplesFolderStat");
    const fGrid = byId("samplesFolderGrid");
    const fPager = byId("samplesFolderPager");
    if (!nav || !crumbs || !fGrid) return;

    const showNav = !S.flat && (S.folders.length > 0 || Boolean(S.dir));
    nav.hidden = !showNav;
    if (showNav) {
      upBtn.disabled = !S.dir;
      crumbs.innerHTML = "";
      const parts = S.dir ? S.dir.split("/").filter(Boolean) : [];
      const rootBtn = mk("button", "samples-crumb" + (parts.length ? "" : " current"), "根目录");
      rootBtn.type = "button";
      if (parts.length) rootBtn.addEventListener("click", () => goDir(""));
      crumbs.appendChild(rootBtn);
      let acc = "";
      parts.forEach((seg, idx) => {
        crumbs.appendChild(mk("span", "samples-crumb-sep", "/"));
        acc = acc ? acc + "/" + seg : seg;
        const target = acc;
        const isLast = idx === parts.length - 1;
        const btn = mk("button", "samples-crumb" + (isLast ? " current" : ""), seg);
        btn.type = "button";
        if (!isLast) btn.addEventListener("click", () => goDir(target));
        crumbs.appendChild(btn);
      });
      if (stat) {
        const sParts = [];
        if (S.folders.length) sParts.push(S.folders.length + " 个子文件夹");
        sParts.push("直属 " + S.total + " 张");
        stat.textContent = sParts.join(" · ");
      }
    }

    fGrid.innerHTML = "";
    const showFolders = !S.flat && S.folders.length > 0;
    fGrid.hidden = !showFolders;
    if (fPager) fPager.hidden = !showFolders;
    if (showFolders) {
      const ps = clampPs(S.folderPageSize, DEFAULT_FOLDER_PAGE_SIZE);
      const pages = Math.max(1, Math.ceil(S.folders.length / ps));
      const activeChild = S.folderLastChild.get(S.dir || "") || "";
      if (S.scrollToFolder) {
        const idx = S.folders.findIndex((f) => (f.dir !== undefined ? f.dir : f.path) === S.scrollToFolder);
        if (idx >= 0) S.folderPage = Math.floor(idx / ps) + 1;
      }
      if (S.folderPage > pages) S.folderPage = pages;
      if (S.folderPage < 1) S.folderPage = 1;
      const start = (S.folderPage - 1) * ps;
      const slice = S.folders.slice(start, start + ps);
      let scrollCard = null;
      for (const f of slice) {
        const fDir = f.dir !== undefined ? f.dir : f.path;
        const card = mk("button", "samples-folder-card" + (activeChild && fDir === activeChild ? " active" : ""));
        card.type = "button";
        card.appendChild(mk("span", "samples-folder-icon", "📁"));
        const meta = mk("div", "samples-folder-meta");
        meta.appendChild(mk("div", "samples-folder-name", f.name));
        meta.appendChild(mk("div", "samples-folder-count", f.count + " 张图片"));
        card.appendChild(meta);
        card.addEventListener("click", () => goDir(fDir));
        fGrid.appendChild(card);
        if (S.scrollToFolder && fDir === S.scrollToFolder) scrollCard = card;
      }
      if (S.scrollToFolder) {
        S.scrollToFolder = "";
        if (scrollCard) requestAnimationFrame(() => scrollCard.scrollIntoView({ block: "nearest", behavior: "smooth" }));
      }
      if (fPager) {
        byId("samplesFolderPrev").disabled = S.folderPage <= 1;
        byId("samplesFolderNext").disabled = S.folderPage >= pages;
        byId("samplesFolderPageInfo").textContent = `共 ${S.folders.length} 个文件夹 · 第 ${S.folderPage}/${pages} 页`;
        const fps = byId("samplesFolderPageSize");
        if (fps && document.activeElement !== fps) fps.value = String(ps);
        const pagesEl = byId("samplesFolderPages");
        pagesEl.innerHTML = "";
        for (const item of folderPageNums(S.folderPage, pages)) {
          if (item === "…") {
            pagesEl.appendChild(mk("span", "samples-ellipsis", "…"));
          } else {
            const btn = mk("button", "btn ghost small samples-page" + (item === S.folderPage ? " active" : ""), String(item));
            btn.type = "button";
            btn.addEventListener("click", () => {
              if (item === S.folderPage) return;
              S.folderPage = item;
              renderFolders();
            });
            pagesEl.appendChild(btn);
          }
        }
      }
    }
  }

  function render() {
    renderFolders();
    const grid = byId("samplesGrid");
    if (boxRO) {
      boxRO.disconnect();
      if (sdWrapEl) boxRO.observe(sdWrapEl);
    }
    grid.innerHTML = "";
    boxViews.clear();
    if (!S.items.length && (!S.folders.length || S.flat)) {
      grid.appendChild(mk("div", "samples-empty", "没有匹配的样本"));
    }
    for (const it of S.items) grid.appendChild(cardFor(it));

    renderPager();
    updateSel();
    requestAnimationFrame(scheduleBoxes);
  }

  function renderPager() {
    const box = byId("samplesPages");
    box.innerHTML = "";
    const cur = S.page, pages = S.pages;
    const nums = [1, cur - 2, cur - 1, cur, cur + 1, cur + 2, pages]
      .filter((n) => n >= 1 && n <= pages);
    const uniq = [...new Set(nums)].sort((a, b) => a - b);
    let last = 0;
    for (const n of uniq) {
      if (n - last > 1) box.appendChild(mk("span", "samples-ellipsis", "…"));
      const b = mk("button", "btn ghost small samples-page" +
        (n === cur ? " active" : ""), String(n));
      b.addEventListener("click", () => {
        if (n === S.page) return;
        S.page = n;
        load();
      });
      box.appendChild(b);
      last = n;
    }
    const pagerEl = byId("samplesPager");
    if (pagerEl) {
      // 分层预览且当前目录只有子文件夹、没有直属图片时，隐藏多余的图片分页条
      const hideImgPager = !S.flat && S.folders.length > 0 && S.total === 0;
      pagerEl.hidden = hideImgPager;
    }
    byId("samplesPageInfo").textContent =
      "第 " + cur + " / " + pages + " 页 · 共 " + S.total + " 条";
    byId("samplesPrev").disabled = cur <= 1;
    byId("samplesNext").disabled = cur >= pages;
    const jump = byId("samplesJump");
    jump.max = String(pages);
    jump.value = "";
  }

  function jumpPage() {
    const box = byId("samplesJump");
    let n = parseInt(box.value, 10);
    if (!n) return;
    n = Math.max(1, Math.min(S.pages, n));
    S.page = n;
    load();
  }

  function cardFor(it) {
    const pos = S.kind === "pos";
    const card = mk("div", "samples-card" + (S.sel.has(it.rel) ? " selected" : ""));

    const thumb = mk("div", "samples-thumb");
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = it.name;
    img.src = imgUrl(it.rel, true);
    thumb.appendChild(img);
    const boxCv = document.createElement("canvas");
    boxCv.className = "samples-boxes";
    thumb.appendChild(boxCv);
    if (boxRO) boxRO.observe(thumb);
    boxViews.set(it.rel, { img, cv: boxCv, wrap: thumb, card, it });
    img.addEventListener("load", scheduleBoxes);
    if (img.complete) setTimeout(scheduleBoxes, 0);
    const cnt = it.box_count || 0;
    const negCnt = pos ? (it.neg_boxes_norm || []).length : 0;
    if (pos && negCnt > 0) {
      const cw = mk("div", "box-counts");
      cw.appendChild(mk("div", "box-count" + (cnt ? "" : " zero"), "正" + cnt));
      cw.appendChild(mk("div", "box-count neg", "负" + negCnt));
      thumb.appendChild(cw);
    } else if (!pos) {
      thumb.appendChild(mk("div", "box-count" + (cnt ? " neg" : " zero"), "负" + cnt));
    } else {
      thumb.appendChild(mk("div", "box-count" + (cnt ? "" : " zero"), "正" + cnt));
    }
    if (!it.exists) thumb.appendChild(mk("span", "samples-missing", "文件缺失"));
    const drawBtn = mk("button", "draw-btn", "画框");
    drawBtn.title = "编辑画框";
    drawBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openBoxFor(it);
    });
    thumb.appendChild(drawBtn);
    let clickTimer = null;
    thumb.addEventListener("click", () => {
      clearTimeout(clickTimer);
      clickTimer = setTimeout(() => {
        openViewer(it.rel);
      }, 220);
    });
    thumb.addEventListener("dblclick", (e) => {
      e.preventDefault();
      e.stopPropagation();
      clearTimeout(clickTimer);
      openBoxFor(it);
    });
    card.appendChild(thumb);

    const body = mk("div", "samples-card-body");
    const saveBtn = mk("button", "btn primary small", "保存");
    const markDirty = () => { saveBtn.classList.add("dirty"); };

    if (pos) {
      const row1 = mk("div", "samples-card-row");
      const hSel = document.createElement("select");
      const tSel = document.createElement("select");
      const bSel = document.createElement("select");
      fillAttrSelect(hSel, "h", ATTR_TEXT.skip, { numeric: true });
      fillAttrSelect(tSel, "t", ATTR_TEXT.skip, { numeric: true });
      fillAttrSelect(bSel, "b", ATTR_TEXT.skip, { numeric: true });
      hSel.value = it.attr.h >= 0 ? String(it.attr.h) : "";
      tSel.value = it.attr.t >= 0 ? String(it.attr.t) : "";
      bSel.value = it.attr.b >= 0 ? String(it.attr.b) : "";
      hSel.title = "跟高"; tSel.title = "透明"; bSel.title = "鞋型";
      hSel.addEventListener("change", markDirty);
      tSel.addEventListener("change", markDirty);
      row1.append(hSel, tSel, bSel);

      const row2 = mk("div", "samples-card-checks");
      const mkCheck = (text, checked) => {
        const lab = mk("label", "sf-check");
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = Boolean(checked);
        lab.append(cb, document.createTextNode(text));
        return [lab, cb];
      };
      const bIdx = it.attr.b;
      let fish = it.attr.fish;
      if (bIdx === 0 && fish !== 1) fish = 0;
      const [fishLab, fishCb] = mkCheck("鱼嘴", fish === 1);
      const [nonFishLab, nonFishCb] = mkCheck("非鱼嘴", fish === 0);
      const [gLab, gCb] = mkCheck("木履", it.attr.g === 1);
      const [hardLab, hardCb] = mkCheck("人工标签", !!it.hard_example);
      const [detLab, detCb] = mkCheck("人工画框", !!it.det_hard_example);

      bSel.addEventListener("change", () => {
        if (bSel.value === "0") {
          fishCb.checked = false;
          nonFishCb.checked = true;
        }
        markDirty();
      });
      fishCb.addEventListener("change", () => {
        if (fishCb.checked) {
          nonFishCb.checked = false;
          if (bSel.value === "0") bSel.value = "";
        }
        markDirty();
      });
      nonFishCb.addEventListener("change", () => {
        if (nonFishCb.checked) fishCb.checked = false;
        markDirty();
      });
      gCb.addEventListener("change", markDirty);
      hardCb.addEventListener("change", markDirty);
      detCb.addEventListener("change", markDirty);
      row2.append(fishLab, nonFishLab, gLab, hardLab, detLab);

      saveBtn.addEventListener("click", async () => {
        const bVal = selVal(bSel, -1);
        let fishVal = fishCb.checked ? 1 : (nonFishCb.checked ? 0 : -1);
        if (bVal === 0) fishVal = 0;
        const payload = {
          kind: "pos",
          rels: [it.rel],
          attr: {
            h: selVal(hSel, -1),
            t: selVal(tSel, -1),
            b: bVal,
            fish: fishVal,
            g: gCb.checked ? 1 : 0,
          },
          hard_example: hardCb.checked,
          det_hard_example: detCb.checked,
        };
        saveBtn.disabled = true;
        try {
          const result = await postJson("/api/samples/update", payload);
          if (!result.updated) throw new Error("样本不存在或已被移动");
          applySavedSamples(payload.kind, result);
          toast("已保存");
        } catch (e) {
          toast("保存失败：" + e.message, true);
        } finally {
          saveBtn.disabled = false;
        }
      });

      body.append(row1, row2);
    } else {
      const reasonInput = document.createElement("input");
      reasonInput.className = "samples-card-reason";
      reasonInput.placeholder = "负样本原因";
      reasonInput.value = it.reason || "";
      reasonInput.addEventListener("input", markDirty);

      const row2 = mk("div", "samples-card-checks");
      const hardLab = mk("label", "sf-check");
      const hardCb = document.createElement("input");
      hardCb.type = "checkbox";
      hardCb.checked = !!it.hard_example;
      hardCb.addEventListener("change", markDirty);
      hardLab.append(hardCb, document.createTextNode("人工标签"));
      row2.append(hardLab);

      saveBtn.addEventListener("click", async () => {
        const payload = {
          kind: "neg",
          rels: [it.rel],
          hard_example: hardCb.checked,
          reason: reasonInput.value,
        };
        saveBtn.disabled = true;
        try {
          const result = await postJson("/api/samples/update", payload);
          if (!result.updated) throw new Error("样本不存在或已被移动");
          applySavedSamples(payload.kind, result);
          toast("已保存");
        } catch (e) {
          toast("保存失败：" + e.message, true);
        } finally {
          saveBtn.disabled = false;
        }
      });

      body.append(reasonInput, row2);
    }

    const actions = mk("div", "samples-card-actions");
    const convBtn = mk("button", "btn ghost small", pos ? "转负" : "转正");
    convBtn.addEventListener("click", () => convertSamples([it.rel]));
    const delBtn = mk("button", "btn red small", "删除");
    delBtn.addEventListener("click", () => deleteSamples([it.rel]));
    actions.append(saveBtn, convBtn, delBtn);
    body.appendChild(actions);
    card.appendChild(body);

    const selBar = mk("div", "samples-selectbar");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "samples-check";
    cb.checked = S.sel.has(it.rel);
    cb.addEventListener("change", () => toggleSel(it.rel, cb.checked));
    selBar.appendChild(cb);
    const selName = mk("span", "samples-name", it.name);
    selName.title = it.rel;
    selBar.appendChild(selName);
    const copyBtn = mk("button", "copy-name-btn", "复制");
    copyBtn.title = "复制文件名";
    copyBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      copyToClipboard(it.name, "文件名已复制");
    });
    selBar.appendChild(copyBtn);
    selBar.addEventListener("click", (e) => {
      if (e.target === cb) return;
      cb.checked = !cb.checked;
      toggleSel(it.rel, cb.checked);
    });
    card.appendChild(selBar);
    return card;
  }

  function toggleSel(rel, on) {
    if (on) S.sel.add(rel);
    else S.sel.delete(rel);
    renderSelectionClasses();
    updateSel();
  }

  function refreshSampleCard(it) {
    const view = boxViews.get(it.rel);
    if (!view || view.it !== it || !view.card.isConnected) return;
    if (boxRO) boxRO.unobserve(view.wrap);
    view.card.replaceWith(cardFor(it));
    scheduleBoxes();
  }

  function applySavedSamples(kind, result) {
    if (S.kind !== kind) return;
    for (const saved of result.items || []) {
      const it = boxViews.get(saved.rel)?.it;
      if (!it) continue;
      Object.assign(it, saved);
      refreshSampleCard(it);
    }
  }

  function removeSampleCards(kind, rels) {
    if (S.kind !== kind || !rels.length) return;
    const removed = new Set(rels);
    const grid = byId("samplesGrid");
    for (const rel of removed) {
      S.sel.delete(rel);
      const view = boxViews.get(rel);
      if (!view) continue;
      if (boxRO) boxRO.unobserve(view.wrap);
      view.card.remove();
      boxViews.delete(rel);
    }
    if (S.cur && removed.has(S.cur.rel)) closeDetail();
    const before = S.items.length;
    S.items = S.items.filter((it) => !removed.has(it.rel));
    const count = before - S.items.length;
    if (count && !S.items.length && !grid.children.length) {
      grid.appendChild(mk("div", "samples-empty", "本页没有样本"));
    }
    S.total = Math.max(0, S.total - count);
    S.matchedTotal = Math.max(0, S.matchedTotal - count);
    updateCount();
    renderPager();
    updateSel();
  }

  function renderSelectionClasses() {
    const cards = byId("samplesGrid").querySelectorAll(".samples-card");
    let i = 0;
    for (const c of cards) {
      const it = S.items[i++];
      if (!it) break;
      c.classList.toggle("selected", S.sel.has(it.rel));
      const cb = c.querySelector(".samples-check");
      if (cb) cb.checked = S.sel.has(it.rel);
    }
  }

  function updateSel() {
    const all = byId("samplesAll");
    const picked = S.items.filter((it) => S.sel.has(it.rel)).length;
    all.checked = picked > 0 && picked === S.items.length;
    all.indeterminate = picked > 0 && picked < S.items.length;
    const n = S.sel.size;
    byId("samplesSelInfo").textContent = "已选 " + n;
    byId("samplesBatchCount").textContent = "已选 " + n;
    byId("samplesBatch").hidden = n === 0;
  }

  /* ---------- 详情 ---------- */

  function openDetail(it) {
    S.cur = it;
    const pos = S.kind === "pos";
    byId("sdName").textContent = it.name;
    byId("sdRel").textContent = it.rel;
    byId("sdImg").src = imgUrl(it.rel, true);
    byId("sdTags").textContent = "标签：" + (it.tags.join(" · ") || "—") +
      " · 框数 " + it.box_count + " · " + (it.updated_at || "无更新时间");
    byId("sdPosFields").hidden = !pos;
    byId("sdNegFields").hidden = pos;
    if (pos) {
      byId("sdH").value = it.attr.h >= 0 ? String(it.attr.h) : "";
      byId("sdT").value = it.attr.t >= 0 ? String(it.attr.t) : "";
      byId("sdB").value = it.attr.b >= 0 ? String(it.attr.b) : "";
      const bIdx = it.attr.b;
      let fish = it.attr.fish;
      if (bIdx === 0 && fish !== 1) fish = 0;  // 一字带自动联动非鱼嘴
      byId("sdFish").checked = fish === 1;
      byId("sdNonFish").checked = fish === 0;
      byId("sdG").checked = it.attr.g === 1;
      byId("sdHard").checked = !!it.hard_example;
      byId("sdDet").checked = !!it.det_hard_example;
    } else {
      byId("sdNegHard").checked = !!it.hard_example;
      byId("sdReason").value = it.reason || "";
    }
    byId("sdConvert").textContent = pos ? "互转为负样本" : "互转为正样本";
    byId("samplesDetail").hidden = false;
    requestAnimationFrame(drawDetailBoxes);
  }

  function closeDetail() {
    S.cur = null;
    byId("samplesDetail").hidden = true;
    drawDetailBoxes();
  }

  function drawDetailBoxes() {
    const img = byId("sdImg");
    const cv = byId("sdBoxes");
    if (!img || !cv) return;
    const w = img.clientWidth, h = img.clientHeight;
    if (!S.cur || !w || !h) {
      cv.width = 0; cv.height = 0;
      cv.style.width = "0px"; cv.style.height = "0px";
      return;
    }
    cv.style.left = img.offsetLeft + "px";
    cv.style.top = img.offsetTop + "px";
    cv.style.width = w + "px";
    cv.style.height = h + "px";
    if (cv.width !== w) cv.width = w;
    if (cv.height !== h) cv.height = h;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    for (const b of (S.cur.boxes_norm || [])) {
      const x = b[0] * w, y = b[1] * h;
      const bw = (b[2] - b[0]) * w, bh = (b[3] - b[1]) * h;
      ctx.fillStyle = "rgba(46,204,113,.14)";
      ctx.strokeStyle = "rgba(70,240,140,.95)";
      ctx.lineWidth = 2;
      ctx.fillRect(x, y, bw, bh);
      ctx.strokeRect(x, y, bw, bh);
    }
  }

  function openBoxFor(it) {
    if (!window.openSampleBoxEditor) { toast("画框编辑器未加载", true); return; }
    const idx = S.items.findIndex((x) => x.rel === it.rel);
    const kind = S.kind;
    window.openSampleBoxEditor({
      kind,
      items: S.items,
      index: idx < 0 ? 0 : idx,
      onSaved: refreshSampleCard,
      onConverted: (rel) => removeSampleCards(kind, [rel]),
    });
  }

  /* ---------- 全屏图片查看器（滚轮缩放 / 拖拽 / 双击复位） ---------- */

  function svApply() {
    byId("svImg").style.transform =
      "translate(" + V.tx + "px," + V.ty + "px) scale(" + V.scale + ")";
    byId("svZoomInfo").textContent = Math.round(V.scale * 100) + "%";
  }

  function openViewer(rel, kindOverride) {
    if (!rel) return;
    const url = kindOverride
      ? "/api/samples/img?kind=" + encodeURIComponent(kindOverride) + "&rel=" + encodeURIComponent(rel)
      : imgUrl(rel, true);
    if (!kindOverride && window.openImageModal) {
      window.openImageModal(url, { showSplit: false });
      return;
    }
    V.on = true; V.scale = 1; V.tx = 0; V.ty = 0; V.drag = null;
    byId("svName").textContent = (kindOverride ? (kindOverride === "pos" ? "[正] " : "[负] ") : "") + rel;
    byId("svImg").src = url;
    byId("samplesViewer").hidden = false;
    svApply();
  }

  function closeViewer() {
    if (window.closeImageModal) window.closeImageModal();
    V.on = false; V.drag = null;
    const sv = byId("samplesViewer");
    if (sv) sv.hidden = true;
    const svImg = byId("svImg");
    if (svImg) svImg.src = "";
  }

  function svZoomAt(factor, cx, cy) {
    const r = byId("svStage").getBoundingClientRect();
    const px = cx - r.left - r.width / 2;
    const py = cy - r.top - r.height / 2;
    const ns = Math.max(0.2, Math.min(8, V.scale * factor));
    const k = ns / V.scale;
    V.tx = px - (px - V.tx) * k;
    V.ty = py - (py - V.ty) * k;
    V.scale = ns;
    svApply();
  }

  async function saveDetail() {
    const it = S.cur;
    if (!it) return;
    const payload = { kind: S.kind, rels: [it.rel] };
    if (S.kind === "pos") {
      const bVal = selVal(byId("sdB"), -1);
      let fish = byId("sdFish").checked ? 1
        : (byId("sdNonFish").checked ? 0 : -1);
      if (bVal === 0) fish = 0;  // 一字带自动联动非鱼嘴
      payload.attr = {
        h: selVal(byId("sdH"), -1),
        t: selVal(byId("sdT"), -1),
        b: bVal,
        fish,
        g: byId("sdG").checked ? 1 : 0,
      };
      payload.hard_example = byId("sdHard").checked;
      payload.det_hard_example = byId("sdDet").checked;
    } else {
      payload.hard_example = byId("sdNegHard").checked;
      payload.reason = byId("sdReason").value;
    }
    try {
      const result = await postJson("/api/samples/update", payload);
      if (!result.updated) throw new Error("样本不存在或已被移动");
      applySavedSamples(payload.kind, result);
      toast("已保存");
      if (S.cur === it) openDetail(it);
    } catch (e) {
      toast("保存失败：" + e.message, true);
    }
  }

  /* ---------- 批量操作 ---------- */

  function batchPayload() {
    const rels = Array.from(S.sel);
    const payload = { kind: S.kind, rels };
    let changed = false;
    if (S.kind === "pos") {
      const attr = {};
      for (const [id, key] of [["batchH", "h"], ["batchT", "t"], ["batchB", "b"],
                               ["batchFish", "fish"], ["batchG", "g"]]) {
        const v = byId(id).value;
        if (v !== "") { attr[key] = Number(v); changed = true; }
      }
      if (Object.keys(attr).length) {
        // 一字带与鱼嘴互斥：同一批设置一字带时联动非鱼嘴
        if (attr.b === 0) attr.fish = 0;
        payload.attr = attr;
      }
      const hard = byId("batchHard").value;
      if (hard !== "") { payload.hard_example = hard === "1"; changed = true; }
      const det = byId("batchDet").value;
      if (det !== "") { payload.det_hard_example = det === "1"; changed = true; }
    } else {
      const reason = byId("batchReason").value.trim();
      if (reason) { payload.reason = reason; changed = true; }
      const hard = byId("batchNegHard").value;
      if (hard !== "") { payload.hard_example = hard === "1"; changed = true; }
    }
    return changed ? payload : null;
  }

  function bindBatchRetry(title, failedItems, execRetry) {
    if (typeof window.ehShowBatchRetry !== "function") return;
    window.ehShowBatchRetry(title, failedItems || [], async (retryRels) => {
      const r2 = await execRetry(retryRels);
      bindBatchRetry(title, (r2 && r2.failed_items) || [], execRetry);
    });
  }

  async function applyBatch() {
    if (!S.sel.size) return;
    const payload = batchPayload();
    if (!payload) {
      toast("请先选择要修改的标签字段", true);
      return;
    }
    try {
      const r = await postJson("/api/samples/update", payload);
      applySavedSamples(payload.kind, r);
      toast("已更新 " + r.updated + " 条" + (r.tx_id ? "（可在回收站恢复）" : ""));
      bindBatchRetry("批量更新标签", r.failed_items || [], async (retryRels) => {
        const r2 = await postJson("/api/samples/update", { ...payload, rels: retryRels });
        applySavedSamples(payload.kind, r2);
        toast("重试完成：更新 " + r2.updated + " 条");
        return r2;
      });
      S.sel.clear();
      renderSelectionClasses();
      updateSel();
    } catch (e) {
      toast("批量更新失败：" + e.message, true);
    }
  }

  async function convertSamples(rels) {
    if (!rels.length) return;
    const from = S.kind === "pos" ? "正样本" : "负样本";
    const to = S.kind === "pos" ? "负样本" : "正样本";
    if (!(await window.ehConfirm(
      "确定将 " + rels.length + " 个样本从「" + from + "」转为「" + to + "」？\n文件会移动到对应目录，并同步两侧 tags.json / tags.csv。",
      { title: "转换样本类型", tone: "warn", okText: "确认转换" }
    ))) return;
    const reqKind = S.kind;
    const reqTo = S.kind === "pos" ? "neg" : "pos";
    try {
      const r = await postJson("/api/samples/convert",
        { kind: reqKind, rels, to: reqTo });
      removeSampleCards(reqKind, [...(r.removed_rels || []), ...(r.missing || [])]);
      toast("已互转 " + r.converted + " 条" +
        (r.missing && r.missing.length ? "，缺失 " + r.missing.length + " 条" : "") +
        (r.failed && r.failed.length ? "，失败 " + r.failed.length + " 条" : ""));
      bindBatchRetry("批量正负互转", r.failed_items || [], async (retryRels) => {
        const r2 = await postJson("/api/samples/convert", { kind: reqKind, rels: retryRels, to: reqTo });
        removeSampleCards(reqKind, [...(r2.removed_rels || []), ...(r2.missing || [])]);
        toast("重试互转完成：成功 " + r2.converted + " 条");
        return r2;
      });
    } catch (e) {
      toast("互转失败：" + e.message, true);
    }
  }

  async function deleteSamples(rels) {
    if (!rels.length) return;
    if (!(await window.ehConfirm("确定从清单移除 " + rels.length + " 个样本？", {
      title: "移除样本", tone: "danger", okText: "继续",
    }))) return;
    const delFile = await window.ehConfirm("是否同时删除磁盘文件？\n（已启用回收站事务备份，删除后 14 天内可在回收站恢复）", {
      title: "是否删除磁盘文件", tone: "danger", okText: "删除文件", cancelText: "仅移出清单",
    });
    const reqKind = S.kind;
    try {
      const r = await postJson("/api/samples/delete",
        { kind: reqKind, rels, delete_file: delFile });
      removeSampleCards(reqKind, [...(r.removed_rels || []), ...(r.missing || [])]);
      toast("已移除 " + r.removed + " 条" +
        (r.files_deleted ? "，删除文件 " + r.files_deleted + " 个" : "") +
        (r.tx_id ? "（已备份至回收站）" : ""));
      bindBatchRetry("批量删除样本", r.failed_items || [], async (retryRels) => {
        const r2 = await postJson("/api/samples/delete", { kind: reqKind, rels: retryRels, delete_file: delFile });
        removeSampleCards(reqKind, [...(r2.removed_rels || []), ...(r2.missing || [])]);
        toast("重试删除完成：移除 " + r2.removed + " 条");
        return r2;
      });
    } catch (e) {
      toast("删除失败：" + e.message, true);
    }
  }

  /* ---------- 排序 UI 同步 ---------- */

  function syncKindUI() {
    const pos = S.kind === "pos";
    byId("samplesTabPos").classList.toggle("active", pos);
    byId("samplesTabNeg").classList.toggle("active", !pos);
    byId("samplesPosFilters").hidden = !pos;
    byId("samplesNegFilters").hidden = pos;
    byId("samplesBatchTags").hidden = !pos;
    byId("samplesBatchNeg").hidden = pos;
    const lab = byId("sfBoxesLabel");
    if (lab) lab.textContent = pos ? "正框数量" : "负框数量";
    const negWrap = byId("sfNegBoxesWrap");
    if (negWrap) negWrap.hidden = !pos;
    const boxSel = byId("sfBoxes");
    if (boxSel && boxSel.dataset.boxKind !== S.kind) {
      fillBoxCountSelect(boxSel, S.kind);
    }
  }

  function setKind(kind, search) {
    if (S.kind === kind) return;
    S.kind = kind;
    S.page = 1;
    S.dir = "";
    S.folderLastChild.clear();
    S.dirBackStack.length = 0;
    S.dirFwdStack.length = 0;
    S.scrollToFolder = "";
    S.sel.clear();
    resetFilters();
    syncKindUI();
    closeDetail();
    search();
  }

  function resetFilters() {
    byId("samplesSearch").value = "";
    for (const id of ["sfH", "sfT", "sfB", "sfFish", "sfReason", "sfPath", "sfBoxes", "sfNegBoxes"]) {
      if (byId(id)) byId(id).value = "";
    }
    for (const id of ["sfG", "sfHard", "sfDet", "sfNegHard"]) {
      byId(id).checked = false;
    }
    S.page = 1;
  }

  let currentPage = "tag";
  let navigationPending = false;

  function pageFromUrl() {
    const path = location.pathname;
    return path.startsWith("/samples") ? "samples" : path.startsWith("/logs") ? "logs" : "tag";
  }

  function pageUrl(page) {
    return page === "tag" ? "/" : `/${page}`;
  }

  async function showPage(name, pushUrl = true, skipLoad = false, force = false) {
    if (navigationPending) return false;
    let page = (name === "samples" || name === "logs") ? name : "tag";
    if (!force && page !== currentPage && typeof window.ehConfirmLeave === "function") {
      navigationPending = true;
      try {
        if (!await window.ehConfirmLeave()) {
          const stayUrl = pageUrl(currentPage);
          if (location.pathname !== stayUrl) history.pushState(null, "", stayUrl);
          return false;
        }
      } finally {
        navigationPending = false;
      }
      if (!pushUrl) page = pageFromUrl();
    }
    const editor = byId("boxModal");
    if (page !== currentPage && editor && !editor.hidden && typeof closeBoxEditor === "function") {
      closeBoxEditor({ discard: true });
    }
    currentPage = page;
    const tagPage = byId("tagPage");
    const samplesPage = byId("samplesPage");
    const logsPage = byId("logsPage");
    if (tagPage) tagPage.hidden = page !== "tag";
    if (samplesPage) samplesPage.hidden = page !== "samples";
    if (logsPage) logsPage.hidden = page !== "logs";
    const floatBar = byId("floatBar");
    if (page !== "tag") {
      if (floatBar) floatBar.hidden = true;
    } else if (typeof window.syncFloatBarVisibility === "function") {
      window.syncFloatBarVisibility();
    }
    const navTag = byId("navTagBtn");
    const navSamples = byId("navSamplesBtn");
    const navLogs = byId("navLogsBtn");
    if (navTag) navTag.classList.toggle("active", page === "tag");
    if (navSamples) navSamples.classList.toggle("active", page === "samples");
    if (navLogs) navLogs.classList.toggle("active", page === "logs");
    if (pushUrl) {
      const targetUrl = pageUrl(page);
      if (location.pathname !== targetUrl) {
        history.pushState(null, "", targetUrl);
      }
    }
    if (page === "samples") {
      syncKindUI();
      if (!skipLoad) load();
    } else {
      closeDetail();
      if (V.on) closeViewer();
      if (page === "logs" && typeof window.loadLogsPage === "function") {
        window.loadLogsPage();
      }
    }
    return true;
  }

  /* ---------- 事件绑定 ---------- */

  function init() {
    // 详情图叠加画框层
    const sdWrap = document.querySelector(".samples-detail-img");
    if (sdWrap) {
      const cv = document.createElement("canvas");
      cv.id = "sdBoxes";
      cv.className = "samples-detail-boxes";
      sdWrap.appendChild(cv);
      // 详情打开/收起会挤压卡片网格宽度，画布位图必须在尺寸变化后重绘，
      // 否则 CSS 100% 会把旧位图拉伸，框看起来被挤歪。
      sdWrapEl = sdWrap;
      if (typeof ResizeObserver !== "undefined") {
        boxRO = new ResizeObserver(() => {
          scheduleBoxes();
          if (S.cur) drawDetailBoxes();
        });
        boxRO.observe(sdWrap);
      }
    }
    byId("sdImg").addEventListener("load", drawDetailBoxes);

    fillAttrSelect(byId("sfH"), "h", ATTR_TEXT.all, { skip: true, numeric: true });
    fillAttrSelect(byId("sfT"), "t", ATTR_TEXT.all, { skip: true, numeric: true });
    fillAttrSelect(byId("sfB"), "b", ATTR_TEXT.all, { skip: true, numeric: true });
    fillAttrSelect(byId("sfFish"), "fish", ATTR_TEXT.all, { skip: true });
    fillBoxCountSelect(byId("sfBoxes"), S.kind);
    fillBoxCountSelect(byId("sfNegBoxes"), "neg");
    fillAttrSelect(byId("sdH"), "h", ATTR_TEXT.skip, { numeric: true });
    fillAttrSelect(byId("sdT"), "t", ATTR_TEXT.skip, { numeric: true });
    fillAttrSelect(byId("sdB"), "b", ATTR_TEXT.skip, { numeric: true });
    fillAttrSelect(byId("batchH"), "h", ATTR_TEXT.keep, { skip: true, numeric: true });
    fillAttrSelect(byId("batchT"), "t", ATTR_TEXT.keep, { skip: true, numeric: true });
    fillAttrSelect(byId("batchB"), "b", ATTR_TEXT.keep, { skip: true, numeric: true });
    fillAttrSelect(byId("batchFish"), "fish", ATTR_TEXT.keep, { skip: true });
    fillTri(byId("batchG"), ATTR_TEXT.keep);
    fillTri(byId("batchHard"), ATTR_TEXT.keep);
    fillTri(byId("batchDet"), ATTR_TEXT.keep);
    fillTri(byId("batchNegHard"), ATTR_TEXT.keep);

    const navTag = byId("navTagBtn");
    const navSamples = byId("navSamplesBtn");
    const navLogs = byId("navLogsBtn");
    if (navTag) navTag.addEventListener("click", () => showPage("tag"));
    if (navSamples) navSamples.addEventListener("click", () => showPage("samples"));
    if (navLogs) navLogs.addEventListener("click", () => showPage("logs"));
    window.addEventListener("popstate", () => showPage(pageFromUrl(), false));

    const flatBtn = byId("samplesFlatBtn");
    if (flatBtn) {
      flatBtn.addEventListener("click", () => {
        if (S.flat) {
          S.lastFlatPage = S.page;
          S.flat = false;
          S.page = 1;
          S.folderPage = S.folderPages.get(S.dir || "") || 1;
        } else {
          S.folderPages.set(S.dir || "", S.folderPage);
          S.flat = true;
          S.page = S.lastFlatPage || 1;
        }
        load();
      });
    }
    const upBtn = byId("samplesFolderUp");
    if (upBtn) {
      upBtn.addEventListener("click", () => {
        if (!S.dir) return;
        const parts = S.dir.split("/").filter(Boolean);
        parts.pop();
        goDir(parts.join("/"));
      });
    }

    byId("sdClose").addEventListener("click", closeDetail);

    const search = bindFilterSearch(
      [byId("samplesSearch"), byId("samplesFilterBar")], byId("samplesSearchBtn"), searchSamples);
    byId("samplesTabPos").addEventListener("click", () => setKind("pos", search));
    byId("samplesTabNeg").addEventListener("click", () => setKind("neg", search));
    byId("samplesFilterReset").addEventListener("click", () => { resetFilters(); search(); });

    byId("samplesPrev").addEventListener("click", () => {
      if (S.page <= 1) return;
      S.page -= 1;
      load();
    });
    byId("samplesNext").addEventListener("click", () => {
      if (S.page >= S.pages) return;
      S.page += 1;
      load();
    });
    byId("samplesJump").addEventListener("change", jumpPage);
    byId("samplesJump").addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); jumpPage(); }
    });
    if (byId("samplesFolderPrev")) {
      byId("samplesFolderPrev").addEventListener("click", () => {
        if (S.folderPage <= 1) return;
        S.folderPage -= 1;
        renderFolders();
      });
    }
    if (byId("samplesFolderNext")) {
      byId("samplesFolderNext").addEventListener("click", () => {
        S.folderPage += 1;
        renderFolders();
      });
    }
    if (byId("samplesFolderPageSize")) {
      const fps = byId("samplesFolderPageSize");
      fps.value = String(S.folderPageSize);
      const applyFolderPs = () => {
        const next = clampPs(fps.value, DEFAULT_FOLDER_PAGE_SIZE);
        S.folderPageSize = next;
        fps.value = String(next);
        savePs(FOLDER_PS_KEY, next);
        S.folderPage = 1;
        renderFolders();
      };
      fps.addEventListener("change", applyFolderPs);
      fps.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); applyFolderPs(); }
      });
    }
    const imgPs = byId("samplesPageSize");
    if (imgPs) {
      imgPs.value = String(S.pageSize);
      const applyImgPs = () => {
        const next = clampPs(imgPs.value, DEFAULT_PAGE_SIZE);
        S.pageSize = next;
        imgPs.value = String(next);
        savePs(IMAGE_PS_KEY, next);
        S.page = 1;
        load();
      };
      imgPs.addEventListener("change", applyImgPs);
      imgPs.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); applyImgPs(); }
      });
    }
    window.addEventListener("resize", scheduleBoxes);
    window.addEventListener("resize", () => {
      if (!byId("samplesDetail").hidden) drawDetailBoxes();
    });

    byId("samplesAll").addEventListener("change", (e) => {
      for (const it of S.items) {
        if (e.target.checked) S.sel.add(it.rel);
        else S.sel.delete(it.rel);
      }
      renderSelectionClasses();
      updateSel();
    });

    byId("samplesApply").addEventListener("click", applyBatch);
    byId("samplesConvert").addEventListener("click", () => convertSamples(Array.from(S.sel)));
    byId("samplesDelete").addEventListener("click", () => deleteSamples(Array.from(S.sel)));

    byId("sdSave").addEventListener("click", saveDetail);
    byId("sdImg").addEventListener("click", () => {
      if (S.cur) openViewer(S.cur.rel);
    });
    byId("sdConvert").addEventListener("click", () => {
      if (S.cur) convertSamples([S.cur.rel]);
    });
    byId("sdDelete").addEventListener("click", () => {
      if (S.cur) deleteSamples([S.cur.rel]);
    });

    // 一字带与鱼嘴互斥：选择一字带时自动选中非鱼嘴；勾选鱼嘴时清空一字带
    byId("sdB").addEventListener("change", () => {
      if (byId("sdB").value === "0") {
        byId("sdFish").checked = false;
        byId("sdNonFish").checked = true;
      }
    });
    byId("sdFish").addEventListener("change", (e) => {
      if (!e.target.checked) return;
      byId("sdNonFish").checked = false;
      if (byId("sdB").value === "0") byId("sdB").value = "";
    });
    byId("sdNonFish").addEventListener("change", (e) => {
      if (!e.target.checked) return;
      byId("sdFish").checked = false;
    });

    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      const modal = byId("modal");
      if (modal && !modal.hidden) {
        if (window.closeImageModal) window.closeImageModal();
        else modal.hidden = true;
        return;
      }
      if (V.on) { closeViewer(); return; }
      const dupModal = byId("dupModal");
      if (dupModal && !dupModal.hidden) { closeDupModal(); return; }
      const samplesPage = byId("samplesPage");
      if (samplesPage && !samplesPage.hidden && !byId("samplesDetail").hidden) {
        closeDetail();
      }
    });

    // 全屏图片查看器
    byId("svClose").addEventListener("click", closeViewer);
    byId("samplesViewer").addEventListener("click", (e) => {
      if (e.target === byId("samplesViewer")) closeViewer();
    });
    const stage = byId("svStage");
    // 禁止浏览器原生图片拖拽，否则按住左键拖动会变成“拉起整张图片”
    byId("sdImg").addEventListener("dragstart", (e) => e.preventDefault());
    stage.addEventListener("dragstart", (e) => e.preventDefault());
    stage.addEventListener("wheel", (e) => {
      if (!V.on) return;
      e.preventDefault();
      svZoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY);
    }, { passive: false });
    stage.addEventListener("pointerdown", (e) => {
      if (!V.on || e.button !== 0) return;
      e.preventDefault();
      V.drag = { x: e.clientX, y: e.clientY, tx: V.tx, ty: V.ty };
      stage.classList.add("dragging");
      try { stage.setPointerCapture(e.pointerId); } catch (err) {}
    });
    stage.addEventListener("pointermove", (e) => {
      if (!V.drag) return;
      V.tx = V.drag.tx + e.clientX - V.drag.x;
      V.ty = V.drag.ty + e.clientY - V.drag.y;
      svApply();
    });
    const endDrag = () => {
      V.drag = null;
      stage.classList.remove("dragging");
    };
    stage.addEventListener("pointerup", endDrag);
    stage.addEventListener("pointercancel", endDrag);
    stage.addEventListener("dblclick", () => {
      V.scale = 1; V.tx = 0; V.ty = 0; svApply();
    });
    byId("svZoomIn").addEventListener("click", () => {
      const r = stage.getBoundingClientRect();
      svZoomAt(1.25, r.left + r.width / 2, r.top + r.height / 2);
    });
    byId("svZoomOut").addEventListener("click", () => {
      const r = stage.getBoundingClientRect();
      svZoomAt(1 / 1.25, r.left + r.width / 2, r.top + r.height / 2);
    });
    byId("svReset").addEventListener("click", () => {
      V.scale = 1; V.tx = 0; V.ty = 0; svApply();
    });

    initDupModal();

    window.ehSamplesReload = function ehSamplesReload() {
      load();
    };

    window.ehLocateSample = async function ehLocateSample(kind, rel) {
      if (!await showPage("samples", true, true)) return;
      const k = kind === "neg" ? "neg" : "pos";
      S.kind = k;
      S.sel.clear();
      updateSel();
      closeDetail();
      resetFilters();
      S.flat = true;
      S.dir = "";
      const sInput = byId("samplesSearch");
      if (sInput) sInput.value = String(rel || "").trim();
      S.page = 1;
      syncKindUI();
      search();
    };

    if (location.pathname.startsWith("/samples")) {
      showPage("samples", false, false, true);
    } else if (location.pathname.startsWith("/logs")) {
      showPage("logs", false, false, true);
    }
  }

  /* ---------- 重复 / 相似照片筛查 ---------- */

  const DUP = {
    open: false,
    pollTimer: null,
    status: "idle",
    minSim: 85,
    tab: "within", // "within" | "cross" | "ignored"
    withinSub: "all", // "all" | "pos" | "neg"
    page: 1,
    pageSize: 20,
    dirty: false,
    data: null,
    ignoredItems: [],
    ignoredCount: 0,
    sel: new Set(), // "kind::rel"
  };

  async function fetchDupIgnored() {
    try {
      const res = await api("/api/samples/dups/ignored");
      DUP.ignoredItems = (res && res.items) || [];
      DUP.ignoredCount = (res && res.count != null) ? res.count : DUP.ignoredItems.length;
      if (byId("dupIgnoredCount")) byId("dupIgnoredCount").textContent = String(DUP.ignoredCount);
      if (DUP.tab === "ignored") renderDupResults();
    } catch (err) {
      toast("加载已屏蔽对比失败：" + err.message, true);
    }
  }

  async function dupIgnorePairs(pairs) {
    if (!pairs || !pairs.length) return;
    try {
      const res = await postJson("/api/samples/dups/ignore", { pairs });
      const added = (res && res.added) || 0;
      DUP.ignoredCount = (res && res.count != null) ? res.count : (DUP.ignoredCount + added);
      if (byId("dupIgnoredCount")) byId("dupIgnoredCount").textContent = String(DUP.ignoredCount);
      toast(added > 1 ? `已屏蔽 ${added} 组对比，可在「已屏蔽对比」中恢复` : "已屏蔽该对对比，可在「已屏蔽对比」中恢复");
      await fetchDupResults();
    } catch (err) {
      toast("屏蔽失败：" + err.message, true);
    }
  }

  async function dupUnignore(keys, clearAll) {
    try {
      const res = await postJson("/api/samples/dups/unignore", clearAll ? { clear_all: true } : { keys });
      const removed = (res && res.removed) || 0;
      DUP.ignoredCount = (res && res.count != null) ? res.count : 0;
      if (byId("dupIgnoredCount")) byId("dupIgnoredCount").textContent = String(DUP.ignoredCount);
      toast(clearAll ? `已清空 ${removed} 组屏蔽记录` : "已恢复该对对比");
      await fetchDupIgnored();
      if (DUP.status === "done") {
        const data = await api("/api/samples/dups/results?min_sim=" + encodeURIComponent(String(DUP.minSim)));
        DUP.data = data;
      }
      renderDupResults();
    } catch (err) {
      toast("恢复失败：" + err.message, true);
    }
  }

  function dupKey(it) {
    return it.kind + "::" + it.rel;
  }

  function updateDupBatchBtn() {
    const btn = byId("dupBatchDel");
    if (!btn) return;
    let posN = 0;
    let negN = 0;
    DUP.sel.forEach((k) => {
      if (k.startsWith("pos::")) posN++;
      else if (k.startsWith("neg::")) negN++;
    });
    const total = posN + negN;
    btn.hidden = total === 0;
    if (total > 0) {
      const parts = [];
      if (posN) parts.push(`正${posN}`);
      if (negN) parts.push(`负${negN}`);
      btn.textContent = `删除所选 (${parts.join(" + ")})`;
    }
  }

  async function dupDeleteItems(items, title) {
    const posSet = new Set();
    const negSet = new Set();
    (items || []).forEach((it) => {
      if (!it || !it.rel) return;
      if (it.kind === "pos") posSet.add(it.rel);
      else if (it.kind === "neg") negSet.add(it.rel);
    });
    const posRels = Array.from(posSet);
    const negRels = Array.from(negSet);
    if (!posRels.length && !negRels.length) return false;

    const parts = [];
    if (posRels.length) parts.push(`正样本 ${posRels.length} 张`);
    if (negRels.length) parts.push(`负样本 ${negRels.length} 张`);
    const preview = [
      ...posRels.slice(0, 3).map((r) => `[正] ${r}`),
      ...negRels.slice(0, 3).map((r) => `[负] ${r}`),
    ];
    const total = posRels.length + negRels.length;
    if (total > preview.length) preview.push(`… 共 ${total} 张`);

    const ok = await dupConfirm(
      title || "永久删除样本文件",
      `确认删除以下 ${parts.join("、")} 及对应清单记录？\n${preview.join("\n")}\n（磁盘文件将被直接删除，无法撤销）`,
      "确认删除",
      true
    );
    if (!ok) return false;

    let deletedPos = 0;
    let deletedNeg = 0;
    try {
      if (posRels.length) {
        const res = await postJson("/api/samples/delete", {
          kind: "pos",
          rels: posRels,
          delete_file: true,
        });
        deletedPos = (res && res.removed) || posRels.length;
        posRels.forEach((r) => DUP.sel.delete("pos::" + r));
      }
      if (negRels.length) {
        const res = await postJson("/api/samples/delete", {
          kind: "neg",
          rels: negRels,
          delete_file: true,
        });
        deletedNeg = (res && res.removed) || negRels.length;
        negRels.forEach((r) => DUP.sel.delete("neg::" + r));
      }
      const doneParts = [];
      if (deletedPos) doneParts.push(`正样本 ${deletedPos} 张`);
      if (deletedNeg) doneParts.push(`负样本 ${deletedNeg} 张`);
      toast(doneParts.length ? `已删除 ${doneParts.join("、")}` : "已删除文件");
      DUP.dirty = true;
      updateDupBatchBtn();
      await fetchDupResults();
      return true;
    } catch (err) {
      toast("删除失败：" + err.message, true);
      updateDupBatchBtn();
      return false;
    }
  }

  function fmtBytes(n) {
    if (!Number.isFinite(n) || n <= 0) return "-";
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    return (n / (1024 * 1024)).toFixed(2) + " MB";
  }

  function stopDupPoll() {
    if (DUP.pollTimer) {
      clearInterval(DUP.pollTimer);
      DUP.pollTimer = null;
    }
  }

  function dupConfirm(title, message, okText, danger) {
    if (window.ehConfirm) {
      return window.ehConfirm(message, {
        title: title || "确认操作",
        okText: okText || "确定",
        tone: danger ? "danger" : "info",
      });
    }
    return Promise.resolve(window.confirm(title + "\n\n" + message));
  }

  function setDupStatus(st) {
    if (!st) return;
    DUP.status = st.status || "idle";
    const statusText = byId("dupStatusText");
    const progWrap = byId("dupProgressWrap");
    const progFill = byId("dupProgressFill");
    const progText = byId("dupProgressText");
    const scanBtn = byId("dupScanBtn");

    if (DUP.status === "running") {
      if (progWrap) progWrap.hidden = false;
      const total = st.total || 0;
      const done = st.processed || 0;
      const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 5;
      if (progFill) progFill.style.width = pct + "%";
      if (progText) {
        progText.textContent = total > 0
          ? `扫描中 ${done}/${total}（${pct}%）· 缓存命中 ${st.cached || 0} · 新计算 ${st.hashed || 0} · 失败 ${st.failed || 0}`
          : "正在整理全量样本清单…";
      }
      if (statusText) {
        statusText.textContent = `正在扫描正样本 ${st.pos_count || 0} 张 / 负样本 ${st.neg_count || 0} 张…`;
      }
      if (scanBtn) {
        scanBtn.disabled = true;
        scanBtn.textContent = "检索中…";
      }
    } else if (DUP.status === "done") {
      if (progWrap) progWrap.hidden = true;
      if (progFill) progFill.style.width = "100%";
      if (scanBtn) {
        scanBtn.disabled = false;
        scanBtn.textContent = "重新检索";
      }
      if (statusText) {
        const elapsed = st.elapsed_sec != null ? `，耗时 ${Number(st.elapsed_sec).toFixed(1)}s` : "";
        statusText.textContent =
          `已检索正样本 ${st.pos_count || 0} 张、负样本 ${st.neg_count || 0} 张` +
          `（缓存 ${st.cached || 0}，新算 ${st.hashed || 0}${st.failed ? `，失败 ${st.failed}` : ""}${elapsed}）`;
      }
    } else if (DUP.status === "error") {
      if (progWrap) progWrap.hidden = true;
      if (scanBtn) {
        scanBtn.disabled = false;
        scanBtn.textContent = "重新检索";
      }
      if (statusText) statusText.textContent = "检索失败：" + (st.error || "未知错误");
    } else {
      if (progWrap) progWrap.hidden = true;
      if (scanBtn) {
        scanBtn.disabled = false;
        scanBtn.textContent = "开始全量检索";
      }
      if (statusText) statusText.textContent = "点击「开始全量检索」扫描全部正负样本（支持缓存加速）";
    }
  }

  function syncDupThresholdUi() {
    const btns = document.querySelectorAll("#dupControls .dup-sim-btn");
    btns.forEach((b) => {
      const v = Number(b.dataset.sim);
      b.classList.toggle("active", Math.abs(v - DUP.minSim) < 0.001);
    });
    const inp = byId("dupCustomSim");
    if (inp) inp.value = String(DUP.minSim);
  }

  function syncDupTabUi() {
    const wBtn = byId("dupTabWithin");
    const cBtn = byId("dupTabCross");
    const iBtn = byId("dupTabIgnored");
    const subWrap = byId("dupWithinSub");
    const simRow = document.querySelector("#dupControls .dup-sim-row");
    const clearIgn = byId("dupClearIgnored");
    const batchDel = byId("dupBatchDel");
    if (wBtn) wBtn.classList.toggle("active", DUP.tab === "within");
    if (cBtn) cBtn.classList.toggle("active", DUP.tab === "cross");
    if (iBtn) iBtn.classList.toggle("active", DUP.tab === "ignored");
    if (subWrap) subWrap.hidden = DUP.tab !== "within";
    if (simRow) simRow.hidden = DUP.tab === "ignored";
    if (clearIgn) clearIgn.hidden = !(DUP.tab === "ignored" && DUP.ignoredItems.length > 0);
    if (batchDel && DUP.tab === "ignored") batchDel.hidden = true;
    else if (batchDel) updateDupBatchBtn();
    document.querySelectorAll("#dupWithinSub .dup-sub-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.sub === DUP.withinSub);
    });
  }

  function currentDupGroups() {
    if (!DUP.data) return [];
    if (DUP.tab === "cross") return DUP.data.cross || [];
    const wPos = DUP.data.within_pos || [];
    const wNeg = DUP.data.within_neg || [];
    if (DUP.withinSub === "pos") return wPos;
    if (DUP.withinSub === "neg") return wNeg;
    return wPos.concat(wNeg).sort((a, b) => (b.max_sim || 0) - (a.max_sim || 0));
  }

  function renderDupIgnored(list, empty, pager, summary) {
    const rows = DUP.ignoredItems || [];
    if (summary) summary.textContent = `已屏蔽 ${rows.length} 组对比（检索时自动跳过）`;
    if (!rows.length) {
      if (list) { list.hidden = true; list.innerHTML = ""; }
      if (pager) pager.hidden = true;
      if (empty) {
        empty.hidden = false;
        empty.textContent = "暂无已屏蔽的对比记录。在相似分组中点击「非重复」或「本组忽略」后，记录会出现在这里。";
      }
      return;
    }

    const pages = Math.max(1, Math.ceil(rows.length / DUP.pageSize));
    if (DUP.page > pages) DUP.page = pages;
    if (DUP.page < 1) DUP.page = 1;
    const start = (DUP.page - 1) * DUP.pageSize;
    const slice = rows.slice(start, start + DUP.pageSize);

    if (empty) empty.hidden = true;
    if (list) {
      list.hidden = false;
      list.innerHTML = "";

      function buildIgnoredSide(side) {
        const wrap = mk("div", "dup-ignored-side");
        const thumb = mk("div", "dup-ignored-thumb");
        if (side.exists) {
          const img = document.createElement("img");
          img.loading = "lazy";
          img.alt = side.name || side.rel || "";
          img.src = "/api/samples/img?kind=" + encodeURIComponent(side.kind) +
            "&rel=" + encodeURIComponent(side.rel) + "&thumb=1";
          thumb.appendChild(img);
          thumb.addEventListener("click", () => openViewer(side.rel, side.kind));
        } else {
          thumb.appendChild(mk("div", "dup-empty", "已删除"));
        }
        thumb.appendChild(mk("span", "dup-item-kind " + side.kind, side.kind === "pos" ? "正" : "负"));
        wrap.appendChild(thumb);

        const info = mk("div", "dup-ignored-info");
        const nameEl = mk("div", "dup-item-name", side.name || side.rel || "-");
        nameEl.title = side.rel || "";
        info.appendChild(nameEl);
        const dirEl = mk("div", "dup-item-dir", side.dir || "根目录");
        dirEl.title = side.dir || "根目录";
        info.appendChild(dirEl);
        if (!side.exists) info.appendChild(mk("div", "", "文件已不在当前清单中"));
        wrap.appendChild(info);
        return wrap;
      }

      slice.forEach((row) => {
        const el = mk("div", "dup-ignored-row");
        el.appendChild(buildIgnoredSide(row.a || {}));
        const sep = mk("div", "dup-compare-sep");
        sep.appendChild(mk("span", "dup-compare-arrow", "≠"));
        el.appendChild(sep);
        el.appendChild(buildIgnoredSide(row.b || {}));

        const ops = mk("div", "dup-ignored-ops");
        const restoreBtn = mk("button", "btn ghost small", "恢复对比");
        restoreBtn.type = "button";
        restoreBtn.addEventListener("click", () => dupUnignore([row.key], false));
        ops.appendChild(restoreBtn);
        if (row.created_at) {
          ops.appendChild(mk("span", "dup-ignored-time", row.created_at));
        }
        el.appendChild(ops);
        list.appendChild(el);
      });
    }

    if (pager) {
      pager.hidden = pages <= 1;
      if (byId("dupPageInfo")) byId("dupPageInfo").textContent = `第 ${DUP.page}/${pages} 页（共 ${rows.length} 组）`;
      if (byId("dupPrev")) byId("dupPrev").disabled = DUP.page <= 1;
      if (byId("dupNext")) byId("dupNext").disabled = DUP.page >= pages;
    }
  }

  function renderDupResults() {
    const controls = byId("dupControls");
    const list = byId("dupList");
    const empty = byId("dupEmpty");
    const pager = byId("dupPager");
    const summary = byId("dupSummary");

    if (DUP.tab === "ignored") {
      if (controls) controls.hidden = false;
      const c = (DUP.data && DUP.data.counts) || {};
      if (byId("dupWithinCount")) byId("dupWithinCount").textContent = String(c.within_total || 0);
      if (byId("dupCrossCount")) byId("dupCrossCount").textContent = String(c.cross || 0);
      if (byId("dupIgnoredCount")) byId("dupIgnoredCount").textContent = String(DUP.ignoredCount || 0);
      syncDupTabUi();
      renderDupIgnored(list, empty, pager, summary);
      return;
    }

    if (!DUP.data || DUP.status !== "done") {
      if (controls) controls.hidden = false;
      syncDupTabUi();
      const simRow = document.querySelector("#dupControls .dup-sim-row");
      if (simRow) simRow.hidden = true;
      if (byId("dupWithinSub")) byId("dupWithinSub").hidden = true;
      if (byId("dupIgnoredCount")) byId("dupIgnoredCount").textContent = String(DUP.ignoredCount || 0);
      if (list) { list.hidden = true; list.innerHTML = ""; }
      if (pager) pager.hidden = true;
      if (empty) {
        empty.hidden = false;
        empty.textContent = DUP.status === "running"
          ? "正在全量计算指纹并比对相似度，请稍候…"
          : (DUP.status === "error"
            ? "检索失败，请重试。"
            : "尚未执行检索，点击右上角「开始全量检索」扫描全量正样本与负样本。");
      }
      return;
    }

    if (controls) controls.hidden = false;
    const c = DUP.data.counts || {};
    if (byId("dupWithinCount")) byId("dupWithinCount").textContent = String(c.within_total || 0);
    if (byId("dupCrossCount")) byId("dupCrossCount").textContent = String(c.cross || 0);
    if (byId("dupWithinPosN")) byId("dupWithinPosN").textContent = String(c.within_pos || 0);
    if (byId("dupWithinNegN")) byId("dupWithinNegN").textContent = String(c.within_neg || 0);
    if (c.ignored != null) {
      DUP.ignoredCount = c.ignored;
    }
    if (byId("dupIgnoredCount")) byId("dupIgnoredCount").textContent = String(DUP.ignoredCount || 0);

    syncDupThresholdUi();
    syncDupTabUi();

    const groups = currentDupGroups();
    if (summary) {
      const totalImgs = groups.reduce((s, g) => s + ((g.items && g.items.length) || 0), 0);
      summary.textContent = `当前阈值 ≥ ${DUP.minSim}%：共 ${groups.length} 组（${totalImgs} 张图片）`;
    }

    if (!groups.length) {
      if (list) { list.hidden = true; list.innerHTML = ""; }
      if (pager) pager.hidden = true;
      if (empty) {
        empty.hidden = false;
        empty.textContent = DUP.tab === "cross"
          ? `在相似度 ≥ ${DUP.minSim}% 下，未发现同时存在于正样本与负样本的重复/相似图片。`
          : `在相似度 ≥ ${DUP.minSim}% 下，当前分类内未发现重复/相似图片。`;
      }
      return;
    }

    const pages = Math.max(1, Math.ceil(groups.length / DUP.pageSize));
    if (DUP.page > pages) DUP.page = pages;
    if (DUP.page < 1) DUP.page = 1;
    const start = (DUP.page - 1) * DUP.pageSize;
    const slice = groups.slice(start, start + DUP.pageSize);

    if (empty) empty.hidden = true;
    if (list) {
      list.hidden = false;
      list.innerHTML = "";
      slice.forEach((g, idx) => {
        const card = mk("div", "dup-group" + (g.category === "cross" ? " cross" : ""));
        const head = mk("div", "dup-group-head");
        const groupNo = mk("b", "", `#${start + idx + 1}`);
        head.appendChild(groupNo);

        if (g.category === "cross") {
          head.appendChild(mk("span", "dup-group-tag cross", "正负样本同时存在"));
        } else if (g.category === "within_pos") {
          head.appendChild(mk("span", "dup-group-tag pos", "正样本内相似"));
        } else if (g.category === "within_neg") {
          head.appendChild(mk("span", "dup-group-tag neg", "负样本内相似"));
        }

        if (g.exact) {
          head.appendChild(mk("span", "dup-group-tag exact", "含完全相同文件"));
        }

        const simText = g.max_sim != null
          ? (g.min_sim != null && Math.abs(g.max_sim - g.min_sim) >= 0.1
            ? `相似度 ${g.min_sim}% ~ ${g.max_sim}%`
            : `相似度 ${g.max_sim}%`)
          : "";
        head.appendChild(mk("span", "hint", `${g.count || (g.items || []).length} 张` + (simText ? ` · ${simText}` : "")));

        const gItems = g.items || [];
        const anchorItem = gItems[0];
        const matchItems = gItems.slice(1);
        const hasPos = gItems.some((x) => x.kind === "pos");
        const hasNeg = gItems.some((x) => x.kind === "neg");

        const grpActs = mk("div", "dup-group-actions");
        if (anchorItem && matchItems.length) {
          const grpIgnoreBtn = mk("button", "btn ghost small", "本组忽略");
          grpIgnoreBtn.type = "button";
          grpIgnoreBtn.title = "将该组所有对比对标记为非重复，后续不再显示";
          grpIgnoreBtn.addEventListener("click", () => {
            const pairs = matchItems.map((m) => ({
              a_kind: anchorItem.kind,
              a_rel: anchorItem.rel,
              b_kind: m.kind,
              b_rel: m.rel,
            }));
            dupIgnorePairs(pairs);
          });
          grpActs.appendChild(grpIgnoreBtn);
        }

        const grpDelBtn = mk(
          "button",
          (hasPos && hasNeg ? "btn red small" : "btn ghost small") + " dup-group-del",
          hasPos && hasNeg ? "正负一起删除" : "删除整组"
        );
        grpDelBtn.type = "button";
        grpDelBtn.addEventListener("click", () => {
          dupDeleteItems(gItems, hasPos && hasNeg ? "正负样本一起删除" : "删除整组重复样本");
        });
        grpActs.appendChild(grpDelBtn);
        head.appendChild(grpActs);
        card.appendChild(head);

        function buildDupCard(it, isAnchor, isExactGroup, pairAnchor) {
          const key = dupKey(it);
          const box = mk(
            "div",
            "dup-item" + (isAnchor ? " anchor" : "") + (DUP.sel.has(key) ? " selected" : "")
          );
          const thumb = mk("div", "dup-item-thumb");
          const chk = document.createElement("input");
          chk.type = "checkbox";
          chk.className = "dup-item-check";
          chk.checked = DUP.sel.has(key);
          chk.title = "勾选以批量删除（支持正负混选）";
          chk.addEventListener("click", (e) => e.stopPropagation());
          chk.addEventListener("change", () => {
            if (chk.checked) DUP.sel.add(key);
            else DUP.sel.delete(key);
            box.classList.toggle("selected", chk.checked);
            updateDupBatchBtn();
          });
          thumb.appendChild(chk);

          const img = document.createElement("img");
          img.loading = "lazy";
          img.alt = it.name || it.rel || "";
          img.src = "/api/samples/img?kind=" + encodeURIComponent(it.kind) +
            "&rel=" + encodeURIComponent(it.rel) + "&thumb=1";
          thumb.appendChild(img);
          thumb.appendChild(mk("span", "dup-item-kind with-check " + it.kind, it.kind === "pos" ? "正" : "负"));
          if (isAnchor) {
            thumb.appendChild(mk("span", "dup-item-sim anchor", "基准图"));
          } else if (it.sim != null) {
            const simBadge = isExactGroup || it.exact
              ? "100% 相同"
              : `与基准 ${Number(it.sim).toFixed(1)}%`;
            thumb.appendChild(mk("span", "dup-item-sim", simBadge));
          }
          thumb.addEventListener("click", () => openViewer(it.rel, it.kind));
          box.appendChild(thumb);

          const meta = mk("div", "dup-item-meta");
          const nameEl = mk("div", "dup-item-name", it.name || it.rel);
          nameEl.title = it.rel;
          meta.appendChild(nameEl);

          const dirEl = mk("div", "dup-item-dir", it.dir || "根目录");
          dirEl.title = it.dir || "根目录";
          meta.appendChild(dirEl);

          const dims = (it.w && it.h) ? `${it.w}×${it.h}` : "";
          const sizeStr = fmtBytes(it.size);
          const extra = [];
          if (dims) extra.push(dims);
          if (sizeStr !== "-") extra.push(sizeStr);
          if (it.kind === "pos" && it.boxes_count != null) extra.push(`正${it.boxes_count}`);
          if (it.hard_example) extra.push("人工标");
          if (it.det_hard_example) extra.push("人工框");
          meta.appendChild(mk("div", "", extra.join(" · ") || "-"));

          if (it.kind === "neg" && it.reason) {
            const rEl = mk("div", "dup-item-dir", "原因：" + it.reason);
            rEl.title = it.reason;
            meta.appendChild(rEl);
          }
          box.appendChild(meta);

          const acts = mk("div", "dup-item-actions");
          const toKind = it.kind === "pos" ? "neg" : "pos";
          const convBtn = mk("button", "btn ghost small", toKind === "neg" ? "转负样本" : "转正样本");
          convBtn.type = "button";
          convBtn.addEventListener("click", async () => {
            const ok = await dupConfirm(
              toKind === "neg" ? "转为负样本" : "转为正样本",
              `确认将此${it.kind === "pos" ? "正" : "负"}样本移动至${toKind === "neg" ? "负" : "正"}样本？\n${it.rel}`,
              toKind === "neg" ? "确认转负" : "确认转正",
              false
            );
            if (!ok) return;
            try {
              const res = await postJson("/api/samples/convert", {
                kind: it.kind,
                rels: [it.rel],
                to: toKind,
                reason: toKind === "neg" ? "重复筛查转负样本" : "",
              });
              toast(res && res.moved != null ? `已互转 ${res.moved} 张` : "已完成互转");
              DUP.dirty = true;
              await fetchDupResults();
            } catch (err) {
              toast("互转失败：" + err.message, true);
            }
          });

          const delBtn = mk("button", "btn red small", "删除文件");
          delBtn.type = "button";
          delBtn.addEventListener("click", () => {
            dupDeleteItems([it], "永久删除样本文件");
          });

          acts.appendChild(convBtn);
          acts.appendChild(delBtn);

          if (!isAnchor && pairAnchor) {
            const ignBtn = mk("button", "btn ghost small dup-btn-ignore", "非重复（屏蔽对比）");
            ignBtn.type = "button";
            ignBtn.title = "人工确认与基准图不是同一张，后续不再显示此对对比";
            ignBtn.addEventListener("click", () => {
              dupIgnorePairs([{
                a_kind: pairAnchor.kind,
                a_rel: pairAnchor.rel,
                b_kind: it.kind,
                b_rel: it.rel,
              }]);
            });
            acts.appendChild(ignBtn);
          }

          box.appendChild(acts);
          return box;
        }

        const layout = mk("div", "dup-compare-layout");

        const anchorZone = mk("div", "dup-anchor-zone");
        anchorZone.appendChild(mk(
          "div",
          "dup-zone-label anchor",
          g.exact ? "基准图（同 MD5）" : "基准图（对比源）"
        ));
        if (anchorItem) {
          anchorZone.appendChild(buildDupCard(anchorItem, true, !!g.exact, null));
        }

        const sep = mk("div", "dup-compare-sep");
        sep.appendChild(mk("span", "dup-compare-arrow", g.exact ? "=" : "⇄"));

        const matchesZone = mk("div", "dup-matches-zone");
        matchesZone.appendChild(mk(
          "div",
          "dup-zone-label",
          g.exact
            ? `与基准图完全相同（共 ${matchItems.length} 张）`
            : `与基准图相似（共 ${matchItems.length} 张）`
        ));
        const itemsWrap = mk("div", "dup-items");
        matchItems.forEach((it) => {
          itemsWrap.appendChild(buildDupCard(it, false, !!g.exact, anchorItem));
        });
        matchesZone.appendChild(itemsWrap);

        layout.appendChild(anchorZone);
        layout.appendChild(sep);
        layout.appendChild(matchesZone);
        card.appendChild(layout);
        list.appendChild(card);
      });
    }

    if (pager) {
      pager.hidden = pages <= 1;
      if (byId("dupPageInfo")) byId("dupPageInfo").textContent = `第 ${DUP.page}/${pages} 页（共 ${groups.length} 组）`;
      if (byId("dupPrev")) byId("dupPrev").disabled = DUP.page <= 1;
      if (byId("dupNext")) byId("dupNext").disabled = DUP.page >= pages;
    }
  }

  async function fetchDupResults() {
    try {
      const data = await api("/api/samples/dups/results?min_sim=" + encodeURIComponent(String(DUP.minSim)));
      DUP.data = data;
      DUP.status = data.status || DUP.status;
      renderDupResults();
    } catch (err) {
      toast("加载重复筛查结果失败：" + err.message, true);
    }
  }

  function startDupPoll() {
    stopDupPoll();
    DUP.pollTimer = setInterval(async () => {
      try {
        const st = await api("/api/samples/dups/status");
        setDupStatus(st);
        if (st.status === "done") {
          stopDupPoll();
          DUP.page = 1;
          await fetchDupResults();
        } else if (st.status === "error") {
          stopDupPoll();
          renderDupResults();
        }
      } catch (err) {
        stopDupPoll();
        toast("查询检索状态失败：" + err.message, true);
      }
    }, 600);
  }

  async function startDupScan() {
    try {
      const res = await postJson("/api/samples/dups/scan", {});
      if (res && res.status === "running") {
        DUP.status = "running";
        setDupStatus({ status: "running", processed: 0, total: 0 });
        renderDupResults();
        startDupPoll();
      }
    } catch (err) {
      toast("启动检索失败：" + err.message, true);
    }
  }

  async function openDupModal() {
    const modal = byId("dupModal");
    if (!modal) return;
    DUP.open = true;
    modal.hidden = false;
    try {
      const st = await api("/api/samples/dups/status");
      setDupStatus(st);
      if (st.ignored_count != null) {
        DUP.ignoredCount = st.ignored_count;
        if (byId("dupIgnoredCount")) byId("dupIgnoredCount").textContent = String(DUP.ignoredCount);
      }
      if (st.status === "done") {
        await fetchDupResults();
      } else if (st.status === "running") {
        renderDupResults();
        startDupPoll();
      } else {
        renderDupResults();
      }
    } catch (err) {
      renderDupResults();
    }
  }

  function closeDupModal() {
    const modal = byId("dupModal");
    if (!modal) return;
    DUP.open = false;
    modal.hidden = true;
    stopDupPoll();
    if (DUP.dirty) {
      DUP.dirty = false;
      load();
    }
  }

  function applyDupSim(val) {
    const n = Number(val);
    if (!Number.isFinite(n) || n < 85 || n > 100) {
      toast("请输入 85 ~ 100 之间的相似度百分比", true);
      return;
    }
    DUP.minSim = Math.round(n * 10) / 10;
    DUP.page = 1;
    syncDupThresholdUi();
    if (DUP.status === "done") {
      fetchDupResults();
    }
  }

  function initDupModal() {
    const openBtn = byId("samplesDupBtn");
    if (!openBtn || !byId("dupModal")) return;

    openBtn.addEventListener("click", openDupModal);
    byId("dupCloseBtn").addEventListener("click", closeDupModal);
    byId("dupBg").addEventListener("click", closeDupModal);
    byId("dupScanBtn").addEventListener("click", startDupScan);

    document.querySelectorAll("#dupControls .dup-sim-btn").forEach((b) => {
      b.addEventListener("click", () => applyDupSim(b.dataset.sim));
    });
    byId("dupApplySim").addEventListener("click", () => {
      applyDupSim(byId("dupCustomSim").value);
    });
    byId("dupCustomSim").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        applyDupSim(e.target.value);
      }
    });

    byId("dupTabWithin").addEventListener("click", () => {
      DUP.tab = "within";
      DUP.page = 1;
      renderDupResults();
    });
    byId("dupTabCross").addEventListener("click", () => {
      DUP.tab = "cross";
      DUP.page = 1;
      renderDupResults();
    });
    const tabIgn = byId("dupTabIgnored");
    if (tabIgn) {
      tabIgn.addEventListener("click", () => {
        DUP.tab = "ignored";
        DUP.page = 1;
        fetchDupIgnored();
      });
    }
    const clearIgnBtn = byId("dupClearIgnored");
    if (clearIgnBtn) {
      clearIgnBtn.addEventListener("click", async () => {
        const ok = await dupConfirm(
          "清空全部屏蔽记录",
          `确认清空全部 ${DUP.ignoredCount} 组已屏蔽的对比记录？清空后这些图片对会重新出现在筛查结果中。`,
          "确认清空",
          true
        );
        if (!ok) return;
        dupUnignore([], true);
      });
    }
    document.querySelectorAll("#dupWithinSub .dup-sub-btn").forEach((b) => {
      b.addEventListener("click", () => {
        DUP.withinSub = b.dataset.sub || "all";
        DUP.page = 1;
        renderDupResults();
      });
    });

    byId("dupPrev").addEventListener("click", () => {
      if (DUP.page > 1) {
        DUP.page--;
        renderDupResults();
        const body = byId("dupBody");
        if (body) body.scrollTop = 0;
      }
    });
    const batchDelBtn = byId("dupBatchDel");
    if (batchDelBtn) {
      batchDelBtn.addEventListener("click", () => {
        const items = [];
        DUP.sel.forEach((k) => {
          const i = k.indexOf("::");
          if (i > 0) items.push({ kind: k.slice(0, i), rel: k.slice(i + 2) });
        });
        dupDeleteItems(items, "批量删除所选样本");
      });
    }

    byId("dupNext").addEventListener("click", () => {
      DUP.page++;
      renderDupResults();
      const body = byId("dupBody");
      if (body) body.scrollTop = 0;
    });
  }

  init();
})();
