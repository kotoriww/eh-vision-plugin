/* Data Studio 前端：卡片框预览、在线画框、增量训练控制台 */
"use strict";

function cloneBoxes(b) {
  return (b || []).map((x) => [Number(x[0]), Number(x[1]), Number(x[2]), Number(x[3])]);
}

function boxesEqual(a, b) {
  a = a || []; b = b || [];
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    for (let k = 0; k < 4; k++) {
      if (Math.abs(Number(a[i][k]) - Number(b[i][k])) > 0.5) return false;
    }
  }
  return true;
}

function drawThumbBoxes(st) {
  if (st && st.el) {
    const hasAnyBox = ((st.boxes && st.boxes.length) || 0) + ((st.negBoxes && st.negBoxes.length) || 0) > 0;
    st.el.classList.toggle("has-boxes", hasAnyBox);
  }
  const img = st.el.querySelector(".thumb-wrap img");
  const cv = st.boxCanvas;
  if (!img || !cv) return;
  const wrap = cv.parentElement;
  const w = wrap.clientWidth, h = wrap.clientHeight;
  if (!w || !h) return;
  if (cv.width !== w) cv.width = w;
  if (cv.height !== h) cv.height = h;
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const nw = img.naturalWidth || 0, nh = img.naturalHeight || 0;
  if (!nw || !nh) return;
  // 框坐标基于原图像素；缩略图可能被压缩到 480，必须用原图宽高换算。
  // 注意 h 字段可能被属性标签（跟高）占用，像素高统一用 ph。
  const cw = Number(st.data && (st.data.pw || st.data.w)) || nw;
  const ch = Number(st.data && st.data.ph)
    || (st.data && typeof st.data.h === "number" ? st.data.h : 0) || nh;
  const s = Math.min(w / cw, h / ch);
  const dw = cw * s, dh = ch * s;
  const ox = (w - dw) / 2, oy = (h - dh) / 2;
  for (const b of st.boxes || []) {
    const x = ox + b[0] * s, y = oy + b[1] * s;
    const bw = (b[2] - b[0]) * s, bh = (b[3] - b[1]) * s;
    ctx.fillStyle = "rgba(46,204,113,.14)";
    ctx.strokeStyle = "rgba(70,240,140,.95)";
    ctx.lineWidth = 2;
    ctx.fillRect(x, y, bw, bh);
    ctx.strokeRect(x, y, bw, bh);
  }
  const negList = st.negBoxes || [];
  if (negList.length) {
    ctx.save();
    ctx.setLineDash([5, 3]);
    ctx.shadowColor = "rgba(0,0,0,.85)";
    ctx.shadowBlur = 3;
    for (const b of negList) {
      const x = ox + b[0] * s, y = oy + b[1] * s;
      const bw = (b[2] - b[0]) * s, bh = (b[3] - b[1]) * s;
      ctx.fillStyle = "rgba(255,43,214,.20)";
      ctx.strokeStyle = "#ff2bd6";
      ctx.lineWidth = 2.5;
      ctx.fillRect(x, y, bw, bh);
      ctx.strokeRect(x, y, bw, bh);
    }
    ctx.restore();
  }
  const n = (st.boxes || []).length;
  const nn = negList.length;
  st.countTag.textContent = `正${n}`;
  st.countTag.classList.toggle("zero", n === 0);
  if (st.negCountTag) {
    if (nn > 0) {
      st.negCountTag.textContent = `负${nn}`;
      st.negCountTag.hidden = false;
    } else {
      st.negCountTag.hidden = true;
    }
  }
}

/* ---------------- 画框编辑器 ---------------- */
const boxEd = {
  id: null, img: null, boxes: [], orig: [], sel: -1,
  negDrawMode: false, negBoxes: [], negOrig: [], negSel: -1,
  mode: "", start: null, base: null, handle: -1, temp: null,
  scale: 1, ox: 0, oy: 0, dw: 0, dh: 0, pointer: null,
  baseW: 0, baseH: 0,
  cropMode: false, cropBoxes: [], cropSel: -1, cropTemp: null, cropStart: null,
  undo: [], redo: [], undoPending: null,
  tagBaseline: null,
  carry: true,
  cardLoadSeq: 0,
  sample: null, sampleIndex: -1, sampleLoadSeq: 0,
  sampleEditSeq: 0, sampleSaving: false, sampleSaveSeq: 0,
};

const BOX_UNDO_MAX = 50;

function boxSnapshot() {
  return {
    boxes: cloneBoxes(boxEd.boxes),
    negBoxes: cloneBoxes(boxEd.negBoxes),
    cropBoxes: cloneBoxes(boxEd.cropBoxes),
    sel: boxEd.sel,
    negSel: boxEd.negSel,
    cropSel: boxEd.cropSel,
  };
}

function boxPushUndo(snap) {
  if (!snap) return;
  boxEd.undo.push(snap);
  if (boxEd.undo.length > BOX_UNDO_MAX) boxEd.undo.shift();
  boxEd.redo = [];
}

function boxApplySnap(snap) {
  boxEd.boxes = cloneBoxes(snap.boxes);
  boxEd.negBoxes = cloneBoxes(snap.negBoxes);
  boxEd.cropBoxes = cloneBoxes(snap.cropBoxes);
  boxEd.sel = snap.sel >= 0 && snap.sel < boxEd.boxes.length ? snap.sel : -1;
  boxEd.negSel = snap.negSel >= 0 && snap.negSel < boxEd.negBoxes.length ? snap.negSel : -1;
  boxEd.cropSel = snap.cropSel >= 0 && snap.cropSel < boxEd.cropBoxes.length ? snap.cropSel : -1;
  boxEd.mode = ""; boxEd.temp = null; boxEd.base = null; boxEd.handle = -1;
  boxEd.cropTemp = null; boxEd.cropStart = null; boxEd.undoPending = null;
  drawBoxCanvas(); updateBoxInfo(); syncCropUI(); syncNegDrawUI();
}

function boxUndoCanvas() {
  if ($("boxModal").hidden) return;
  const snap = boxEd.undo.pop();
  if (!snap) { toast("没有可撤销的画布操作"); return; }
  boxEd.redo.push(boxSnapshot());
  if (boxEd.redo.length > BOX_UNDO_MAX) boxEd.redo.shift();
  boxApplySnap(snap);
}

function boxRedoCanvas() {
  if ($("boxModal").hidden) return;
  const snap = boxEd.redo.pop();
  if (!snap) { toast("没有可恢复的画布操作"); return; }
  boxEd.undo.push(boxSnapshot());
  if (boxEd.undo.length > BOX_UNDO_MAX) boxEd.undo.shift();
  boxApplySnap(snap);
}

function boxCanvas() { return $("boxCanvas"); }

function layoutBoxCanvas() {
  const cv = boxCanvas();
  const stage = cv.parentElement;
  const r = cv.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width || stage.clientWidth));
  const h = Math.max(1, Math.round(r.height || stage.clientHeight));
  cv.width = w;
  cv.height = h;
  if (boxEd.img) {
    // 底图统一用 960 缓存，框坐标仍以原图像素 (pw/ph) 为基准
    const iw = boxEd.baseW || boxEd.img.naturalWidth;
    const ih = boxEd.baseH || boxEd.img.naturalHeight;
    boxEd.scale = Math.min(w / iw, h / ih);
    boxEd.dw = iw * boxEd.scale;
    boxEd.dh = ih * boxEd.scale;
    boxEd.ox = (w - boxEd.dw) / 2;
    boxEd.oy = (h - boxEd.dh) / 2;
  }
}

function box2canvas(b) {
  return [boxEd.ox + b[0] * boxEd.scale, boxEd.oy + b[1] * boxEd.scale,
    boxEd.ox + b[2] * boxEd.scale, boxEd.oy + b[3] * boxEd.scale];
}

/* 底图已统一为 960 缓存，坐标基准是原图 pw/ph；压缩后按原图尺寸刷新缓存即可 */
function boxImageStale(st) {
  return false;
}

function boxReloadImage() {
  if (!boxEd.id || $("boxModal").hidden) return;
  const id = boxEd.id;
  const st = state.cards.get(id);
  boxEd.baseW = Number(st && st.data && st.data.pw) || 0;
  boxEd.baseH = Number(st && st.data && st.data.ph) || 0;
  $("boxInfo").textContent = "加载图片…";
  const im = new Image();
  im.onload = () => {
    if (boxEd.id !== id) return;
    if (!boxEd.baseW) boxEd.baseW = im.naturalWidth;
    if (!boxEd.baseH) boxEd.baseH = im.naturalHeight;
    boxEd.img = im;
    layoutBoxCanvas();
    drawBoxCanvas();
    updateBoxInfo();
  };
  im.src = `/api/thumb/${id}?size=960&t=${Date.now()}`;
}

function handlePoints(b) {
  const [x1, y1, x2, y2] = box2canvas(b);
  return [[x1, y1], [x2, y1], [x2, y2], [x1, y2],
    [(x1 + x2) / 2, y1], [x2, (y1 + y2) / 2],
    [(x1 + x2) / 2, y2], [x1, (y1 + y2) / 2]];
}

function hitHandleOn(b, p) {
  if (!b) return -1;
  const hs = handlePoints(b);
  for (let i = 0; i < hs.length; i++) {
    if (Math.abs(p.x - hs[i][0]) <= 9 && Math.abs(p.y - hs[i][1]) <= 9) return i;
  }
  return -1;
}

function handleCursor(h) {
  if (h === 0 || h === 2) return "nwse-resize";
  if (h === 1 || h === 3) return "nesw-resize";
  if (h === 4 || h === 6) return "ns-resize";
  if (h === 5 || h === 7) return "ew-resize";
  return "crosshair";
}

function hitHandle(p) {
  if (boxEd.sel < 0) return -1;
  return hitHandleOn(boxEd.boxes[boxEd.sel], p);
}

function hitNegHandle(p) {
  if (boxEd.negSel < 0 || !boxEd.negBoxes[boxEd.negSel]) return -1;
  return hitHandleOn(boxEd.negBoxes[boxEd.negSel], p);
}

function hitCropHandle(p) {
  if (boxEd.cropSel < 0 || !boxEd.cropBoxes[boxEd.cropSel]) return -1;
  return hitHandleOn(boxEd.cropBoxes[boxEd.cropSel], p);
}

function insideBox(b, p) {
  return p.x >= b[0] && p.x <= b[2] && p.y >= b[1] && p.y <= b[3];
}

function drawBoxCanvas() {
  const cv = boxCanvas();
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (boxEd.img) ctx.drawImage(boxEd.img, boxEd.ox, boxEd.oy, boxEd.dw, boxEd.dh);
  const isNegSample = !!(boxEd.sample && boxEd.sample.kind === "neg");
  const draw = (b, sel) => {
    const [x1, y1, x2, y2] = box2canvas(b);
    ctx.fillStyle = sel ? "rgba(76,141,255,.18)" : "rgba(46,204,113,.14)";
    ctx.strokeStyle = sel ? "#4c8dff" : "rgba(70,240,140,.95)";
    ctx.lineWidth = sel ? 3 : 2;
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (sel) {
      ctx.fillStyle = "#4c8dff";
      for (const [hx, hy] of handlePoints(b)) {
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
      }
    }
  };
  const drawNeg = (b, sel) => {
    const [x1, y1, x2, y2] = box2canvas(b);
    ctx.save();
    ctx.fillStyle = sel ? "rgba(255,43,214,.28)" : "rgba(255,43,214,.18)";
    ctx.strokeStyle = sel ? "#ff8af0" : "#ff2bd6";
    ctx.lineWidth = sel ? 3.5 : 2.5;
    ctx.shadowColor = "rgba(0,0,0,.85)";
    ctx.shadowBlur = 4;
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (sel) {
      ctx.shadowBlur = 0;
      ctx.fillStyle = "#ff8af0";
      ctx.strokeStyle = "#160616";
      ctx.lineWidth = 1;
      for (const [hx, hy] of handlePoints(b)) {
        ctx.fillRect(hx - 4, hy - 4, 8, 8);
        ctx.strokeRect(hx - 4, hy - 4, 8, 8);
      }
    }
    ctx.restore();
  };
  boxEd.boxes.forEach((b, i) => (isNegSample ? drawNeg : draw)(b, i === boxEd.sel));
  (boxEd.negBoxes || []).forEach((b, i) => drawNeg(b, i === boxEd.negSel));
  const drawCrop = (b, temp, idx) => {
    const sel = !temp && idx === boxEd.cropSel;
    const [x1, y1, x2, y2] = box2canvas(b);
    ctx.fillStyle = sel ? "rgba(76,141,255,.22)" : "rgba(76,141,255,.11)";
    ctx.strokeStyle = temp ? "rgba(140,190,255,.95)" : (sel ? "#78b4ff" : "#4c8dff");
    ctx.lineWidth = sel ? 3 : 2;
    ctx.setLineDash(sel ? [6, 3] : [8, 5]);
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    const w = Math.round(b[2] - b[0]), h = Math.round(b[3] - b[1]);
    const label = temp
      ? `裁剪（${w}×${h}）`
      : (sel ? `裁剪 ${idx + 1} · ${w}×${h}` : `裁剪 ${idx + 1}`);
    ctx.font = sel ? "bold 12px 'Segoe UI', sans-serif" : "12px 'Segoe UI', sans-serif";
    const tw = ctx.measureText(label).width;
    const ly = Math.max(14, y1 - 5);
    ctx.fillStyle = "rgba(10,16,28,.72)";
    ctx.fillRect(x1 + 2, ly - 12, tw + 8, 16);
    ctx.fillStyle = sel ? "#b8d7ff" : "#8ab4ff";
    ctx.fillText(label, x1 + 6, ly);
    if (sel) {
      ctx.fillStyle = "#78b4ff";
      ctx.strokeStyle = "#0b1220";
      ctx.lineWidth = 1;
      for (const [hx, hy] of handlePoints(b)) {
        ctx.fillRect(hx - 5, hy - 5, 10, 10);
        ctx.strokeRect(hx - 5, hy - 5, 10, 10);
      }
    }
  };
  (boxEd.cropBoxes || []).forEach((b, i) => drawCrop(b, false, i));
  if (boxEd.cropTemp) drawCrop(boxEd.cropTemp, true, 0);
  if (boxEd.temp) {
    const [x1, y1, x2, y2] = box2canvas(boxEd.temp);
    const isNeg = boxEd.mode === "negnew" || isNegSample;
    ctx.save();
    ctx.fillStyle = isNeg ? "rgba(255,43,214,.22)" : "rgba(242,204,96,.16)";
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.strokeStyle = isNeg ? "#ff66e5" : "#f2cc60";
    ctx.lineWidth = isNeg ? 2.5 : 2;
    if (isNeg) {
      ctx.shadowColor = "rgba(0,0,0,.85)";
      ctx.shadowBlur = 4;
    }
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.restore();
  }
  if (boxEd.pointer && (boxEd.mode === "new" || boxEd.mode === "move"
    || boxEd.mode === "resize" || boxEd.mode === "negnew"
    || boxEd.mode === "negmove" || boxEd.mode === "negresize"
    || boxEd.mode === "cropnew" || boxEd.mode === "cropmove"
    || boxEd.mode === "cropresize")) {
    ctx.strokeStyle = "rgba(242,204,96,.55)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(boxEd.pointer.x, 0); ctx.lineTo(boxEd.pointer.x, cv.height);
    ctx.moveTo(0, boxEd.pointer.y); ctx.lineTo(cv.width, boxEd.pointer.y);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function updateBoxInfo() {
  const n = boxEd.boxes.length;
  const nn = (boxEd.negBoxes || []).length;
  const isNegSample = !!(boxEd.sample && boxEd.sample.kind === "neg");
  let text = isNegSample ? `负${n}` : (nn ? `正${n} / 负${nn}（双副本）` : `正${n}`);
  if (boxEd.negSel >= 0 && boxEd.negBoxes[boxEd.negSel]) {
    const b = boxEd.negBoxes[boxEd.negSel];
    text += ` · 选中负框 #${boxEd.negSel + 1}（${Math.round(b[2] - b[0])}×${Math.round(b[3] - b[1])}）`;
  } else if (boxEd.sel >= 0 && boxEd.boxes[boxEd.sel]) {
    const b = boxEd.boxes[boxEd.sel];
    text += ` · 选中 #${boxEd.sel + 1}（${Math.round(b[2] - b[0])}×${Math.round(b[3] - b[1])}）`;
  }
  if (boxEd.cropBoxes.length) text += ` · 裁剪框 ${boxEd.cropBoxes.length} 个`;
  if (boxEd.cropSel >= 0 && boxEd.cropBoxes[boxEd.cropSel]) {
    const cb = boxEd.cropBoxes[boxEd.cropSel];
    text += `（选中 #${boxEd.cropSel + 1} · ${Math.round(cb[2] - cb[0])}×${Math.round(cb[3] - cb[1])}）`;
  }
  if (boxEd.negDrawMode) {
    text += " · 画负框模式（品红）：拖空白新增 / 拖框内平移 / 拖角缩放 / Delete 删除 / Ctrl+Z 撤销 / Ctrl+Y 恢复";
  } else if (boxEd.sample) {
    text += " · 右键切正负 / 拖空白新增 / 拖角缩放 / Delete 删除 / Ctrl+Z 撤销 / Ctrl+Y 恢复";
  } else if (boxEd.cropMode) {
    text += " · 裁剪模式：拖空白新增 / 拖框内平移 / 拖角缩放 / Delete 删除选中 / Ctrl+Z 撤销 / Ctrl+Y 恢复";
  } else {
    text += " · 右键切正负 / 拖空白新增 / 拖角缩放 / Delete 删除 / Shift+拖画裁剪 / Ctrl+Z 撤销 / Ctrl+Y 恢复";
  }
  const el = $("boxInfo");
  el.textContent = text;
  el.title = text;
}

/* ---------------- 弹窗内标签 / 复制 / 撤销 ---------------- */
function boxCBoxes() {
  return [...$("boxC").querySelectorAll("input")];
}

function boxFishBoxes() {
  return [...$("boxFish").querySelectorAll("input")];
}

function boxCValue() {
  const checked = boxCBoxes().filter((b) => b.checked).map((b) => b.value);
  return C_BASE_OPTS.find((b) => checked.includes(b)) || "";
}

function boxFishValue() {
  const boxes = boxFishBoxes();
  if (boxes.find((b) => b.value === "鱼嘴" && b.checked)) return 1;
  if (boxes.find((b) => b.value === "非鱼嘴" && b.checked)) return 0;
  return -1;
}

function boxSetC(val) {
  const parts = (val || "").split("+");
  const base = C_BASE_OPTS.find((b) => parts.includes(b)) || "";
  for (const cb of boxCBoxes()) cb.checked = cb.value === base;
}

function boxSetFish(v) {
  const n = Number(v);
  for (const cb of boxFishBoxes()) {
    cb.checked = cb.value === "鱼嘴" ? n === 1
      : cb.value === "非鱼嘴" ? n === 0 : false;
  }
}

function boxTagLock() {
  const wood = $("boxH").value === "木履";
  $("boxT").disabled = wood;
  for (const cb of [...boxCBoxes(), ...boxFishBoxes()]) cb.disabled = wood;
  if (wood) { $("boxT").value = ""; boxSetC(""); boxSetFish(-1); }
}

function syncCarryBtn() {
  const b = $("boxCarryBtn");
  if (!b) return;
  b.textContent = boxEd.carry ? "继承 开" : "继承 关";
  b.classList.toggle("active", !!boxEd.carry);
}

function boxTagGroupOf(st) {
  const o = (st && st.origLabels) || {};
  if (o.g || o.h === "木履") return { h: "木履", t: "", c: "", f: -1 };
  return { h: o.h || "", t: o.t || "", c: o.c || "",
           f: o.f === undefined ? -1 : Number(o.f) };
}

function boxFishText(v) {
  return Number(v) === 1 ? "鱼嘴" : Number(v) === 0 ? "非鱼嘴" : "未知";
}

function boxOrigText(st) {
  const g = boxTagGroupOf(st);
  if (g.h === "木履") return "木履 · 无视跟高";
  return `跟高 ${g.h || ATTR_TEXT.skip} · 透明 ${g.t || ATTR_TEXT.skip} · 鞋型 ${g.c || ATTR_TEXT.skip}`
    + ` · 鱼嘴 ${boxFishText(g.f)}`;
}

function boxManualTags() {
  const h = $("boxH").value;
  if (h === "木履") return { h, t: "", c: "", f: -1 };
  return { h, t: $("boxT").value, c: boxCValue(), f: boxFishValue() };
}

function boxCardTags(st) {
  const h = st.hSel.value;
  if (h === "木履") return { h, t: "", c: "", f: -1 };
  return { h, t: st.tSel.value, c: st.getC(), f: st.getFish() };
}

function boxTagsSame(a, b) {
  return (a.h || "") === (b.h || "") && (a.t || "") === (b.t || "")
    && (a.c || "") === (b.c || "")
    && Number(a.f === undefined ? -1 : a.f) === Number(b.f === undefined ? -1 : b.f);
}

function syncBoxTags(st, carry) {
  if (!st) return;
  // 原始识别组只读展示
  $("boxOrigTags").textContent = boxOrigText(st);
  const orig = boxTagGroupOf(st);
  const card = boxCardTags(st);
  // 未复制且未改过标签：默认读原始识别；已复制/已修改：读列表页当前标签
  const use = carry || (st.moved || !boxTagsSame(card, orig) ? card : orig);
  $("boxH").value = use.h || "";
  $("boxT").value = use.t || "";
  boxSetC(use.c || "");
  boxSetFish(use.f === undefined ? -1 : use.f);
  $("boxRefined").checked = !!st.boxRefined;
  boxEd.tagBaseline = boxManualTags();
  const wood = $("boxH").value === "木履";
  const moved = !!st.moved;
  const locked = moved || !!st.splitIgnored;
  $("boxH").disabled = locked;
  $("boxT").disabled = locked || wood;
  for (const cb of [...boxCBoxes(), ...boxFishBoxes()]) cb.disabled = locked || wood;
  $("boxPosBtn").hidden = locked;
  $("boxPosBtn").textContent = st.data && st.data.inplace ? "保存修改" : "复制样本";
  $("boxNegBtn").hidden = true;
  $("boxSplitBtn").hidden = locked;
  $("boxUndoBtn").hidden = !moved || st.undoBtn.hidden;
  $("boxUndoBtn").textContent = st.action === "positive" ? "撤销复制（正样本）"
    : st.action === "negative" ? "撤销复制（负样本）" : "撤销复制";
  $("boxSave").disabled = !!st.splitIgnored;
  syncBoxCount();
}

function pushBoxTagsToCard(st) {
  if (!st || st.moved || st.splitIgnored) return;
  const h = $("boxH").value;
  st.hSel.value = h;
  st.hSel.dispatchEvent(new Event("change"));
  if (h !== "木履") {
    st.tSel.value = $("boxT").value;
    st.setC(boxCValue());
    st.setFish(boxFishValue());
    syncHistory();
    scheduleDraft(st);
  }
}

async function boxMove(action) {
  const st = state.cards.get(boxEd.id);
  if (!st || st.moved || st.splitIgnored) return;
  // 复制样本使用「人工修改」标签组
  const manual = boxManualTags();
  // 未点保存也先把当前画框、标签提交到卡片，再复制样本
  st.boxRefined = $("boxRefined").checked || !boxesEqual(boxEd.boxes, boxEd.orig);
  pushBoxTagsToCard(st);
  commitBoxEditor();
  // 同时落一份草稿：复制后源图若被重新扫描，仍能恢复这次编辑的框和标签
  const dp = draftPayload(st);
  if (dp && dp.changed) {
    fetch("/api/draft/save", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: [dp] }),
    }).catch(() => {});
  }
  const ok = await moveOne(st.data.id, action);
  if (ok) {
    boxEd.boxes = cloneBoxes(st.boxes);
    boxEd.orig = cloneBoxes(st.origBoxes);
    boxEd.negBoxes = cloneBoxes(st.negBoxes || []);
    boxEd.negOrig = cloneBoxes(st.origNegBoxes || st.negBoxes || []);
    syncBoxTags(st);
    // 复制成功后自动切到下一张；归入正样本且继承开启时沿用本张人工修改，否则读取下一张原始识别
    if (boxNextCard(st.action === "positive" && boxEd.carry ? manual : null)) return;
    // 留在当前图（如最后一张）时：同步压缩后的像素基准宽高，并重算画布布局，避免框偏移
    const newPw = Number(st.data && st.data.pw) || 0;
    const newPh = Number(st.data && st.data.ph) || 0;
    if (newPw && newPh) {
      boxEd.baseW = newPw;
      boxEd.baseH = newPh;
    }
    if (boxImageStale(st)) { boxReloadImage(); return; }
    layoutBoxCanvas();
    drawBoxCanvas();
    updateBoxInfo();
    const curId = st.data.id;
    requestAnimationFrame(() => {
      if (!boxEd.sample && boxEd.id === curId && !$("boxModal").hidden) {
        layoutBoxCanvas();
        drawBoxCanvas();
      }
    });
  } else {
    syncBoxTags(st);
  }
}

function boxNextCard(carry) {
  // 复制后当前卡片可能已被筛选隐藏（如“未操作”），按 DOM 顺序从当前位置向后找下一张可见卡片
  const all = [...$("grid").querySelectorAll(".card")];
  const cur = all.findIndex((el) => el.dataset.id === boxEd.id);
  if (cur < 0) return false;
  for (let i = cur + 1; i < all.length; i++) {
    const el = all[i];
    if (el.classList.contains("filtered-out")) continue;
    if (!state.cards.has(el.dataset.id)) continue;
    openBoxEditor(el.dataset.id, carry);
    return true;
  }
  return false;
}

async function boxUndo() {
  const st = state.cards.get(boxEd.id);
  if (!st || !st.moved) return;
  await undoOne(st.data.id);
  syncBoxTags(st);
  if (!st.moved) {
    boxEd.boxes = cloneBoxes(st.boxes);
    boxEd.orig = cloneBoxes(st.origBoxes);
    boxEd.negBoxes = cloneBoxes(st.negBoxes || []);
    boxEd.negOrig = cloneBoxes(st.origNegBoxes || st.negBoxes || []);
    const newPw = Number(st.data && st.data.pw) || 0;
    const newPh = Number(st.data && st.data.ph) || 0;
    if (newPw && newPh) {
      boxEd.baseW = newPw;
      boxEd.baseH = newPh;
    }
    if (boxImageStale(st)) { boxReloadImage(); return; }
    layoutBoxCanvas();
    drawBoxCanvas();
    updateBoxInfo();
    const curId = st.data.id;
    requestAnimationFrame(() => {
      if (!boxEd.sample && boxEd.id === curId && !$("boxModal").hidden) {
        layoutBoxCanvas();
        drawBoxCanvas();
      }
    });
  }
}

function eventPoint(e) {
  const cv = boxCanvas();
  const r = cv.getBoundingClientRect();
  const sx = r.width ? cv.width / r.width : 1;
  const sy = r.height ? cv.height / r.height : 1;
  return { x: (e.clientX - r.left) * sx, y: (e.clientY - r.top) * sy };
}

function toImage(p) {
  const iw = boxEd.baseW || (boxEd.img ? boxEd.img.naturalWidth : 1);
  const ih = boxEd.baseH || (boxEd.img ? boxEd.img.naturalHeight : 1);
  return {
    x: Math.max(0, Math.min(iw, (p.x - boxEd.ox) / boxEd.scale)),
    y: Math.max(0, Math.min(ih, (p.y - boxEd.oy) / boxEd.scale)),
  };
}

function normalizeBox(b) {
  const x1 = Math.min(b[0], b[2]), x2 = Math.max(b[0], b[2]);
  const y1 = Math.min(b[1], b[3]), y2 = Math.max(b[1], b[3]);
  return [x1, y1, x2, y2];
}

function clampBox(b) {
  const iw = boxEd.baseW || (boxEd.img ? boxEd.img.naturalWidth : 1);
  const ih = boxEd.baseH || (boxEd.img ? boxEd.img.naturalHeight : 1);
  return [Math.max(0, Math.min(iw, b[0])), Math.max(0, Math.min(ih, b[1])),
    Math.max(0, Math.min(iw, b[2])), Math.max(0, Math.min(ih, b[3]))];
}

function bindBoxCanvas() {
  const cv = boxCanvas();
  const toggleBoxAtEvent = (e) => {
    if (!boxEd.img || boxEd.cropMode) return false;
    if (boxEd.sample && boxEd.sample.kind === "neg") return false;
    if (!boxEd.sample && boxEd.id) {
      const st = state.cards.get(boxEd.id);
      if (st && (st.moved || st.splitIgnored)) return false;
    }
    const ip = toImage(eventPoint(e));
    const findHit = (arr) => {
      for (let i = arr.length - 1; i >= 0; i--) {
        if (insideBox(arr[i], ip)) return i;
      }
      return -1;
    };
    const posHit = findHit(boxEd.boxes);
    const negHit = findHit(boxEd.negBoxes);
    if (posHit < 0 && negHit < 0) return false;
    boxPushUndo(boxSnapshot());
    const toggleNegToPos = negHit >= 0 && (boxEd.negDrawMode || posHit < 0);
    if (toggleNegToPos) {
      const [b] = boxEd.negBoxes.splice(negHit, 1);
      boxEd.boxes.push(b);
      boxEd.negSel = -1;
      boxEd.sel = boxEd.boxes.length - 1;
    } else {
      const [b] = boxEd.boxes.splice(posHit, 1);
      boxEd.negBoxes.push(b);
      boxEd.sel = -1;
      boxEd.negSel = boxEd.negBoxes.length - 1;
    }
    drawBoxCanvas();
    updateBoxInfo();
    return true;
  };
  cv.addEventListener("mousedown", (e) => {
    if (e.button === 2) {
      e.preventDefault();
      e.stopPropagation();
    }
  });
  cv.addEventListener("pointerdown", (e) => {
    if (e.button === 2) {
      e.preventDefault();
      e.stopPropagation();
      boxEd.lastRightDownTs = Date.now();
      toggleBoxAtEvent(e);
      return;
    }
    if (!boxEd.img || e.button !== 0) return;
    boxEd.undoPending = boxSnapshot();
    cv.setPointerCapture(e.pointerId);
    const p = eventPoint(e);
    boxEd.pointer = p;
    const ip = toImage(p);
    // 样本管理模式下不画蓝色裁剪框；裁剪模式下支持选中、平移、8 点缩放和新增
    if (!boxEd.sample && (e.shiftKey || boxEd.cropMode)) {
      const chi = hitCropHandle(p);
      if (chi >= 0) {
        boxEd.mode = "cropresize"; boxEd.handle = chi;
        boxEd.base = cloneBoxes([boxEd.cropBoxes[boxEd.cropSel]])[0];
        boxEd.sel = -1;
        drawBoxCanvas(); updateBoxInfo();
        return;
      }
      let chit = -1;
      for (let i = boxEd.cropBoxes.length - 1; i >= 0; i--) {
        if (insideBox(boxEd.cropBoxes[i], ip)) { chit = i; break; }
      }
      if (chit >= 0 && !e.shiftKey) {
        boxEd.cropSel = chit;
        boxEd.mode = "cropmove";
        boxEd.start = ip;
        boxEd.base = cloneBoxes([boxEd.cropBoxes[chit]])[0];
        boxEd.sel = -1;
        drawBoxCanvas(); updateBoxInfo();
        return;
      }
      boxEd.mode = "cropnew";
      boxEd.cropStart = ip;
      boxEd.cropTemp = [ip.x, ip.y, ip.x, ip.y];
      boxEd.cropSel = -1;
      boxEd.sel = -1;
      drawBoxCanvas();
      updateBoxInfo();
      return;
    }
    const nhi = hitNegHandle(p);
    const hi = hitHandle(p);
    if (nhi >= 0 && (boxEd.negDrawMode || hi < 0)) {
      boxEd.mode = "negresize"; boxEd.handle = nhi;
      boxEd.base = cloneBoxes([boxEd.negBoxes[boxEd.negSel]])[0];
      boxEd.sel = -1; boxEd.cropSel = -1;
    } else if (hi >= 0) {
      boxEd.mode = "resize"; boxEd.handle = hi;
      boxEd.base = cloneBoxes([boxEd.boxes[boxEd.sel]])[0];
      boxEd.negSel = -1; boxEd.cropSel = -1;
    } else {
      // 无论是否开启“画负框模式”，左键点中绿框或红框均可直接选中、拖动、缩放和删除
      let hit = -1;
      for (let i = boxEd.boxes.length - 1; i >= 0; i--) {
        if (insideBox(boxEd.boxes[i], ip)) { hit = i; break; }
      }
      let nhit = -1;
      for (let i = boxEd.negBoxes.length - 1; i >= 0; i--) {
        if (insideBox(boxEd.negBoxes[i], ip)) { nhit = i; break; }
      }
      const pickNeg = nhit >= 0 && (boxEd.negDrawMode || hit < 0);
      const pickPos = hit >= 0 && !pickNeg;
      if (pickNeg) {
        boxEd.negSel = nhit;
        boxEd.sel = -1; boxEd.cropSel = -1;
        boxEd.mode = "negmove";
        boxEd.start = ip;
        boxEd.base = cloneBoxes([boxEd.negBoxes[nhit]])[0];
      } else if (pickPos) {
        boxEd.sel = hit;
        boxEd.negSel = -1; boxEd.cropSel = -1;
        boxEd.mode = "move";
        boxEd.start = ip;
        boxEd.base = cloneBoxes([boxEd.boxes[hit]])[0];
      } else if (boxEd.negDrawMode) {
        boxEd.mode = "negnew";
        boxEd.start = ip;
        boxEd.temp = [ip.x, ip.y, ip.x, ip.y];
        boxEd.negSel = -1; boxEd.sel = -1; boxEd.cropSel = -1;
      } else {
        boxEd.mode = "new";
        boxEd.start = ip;
        boxEd.temp = [ip.x, ip.y, ip.x, ip.y];
        boxEd.sel = -1; boxEd.negSel = -1; boxEd.cropSel = -1;
      }
    }
    drawBoxCanvas();
    updateBoxInfo();
  });
  cv.addEventListener("pointermove", (e) => {
    if (!boxEd.img) return;
    const p = eventPoint(e);
    boxEd.pointer = p;
    const ip = toImage(p);
    if (!boxEd.mode) {
      // 未拖拽时根据悬停位置动态切换光标
      if (!boxEd.sample && boxEd.cropMode) {
        const chi = hitCropHandle(p);
        if (chi >= 0) { cv.style.cursor = handleCursor(chi); return; }
        for (let i = boxEd.cropBoxes.length - 1; i >= 0; i--) {
          if (insideBox(boxEd.cropBoxes[i], ip)) { cv.style.cursor = "move"; return; }
        }
        cv.style.cursor = "crosshair";
        return;
      }
      const nhi = hitNegHandle(p);
      const hi = hitHandle(p);
      if (nhi >= 0 && (boxEd.negDrawMode || hi < 0)) { cv.style.cursor = handleCursor(nhi); return; }
      if (hi >= 0) { cv.style.cursor = handleCursor(hi); return; }
      for (let i = boxEd.boxes.length - 1; i >= 0; i--) {
        if (insideBox(boxEd.boxes[i], ip)) { cv.style.cursor = "move"; return; }
      }
      for (let i = boxEd.negBoxes.length - 1; i >= 0; i--) {
        if (insideBox(boxEd.negBoxes[i], ip)) { cv.style.cursor = "move"; return; }
      }
      cv.style.cursor = "crosshair";
      return;
    }
    if (boxEd.mode === "cropnew" && boxEd.cropTemp) {
      boxEd.cropTemp = normalizeBox(
        [boxEd.cropStart.x, boxEd.cropStart.y, ip.x, ip.y]);
    } else if (boxEd.mode === "cropmove" && boxEd.cropSel >= 0) {
      const dx = ip.x - boxEd.start.x, dy = ip.y - boxEd.start.y;
      boxEd.cropBoxes[boxEd.cropSel] = clampBox([
        boxEd.base[0] + dx, boxEd.base[1] + dy,
        boxEd.base[2] + dx, boxEd.base[3] + dy]);
    } else if (boxEd.mode === "cropresize" && boxEd.cropSel >= 0) {
      let [x1, y1, x2, y2] = boxEd.base;
      const h = boxEd.handle;
      if (h === 0 || h === 3 || h === 7) x1 = ip.x;
      if (h === 1 || h === 2 || h === 5) x2 = ip.x;
      if (h === 0 || h === 1 || h === 4) y1 = ip.y;
      if (h === 2 || h === 3 || h === 6) y2 = ip.y;
      boxEd.cropBoxes[boxEd.cropSel] = clampBox(normalizeBox([x1, y1, x2, y2]));
    } else if (boxEd.mode === "negnew") {
      boxEd.temp = normalizeBox([boxEd.start.x, boxEd.start.y, ip.x, ip.y]);
    } else if (boxEd.mode === "negmove" && boxEd.negSel >= 0) {
      const dx = ip.x - boxEd.start.x, dy = ip.y - boxEd.start.y;
      boxEd.negBoxes[boxEd.negSel] = clampBox([
        boxEd.base[0] + dx, boxEd.base[1] + dy,
        boxEd.base[2] + dx, boxEd.base[3] + dy]);
    } else if (boxEd.mode === "negresize" && boxEd.negSel >= 0) {
      let [x1, y1, x2, y2] = boxEd.base;
      const h = boxEd.handle;
      if (h === 0 || h === 3 || h === 7) x1 = ip.x;
      if (h === 1 || h === 2 || h === 5) x2 = ip.x;
      if (h === 0 || h === 1 || h === 4) y1 = ip.y;
      if (h === 2 || h === 3 || h === 6) y2 = ip.y;
      boxEd.negBoxes[boxEd.negSel] = clampBox(normalizeBox([x1, y1, x2, y2]));
    } else if (boxEd.mode === "new") {
      boxEd.temp = normalizeBox([boxEd.start.x, boxEd.start.y, ip.x, ip.y]);
    } else if (boxEd.mode === "move") {
      const dx = ip.x - boxEd.start.x, dy = ip.y - boxEd.start.y;
      boxEd.boxes[boxEd.sel] = clampBox([
        boxEd.base[0] + dx, boxEd.base[1] + dy,
        boxEd.base[2] + dx, boxEd.base[3] + dy]);
    } else if (boxEd.mode === "resize") {
      let [x1, y1, x2, y2] = boxEd.base;
      const h = boxEd.handle;
      if (h === 0 || h === 3 || h === 7) x1 = ip.x;
      if (h === 1 || h === 2 || h === 5) x2 = ip.x;
      if (h === 0 || h === 1 || h === 4) y1 = ip.y;
      if (h === 2 || h === 3 || h === 6) y2 = ip.y;
      boxEd.boxes[boxEd.sel] = clampBox(normalizeBox([x1, y1, x2, y2]));
    }
    drawBoxCanvas();
    if (boxEd.mode === "cropmove" || boxEd.mode === "cropresize"
      || boxEd.mode === "negmove" || boxEd.mode === "negresize") updateBoxInfo();
  });
  cv.addEventListener("pointerup", () => {
    if (boxEd.mode === "cropnew" && boxEd.cropTemp) {
      const b = boxEd.cropTemp;
      if (b[2] - b[0] >= 8 && b[3] - b[1] >= 8) {
        boxEd.cropBoxes.push(b);
        boxEd.cropSel = boxEd.cropBoxes.length - 1;
      }
      syncCropUI();
    } else if (boxEd.mode === "negnew" && boxEd.temp) {
      const b = boxEd.temp;
      if (b[2] - b[0] >= 5 && b[3] - b[1] >= 5) {
        boxEd.negBoxes.push(b);
        boxEd.negSel = boxEd.negBoxes.length - 1;
      }
    } else if (boxEd.mode === "new" && boxEd.temp) {
      const b = boxEd.temp;
      if (b[2] - b[0] >= 5 && b[3] - b[1] >= 5) {
        boxEd.boxes.push(b);
        boxEd.sel = boxEd.boxes.length - 1;
      }
    }
    // 仅当本次拖拽真的改动了框、负框或裁剪框时，才记录一步撤销
    if (boxEd.undoPending
      && (!boxesEqual(boxEd.undoPending.boxes, boxEd.boxes)
        || !boxesEqual(boxEd.undoPending.negBoxes, boxEd.negBoxes)
        || !boxesEqual(boxEd.undoPending.cropBoxes, boxEd.cropBoxes))) {
      boxPushUndo(boxEd.undoPending);
    }
    boxEd.undoPending = null;
    boxEd.mode = ""; boxEd.temp = null; boxEd.base = null; boxEd.handle = -1;
    boxEd.cropTemp = null; boxEd.cropStart = null;
    drawBoxCanvas(); updateBoxInfo();
  });
  cv.addEventListener("pointercancel", () => {
    boxEd.undoPending = null;
    boxEd.mode = ""; boxEd.temp = null; boxEd.base = null; boxEd.handle = -1;
    boxEd.cropTemp = null; boxEd.cropStart = null;
    drawBoxCanvas();
  });
  cv.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (Date.now() - (boxEd.lastRightDownTs || 0) > 400) {
      toggleBoxAtEvent(e);
    }
  });
  // 捕获阶段兜底：右键按下后若鼠标移出画布边界再松开，依然拦截浏览器原生“图片另存为”菜单
  document.addEventListener("contextmenu", (e) => {
    const modal = $("boxModal");
    if (!modal || modal.hidden) return;
    const inStage = e.target === cv || (e.target && e.target.closest && e.target.closest(".box-stage"));
    const recentRight = Date.now() - (boxEd.lastRightDownTs || 0) < 800;
    if (inStage || recentRight) {
      e.preventDefault();
      e.stopPropagation();
    }
  }, true);
}

function boxDelete() {
  if (boxEd.cropMode) {
    if (boxEd.cropBoxes.length) {
      boxPushUndo(boxSnapshot());
      if (boxEd.cropSel >= 0 && boxEd.cropSel < boxEd.cropBoxes.length) {
        boxEd.cropBoxes.splice(boxEd.cropSel, 1);
        boxEd.cropSel = Math.min(boxEd.cropSel, boxEd.cropBoxes.length - 1);
      } else {
        boxEd.cropBoxes.pop();
        boxEd.cropSel = -1;
      }
      syncCropUI();
      drawBoxCanvas(); updateBoxInfo();
    }
    return;
  }
  if (boxEd.negSel >= 0 && boxEd.negSel < boxEd.negBoxes.length) {
    boxPushUndo(boxSnapshot());
    boxEd.negBoxes.splice(boxEd.negSel, 1);
    boxEd.negSel = Math.min(boxEd.negSel, boxEd.negBoxes.length - 1);
    drawBoxCanvas(); updateBoxInfo();
    return;
  }
  if (boxEd.sel < 0 || boxEd.sel >= boxEd.boxes.length) return;
  boxPushUndo(boxSnapshot());
  boxEd.boxes.splice(boxEd.sel, 1);
  boxEd.sel = -1;
  drawBoxCanvas(); updateBoxInfo();
}

function syncNegDrawUI() {
  const btn = $("boxNegDrawMode");
  if (!btn) return;
  const mode = !!boxEd.negDrawMode;
  btn.textContent = mode ? "退出画负框（品红）" : "画负框（品红）";
  btn.classList.toggle("active", mode);
}

function setNegDrawMode(on) {
  boxEd.negDrawMode = !!on;
  if (on && boxEd.cropMode) {
    boxEd.cropMode = false;
    boxEd.cropSel = -1;
    syncCropUI();
  }
  boxEd.mode = ""; boxEd.sel = -1; boxEd.temp = null;
  if (!on) boxEd.negSel = -1;
  else if (boxEd.negBoxes.length && boxEd.negSel < 0) {
    boxEd.negSel = boxEd.negBoxes.length - 1;
  }
  syncNegDrawUI();
  drawBoxCanvas(); updateBoxInfo();
}

function syncCropUI() {
  const mode = !!boxEd.cropMode;
  const show = mode || boxEd.cropBoxes.length > 0;
  $("boxCropMode").textContent = mode ? "退出裁剪模式" : "裁剪单人区域";
  $("boxCropMode").classList.toggle("active", mode);
  $("boxCropMake").hidden = !show;
  $("boxCropClear").hidden = !show;
  $("boxCropMake").disabled = boxEd.cropBoxes.length === 0;
}

function setCropMode(on) {
  boxEd.cropMode = !!on;
  if (on && boxEd.negDrawMode) {
    boxEd.negDrawMode = false;
    boxEd.negSel = -1;
    syncNegDrawUI();
  }
  boxEd.mode = ""; boxEd.sel = -1; boxEd.temp = null;
  if (!on) boxEd.cropSel = -1;
  else if (boxEd.cropBoxes.length && boxEd.cropSel < 0) {
    boxEd.cropSel = boxEd.cropBoxes.length - 1;
  }
  boxEd.cropTemp = null; boxEd.cropStart = null;
  syncCropUI();
  drawBoxCanvas(); updateBoxInfo();
}

async function boxMakeCrops() {
  const st = state.cards.get(boxEd.id);
  if (!st) return;
  if (state.busy) { toast("识别完成后才能操作", true); return; }
  if (!boxEd.cropBoxes.length) { toast("请先拖拽画出蓝色裁剪框", true); return; }
  const boxes = cloneBoxes(boxEd.cropBoxes)
    .map((b) => b.map((v) => Math.round(Number(v))));
  state.busy = true;
  setBusy(true);
  overlay(true, "正在裁剪并识别…");
  try {
    const baseW = Math.round(boxEd.baseW || (boxEd.img ? boxEd.img.naturalWidth : 0));
    const baseH = Math.round(boxEd.baseH || (boxEd.img ? boxEd.img.naturalHeight : 0));
    const d = await api("/api/person/crop", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: boxEd.id, boxes, base_w: baseW, base_h: baseH }),
    });
    if (!d.ok) { toast(d.error || "裁剪失败", true); return; }
    st.data.split_undo = true;
    insertItemsAfter(boxEd.id, d.items || []);
    markSplitIgnored(boxEd.id);
    syncBoxTags(st);
    boxEd.cropBoxes = [];
    boxEd.cropSel = -1;
    boxEd.sel = -1;
    drawBoxCanvas(); updateBoxInfo();
    syncCropUI();
    syncHistory(300);
    toast(d.message || "已生成独立子图");
  } catch (e) {
    toast(e.message, true);
  } finally {
    overlay(false);
    state.busy = false;
    setBusy(false);
  }
}

function commitBoxEditor() {
  if (!boxEd.id) return;
  const st = state.cards.get(boxEd.id);
  if (!st) return;
  // 已拆分/忽略的合照不再把编辑框写回卡片，避免覆盖忽略状态
  if (st.moved || st.splitIgnored) return;
  st.boxes = cloneBoxes(boxEd.boxes);
  st.negBoxes = cloneBoxes(boxEd.negBoxes);
  drawThumbBoxes(st);
  requestAnimationFrame(() => drawThumbBoxes(st));
  if (typeof scheduleDraft === "function") scheduleDraft(st);
}

async function closeBoxEditor({ discard = false } = {}) {
  if (boxEd.sample) {
    if (!discard && boxEd.sampleSaving) return;
    const s = boxEd.sample;
    const it = sampleItem();
    const editSeq = boxEd.sampleEditSeq;
    if (!discard && sampleDirty()) {
      const wantSave = await window.ehConfirm("有未保存的画框/标签修改，是否保存后关闭？", {
        title: "未保存的修改", tone: "warn", okText: "保存并关闭", cancelText: "不保存关闭",
      });
      if (boxEd.sample !== s || boxEd.sampleEditSeq !== editSeq || sampleItem() !== it || boxEd.sampleSaving) return;
      if (wantSave) {
        const ok = await sampleSave({ close: false, silent: true });
        if (!ok) return;
        if (boxEd.sample !== s || boxEd.sampleEditSeq !== editSeq || sampleItem() !== it) return;
      }
    }
    closeSampleModal();
    return;
  }
  if (!discard) commitBoxEditor();
  $("boxModal").hidden = true;
  boxEd.cardLoadSeq += 1;
  boxEd.id = null; boxEd.img = null; boxEd.boxes = []; boxEd.orig = [];
  boxEd.negDrawMode = false; boxEd.negBoxes = []; boxEd.negOrig = []; boxEd.negSel = -1;
  boxEd.sel = -1; boxEd.mode = ""; boxEd.temp = null;
  boxEd.cropMode = false; boxEd.cropBoxes = []; boxEd.cropSel = -1;
  boxEd.cropTemp = null; boxEd.cropStart = null;
  boxEd.undo = []; boxEd.redo = []; boxEd.undoPending = null;
}

function openBoxEditor(id, carry) {
  const st = state.cards.get(id);
  if (!st) return;
  boxEd.sample = null; boxEd.sampleIndex = -1;
  boxEd.sampleLoadSeq += 1;
  boxEd.sampleEditSeq += 1;
  boxEd.cardLoadSeq += 1;
  const loadSeq = boxEd.cardLoadSeq;
  restoreStudioModeUI();
  boxEd.id = id;
  boxEd.boxes = cloneBoxes(st.boxes);
  boxEd.orig = cloneBoxes(st.origBoxes);
  boxEd.negDrawMode = false;
  boxEd.negBoxes = cloneBoxes(st.negBoxes || []);
  boxEd.negOrig = cloneBoxes(boxEd.negBoxes);
  boxEd.negSel = -1;
  boxEd.sel = -1; boxEd.mode = ""; boxEd.temp = null; boxEd.img = null;
  boxEd.cropMode = false; boxEd.cropBoxes = []; boxEd.cropSel = -1;
  boxEd.cropTemp = null; boxEd.cropStart = null;
  boxEd.undo = []; boxEd.redo = []; boxEd.undoPending = null;
  $("boxTitle").textContent = st.data.name || "画框";
  $("boxSub").textContent = st.data.group || "";
  $("boxInfo").textContent = "加载图片…";
  $("boxRefined").checked = !!st.boxRefined;
  syncBoxTags(st, carry);
  syncCropUI();
  syncNegDrawUI();
  $("boxModal").hidden = false;
  const d = st.data || {};
  boxEd.baseW = Number(d.pw) || 0;
  boxEd.baseH = Number(d.ph) || 0;
  const im = new Image();
  im.onload = () => {
    if (boxEd.sample || boxEd.id !== id || loadSeq !== boxEd.cardLoadSeq
      || $("boxModal").hidden) return;
    if (!boxEd.baseW) boxEd.baseW = im.naturalWidth;
    if (!boxEd.baseH) boxEd.baseH = im.naturalHeight;
    boxEd.img = im;
    layoutBoxCanvas();
    drawBoxCanvas();
    updateBoxInfo();
  };
  im.onerror = () => {
    if (boxEd.sample || boxEd.id !== id || loadSeq !== boxEd.cardLoadSeq
      || $("boxModal").hidden) return;
    $("boxInfo").textContent = "图片加载失败";
  };
  im.src = `/api/thumb/${id}?size=960&t=${Date.now()}`;
}

function boxIds() {
  // 严格按列表 DOM 顺序翻页；已复制的卡片也保留，避免跳过导致顺序错乱。
  // 同时跳过被筛选隐藏的卡片，保证上一张/下一张跟随当前筛选结果。
  return [...$("grid").querySelectorAll(".card")]
    .filter((el) => !el.classList.contains("filtered-out"))
    .map((el) => el.dataset.id)
    .filter((id) => state.cards.has(id));
}

function boxStep(dir) {
  if (boxEd.sample) { sampleStep(dir); return; }
  const ids = boxIds();
  if (!ids.length) return;
  commitBoxEditor();
  let k = ids.indexOf(boxEd.id);
  if (k < 0) k = dir > 0 ? -1 : 0;
  k = (k + dir + ids.length) % ids.length;
  openBoxEditor(ids[k]);
}

function syncBoxCount() {
  const el = $("boxCount");
  if (!el) return;
  if (boxEd.sample) {
    const n = boxEd.sample.items ? boxEd.sample.items.length : 0;
    el.textContent = n ? `第 ${boxEd.sampleIndex + 1}/${n}张` : "";
    return;
  }
  const ids = boxIds();
  const k = ids.indexOf(boxEd.id);
  if (k >= 0) {
    el.textContent = `第 ${k + 1}/${ids.length}张`;
    return;
  }
  const st = state.cards.get(boxEd.id);
  el.textContent = st && st.moved ? "已复制" : "";
}

/* ---------------- 样本管理：画框模式 ---------------- */
function sampleItem() {
  const s = boxEd.sample;
  return s && s.items ? s.items[boxEd.sampleIndex] : null;
}

function sampleDir(rel) {
  const p = String(rel || "");
  const i = p.lastIndexOf("/");
  return i >= 0 ? p.slice(0, i) : "";
}

function sampleCFromTags(tags) {
  // 鞋型只取基础类型；鱼嘴由独立的 fish 三态比较
  return C_BASE_OPTS.find((b) => (tags || []).includes(b)) || "";
}

function sampleLabelsOf(it) {
  const a = (it && it.attr) || {};
  const h = (a.h >= 0 && H_OPTS[a.h + 1]) || "";
  const t = (a.t >= 0 && T_OPTS[a.t + 1]) || "";
  let f = a.fish === 1 ? 1 : a.fish === 0 ? 0 : -1;
  if (f === -1 && a.b === 0) f = 0;  // 一字带自动联动非鱼嘴
  return { h, t, c: sampleCFromTags(it && it.tags), f };
}

function sampleAttrFromLabels(labels) {
  if (labels.h === "木履") return { h: -1, t: -1, b: -1, fish: -1, g: 1 };
  const hi = H_OPTS.indexOf(labels.h);
  const ti = T_OPTS.indexOf(labels.t);
  const parts = String(labels.c || "").split("+");
  const base = C_BASE_OPTS.find((b) => parts.includes(b)) || "";
  const fish = Number(labels.f) === 1 ? 1 : Number(labels.f) === 0 ? 0 : -1;
  return {
    h: hi > 0 ? hi - 1 : -1,
    t: ti > 0 ? ti - 1 : -1,
    b: base ? C_BASE_OPTS.indexOf(base) : -1,
    fish,
    g: 0,
  };
}

function sampleLabelsSame(labels, it) {
  const o = sampleLabelsOf(it);
  return (labels.h || "") === (o.h || "") && (labels.t || "") === (o.t || "")
    && (labels.c || "") === (o.c || "")
    && Number(labels.f === undefined ? -1 : labels.f)
      === Number(o.f === undefined ? -1 : o.f);
}

function sampleDirty() {
  if (!boxEd.sample) return false;
  const it = sampleItem();
  if (!it) return false;
  if (!boxesEqual(boxEd.boxes, boxEd.orig)) return true;
  if (boxEd.sample.kind === "pos" && !boxesEqual(boxEd.negBoxes, boxEd.negOrig)) return true;
  return boxEd.sample.kind === "pos" && !sampleLabelsSame(boxManualTags(), it);
}

async function loadBoxReasons() {
  const sel = $("boxNegReason");
  if (!sel) return;
  try {
    const prev = sel.value;
    const d = await api("/api/reasons");
    sel.innerHTML = "";
    const empty = document.createElement("option");
    empty.value = ""; empty.textContent = "不填原因";
    sel.appendChild(empty);
    for (const r of (d.reasons || [])) {
      const op = document.createElement("option");
      op.value = r; op.textContent = r;
      sel.appendChild(op);
    }
    if (prev && [...sel.options].some((o) => o.value === prev)) sel.value = prev;
  } catch (e) {}
}

function setSampleModeUI(kind) {
  const pos = kind === "pos";
  $("boxOrigRow").style.display = "none";
  $("boxManualTags").style.display = pos ? "" : "none";
  $("boxCarryBtn").style.display = "none";
  $("boxNegReason").hidden = !pos;
  $("boxNegReason").style.display = pos ? "" : "none";
  $("boxNegBtn").textContent = pos ? "转为负样本" : "";
  $("boxNegBtn").hidden = !pos;
  $("boxPosBtn").textContent = "保存";
  $("boxPosBtn").hidden = false;
  $("boxUndoBtn").hidden = true;
  $("boxSplitBtn").hidden = true;
  $("boxCropMode").hidden = true;
  if ($("boxNegDrawMode")) $("boxNegDrawMode").hidden = !pos;
  $("boxSave").hidden = true;
  $("boxReset").hidden = true;
  $("boxRefined").parentElement.style.display = "none";
  if (pos) loadBoxReasons();
}

function restoreStudioModeUI() {
  $("boxOrigRow").style.display = "";
  $("boxManualTags").style.display = "";
  $("boxCarryBtn").style.display = "";
  $("boxNegReason").hidden = true;
  $("boxNegReason").style.display = "none";
  $("boxNegBtn").hidden = true;
  $("boxPosBtn").textContent = "复制样本";
  $("boxPosBtn").hidden = false;
  $("boxUndoBtn").hidden = true;
  $("boxSplitBtn").hidden = false;
  $("boxCropMode").hidden = false;
  if ($("boxNegDrawMode")) $("boxNegDrawMode").hidden = false;
  $("boxSave").hidden = false;
  $("boxReset").hidden = false;
  $("boxRefined").parentElement.style.display = "";
  syncSampleSaveUI();
}

function syncSampleSaveUI() {
  const lock = Boolean(boxEd.sample && boxEd.sampleSaving);
  for (const id of ["boxPosBtn", "boxNegBtn", "boxPrev", "boxNext", "boxClose"]) {
    const el = $(id);
    if (el) el.disabled = lock;
  }
}

function closeSampleModal() {
  $("boxModal").hidden = true;
  $("boxModal").style.zIndex = "";
  boxEd.sample = null;
  boxEd.sampleIndex = -1;
  boxEd.sampleLoadSeq += 1;
  boxEd.sampleEditSeq += 1;
  restoreStudioModeUI();
  boxEd.id = null; boxEd.img = null; boxEd.boxes = []; boxEd.orig = [];
  boxEd.negDrawMode = false; boxEd.negBoxes = []; boxEd.negOrig = []; boxEd.negSel = -1;
  boxEd.sel = -1; boxEd.mode = ""; boxEd.temp = null;
  boxEd.cropMode = false; boxEd.cropBoxes = []; boxEd.cropSel = -1;
  boxEd.cropTemp = null; boxEd.cropStart = null;
  boxEd.undo = []; boxEd.redo = []; boxEd.undoPending = null;
}

function loadSampleEditor() {
  const s = boxEd.sample;
  const it = sampleItem();
  if (!s || !it) return;
  boxEd.id = null;
  boxEd.sampleLoadSeq += 1;
  boxEd.sampleEditSeq += 1;
  const seq = boxEd.sampleLoadSeq;
  syncSampleSaveUI();
  boxEd.boxes = []; boxEd.orig = [];
  boxEd.negDrawMode = false; boxEd.negBoxes = []; boxEd.negOrig = []; boxEd.negSel = -1;
  boxEd.sel = -1; boxEd.mode = ""; boxEd.temp = null; boxEd.img = null;
  boxEd.baseW = 0; boxEd.baseH = 0;
  boxEd.pointer = null;
  boxEd.cropMode = false; boxEd.cropBoxes = []; boxEd.cropSel = -1; boxEd.cropTemp = null;
  boxEd.cropStart = null; boxEd.undo = []; boxEd.redo = []; boxEd.undoPending = null;
  setSampleModeUI(s.kind);
  $("boxTitle").textContent = it.name || "画框";
  $("boxSub").textContent = sampleDir(it.rel);
  syncBoxCount();
  $("boxInfo").textContent = "加载图片…";
  const labels = sampleLabelsOf(it);
  $("boxH").value = labels.h;
  $("boxT").value = labels.t;
  boxSetC(labels.c);
  boxSetFish(labels.f);
  syncCropUI();
  syncNegDrawUI();
  $("boxModal").hidden = false;
  const im = new Image();
  im.onload = () => {
    if (!boxEd.sample || seq !== boxEd.sampleLoadSeq) return;
    boxEd.img = im;
    const iw = im.naturalWidth || 1, ih = im.naturalHeight || 1;
    boxEd.baseW = iw; boxEd.baseH = ih;
    boxEd.boxes = (it.boxes_norm || []).map((b) =>
      [b[0] * iw, b[1] * ih, b[2] * iw, b[3] * ih]);
    boxEd.orig = cloneBoxes(boxEd.boxes);
    boxEd.negBoxes = (s.kind === "pos" ? (it.neg_boxes_norm || []) : []).map((b) =>
      [b[0] * iw, b[1] * ih, b[2] * iw, b[3] * ih]);
    boxEd.negOrig = cloneBoxes(boxEd.negBoxes);
    layoutBoxCanvas();
    drawBoxCanvas();
    updateBoxInfo();
  };
  im.onerror = () => { $("boxInfo").textContent = "图片加载失败"; };
  im.src = "/api/samples/img?kind=" + encodeURIComponent(s.kind)
    + "&rel=" + encodeURIComponent(it.rel) + "&thumb=1&t=" + Date.now();
}

function openSampleBoxEditor(opts) {
  if (!opts || !opts.items || !opts.items.length) return;
  if (!$("boxModal").hidden) closeSampleModal();
  // 样本管理弹层层级更高，画框时临时置顶
  $("boxModal").style.zIndex = "200";
  boxEd.sample = opts;
  boxEd.sampleIndex = Math.max(0, Math.min(opts.items.length - 1, opts.index || 0));
  loadSampleEditor();
}
window.openSampleBoxEditor = openSampleBoxEditor;

async function sampleSave(opts) {
  if (boxEd.sampleSaving) return false;
  const o = opts || {};
  const s = boxEd.sample;
  const it = sampleItem();
  if (!s || !it) return false;
  const editSeq = boxEd.sampleEditSeq;
  const targetRel = it.rel;
  const tw = boxEd.baseW || (boxEd.img ? boxEd.img.naturalWidth : 0);
  const th = boxEd.baseH || (boxEd.img ? boxEd.img.naturalHeight : 0);
  const ow = Number(it.w) || 0;
  const oh = Number(it.h) || 0;
  if (!ow || !oh) { toast("缺少原图尺寸，请刷新样本列表后重试", true); return false; }
  const sx = tw ? ow / tw : 1;
  const sy = th ? oh / th : 1;
  const rawBoxesSnap = cloneBoxes(boxEd.boxes);
  const rawNegSnap = s.kind === "pos" ? cloneBoxes(boxEd.negBoxes) : [];
  const boxes = rawBoxesSnap
    .map((b) => [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy])
    .map((b) => b.map((v) => Math.round(v * 10) / 10));
  const negBoxes = s.kind === "pos"
    ? rawNegSnap
      .map((b) => [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy])
      .map((b) => b.map((v) => Math.round(v * 10) / 10))
    : [];
  const labels = boxManualTags();
  const labelsChanged = s.kind === "pos" && !sampleLabelsSame(labels, it);
  const boxChanged = !boxesEqual(rawBoxesSnap, boxEd.orig);
  const negChanged = s.kind === "pos" && !boxesEqual(rawNegSnap, boxEd.negOrig);
  const attr = s.kind === "pos" ? sampleAttrFromLabels(labels) : null;
  const payload = { kind: s.kind, rel: targetRel, boxes };
  if (s.kind === "pos" && (negBoxes.length || negChanged)) payload.neg_boxes = negBoxes;
  if (attr) payload.attr = attr;
  if (boxChanged) payload.box_refined = true;
  if (labelsChanged) payload.hard_example = true;
  const saveToken = ++boxEd.sampleSaveSeq;
  boxEd.sampleSaving = true;
  syncSampleSaveUI();
  let resp = null;
  try {
    resp = await api("/api/samples/boxes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp || !resp.updated) { toast("样本不存在或已被移动", true); return false; }
  } catch (e) {
    toast("保存失败：" + e.message, true);
    return false;
  } finally {
    if (boxEd.sampleSaveSeq === saveToken) {
      boxEd.sampleSaving = false;
      syncSampleSaveUI();
    }
  }
  it.boxes_norm = boxes.map((b) => [
    Math.round((b[0] / ow) * 100000) / 100000,
    Math.round((b[1] / oh) * 100000) / 100000,
    Math.round((b[2] / ow) * 100000) / 100000,
    Math.round((b[3] / oh) * 100000) / 100000,
  ]);
  if (s.kind === "pos") {
    it.neg_boxes_norm = negBoxes.map((b) => [
      Math.round((b[0] / ow) * 100000) / 100000,
      Math.round((b[1] / oh) * 100000) / 100000,
      Math.round((b[2] / ow) * 100000) / 100000,
      Math.round((b[3] / oh) * 100000) / 100000,
    ]);
  }
  it.box_count = boxes.length;
  if (boxChanged) it.box_refined = true;
  if (attr) {
    it.attr = attr;
    if (attr.g) {
      it.tags = ["木履"];
    } else {
      const tags = [];
      if (attr.h >= 0 && H_OPTS[attr.h + 1]) tags.push(H_OPTS[attr.h + 1]);
      if (attr.t >= 0 && T_OPTS[attr.t + 1]) tags.push(T_OPTS[attr.t + 1]);
      if (attr.b >= 0) tags.push(C_BASE_OPTS[attr.b]);
      if (attr.fish === 1) tags.push("鱼嘴");
      it.tags = tags;
    }
    if (labelsChanged) it.hard_example = true;
  }
  if (s.onSaved) s.onSaved(it);
  const stillSame = (
    boxEd.sample === s
    && boxEd.sampleEditSeq === editSeq
    && sampleItem() === it
    && !$("boxModal").hidden
  );
  if (!stillSame) return false;
  if (s.kind === "pos") {
    boxEd.negOrig = cloneBoxes(rawNegSnap);
    if (resp && resp.neg_box_count && !o.silent) {
      toast(`已保存正样本，并同步生成负样本副本（${resp.neg_box_count}个负框）`);
    }
  }
  boxEd.orig = cloneBoxes(rawBoxesSnap);
  if (!o.silent) toast("已保存");
  if (o.close !== false) {
    closeSampleModal();
  }
  return true;
}

async function sampleSaveNext() {
  if (boxEd.sampleSaving) return;
  const s = boxEd.sample;
  const it = sampleItem();
  const editSeq = boxEd.sampleEditSeq;
  if (!s || !it) return;
  const ok = await sampleSave({ close: false, silent: true });
  if (!ok) return;
  if (boxEd.sample !== s || boxEd.sampleEditSeq !== editSeq || sampleItem() !== it) return;
  toast("已保存，自动到下一张");
  if (!s.items.length) return;
  boxEd.sampleIndex = (boxEd.sampleIndex + 1) % s.items.length;
  loadSampleEditor();
}

async function sampleStep(dir) {
  if (boxEd.sampleSaving) return;
  const s = boxEd.sample;
  const it = sampleItem();
  const editSeq = boxEd.sampleEditSeq;
  if (!s || !s.items.length) return;
  if (sampleDirty()) {
    const wantSave = await window.ehConfirm("有未保存的画框/标签修改，是否先保存再切换？", {
      title: "未保存的修改", tone: "warn", okText: "保存并切换", cancelText: "放弃修改",
    });
    if (boxEd.sample !== s || boxEd.sampleEditSeq !== editSeq || sampleItem() !== it || boxEd.sampleSaving) return;
    if (wantSave) {
      const ok = await sampleSave({ close: false, silent: true });
      if (!ok) return;
      if (boxEd.sample !== s || boxEd.sampleEditSeq !== editSeq || sampleItem() !== it) return;
    }
  }
  boxEd.sampleIndex = (boxEd.sampleIndex + dir + s.items.length) % s.items.length;
  loadSampleEditor();
}

async function sampleConvertNeg() {
  if (boxEd.sampleSaving) return;
  const s = boxEd.sample;
  const it = sampleItem();
  const editSeq = boxEd.sampleEditSeq;
  if (!s || !it || s.kind !== "pos") return;
  const reason = $("boxNegReason").value || "";
  const tip = "确定将「" + it.name + "」转为负样本？"
    + (reason ? "\n原因：" + reason : "\n原因：未选择");
  if (!(await window.ehConfirm(tip, {
    title: "转为负样本", tone: "warn", okText: "确认转换",
  }))) return;
  if (boxEd.sample !== s || boxEd.sampleEditSeq !== editSeq || sampleItem() !== it || boxEd.sampleSaving) return;
  if (sampleDirty()) {
    const ok = await sampleSave({ close: false, silent: true });
    if (!ok) return;
    if (boxEd.sample !== s || boxEd.sampleEditSeq !== editSeq || sampleItem() !== it) return;
  }
  try {
    const r = await api("/api/samples/convert", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind: "pos", rels: [it.rel], to: "neg", reason }),
    });
    if (!r.converted) { toast("转换失败：样本可能已被移动", true); return; }
    toast("已转为负样本" + (reason ? "：" + reason : ""));
    const rel = it.rel;
    if (boxEd.sample === s && boxEd.sampleEditSeq === editSeq && sampleItem() === it) {
      closeSampleModal();
    }
    if (s.onConverted) s.onConverted(rel);
  } catch (e) {
    toast("转换失败：" + e.message, true);
  }
}

function boxHotkeys(e) {
  if ($("boxModal").hidden) return;
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  if (boxEd.sample && boxEd.sampleSaving) {
    if (e.key === "Escape" || e.key === "ArrowLeft" || e.key === "ArrowRight"
      || e.key === "a" || e.key === "A" || e.key === "d" || e.key === "D"
      || e.key === "Delete" || e.key === "Backspace"
      || ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key === "z" || e.key === "Z" || e.key === "y" || e.key === "Y"))) {
      e.preventDefault();
      e.stopPropagation();
    }
    return;
  }
  if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey
    && (e.key === "z" || e.key === "Z")) {
    e.preventDefault(); boxUndoCanvas();
  } else if ((e.ctrlKey || e.metaKey) && !e.altKey
    && ((!e.shiftKey && (e.key === "y" || e.key === "Y")) || (e.shiftKey && (e.key === "z" || e.key === "Z")))) {
    e.preventDefault(); boxRedoCanvas();
  } else if (e.key === "Delete" || e.key === "Backspace") {
    e.preventDefault(); boxDelete();
  } else if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") {
    e.preventDefault(); boxStep(-1);
  } else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") {
    e.preventDefault(); boxStep(1);
  } else if (e.key === "Escape") {
    e.stopPropagation(); closeBoxEditor();
  }
}

/* ---------------- 增量训练控制台 ---------------- */
let trainTimer = null;
let trainStatus = null;

function parseTrainProgress(log) {
  let m = [...String(log || "").matchAll(/epoch\s+(\d+)\s*\/\s*(\d+)/gi)].pop();
  if (!m) m = [...String(log || "").matchAll(/(\d+)\s*\/\s*(\d+)\s+[\d.]+G/g)].pop();
  if (!m) return null;
  const ep = Number(m[1]), total = Number(m[2]);
  if (!total) return null;
  return { ep, total, pct: Math.max(0, Math.min(100, Math.round((ep / total) * 100))) };
}

const METRIC_NAMES = {
  tag_acc: "整体标签准确率", pos_recall: "正样本召回率", neg_block: "负样本拦截率",
  pos_hit: "正样本命中数", neg_fp_rate: "负样本误检率",
  h_acc: "跟高准确率", t_acc: "透明准确率", b_acc: "鞋型准确率",
  fish_acc: "鱼嘴准确率", g_acc: "木履准确率",
  pos_skip: "正样本漏放", neg_skip: "负样本拦截数",
  mAP50: "检测 mAP50", mAP50_95: "检测 mAP50-95",
  precision: "检测精确率", recall: "检测召回率", balanced_acc: "平衡准确率",
};

function isPctKey(k) {
  return k.endsWith("_acc") || k.includes("rate") || k.includes("recall")
    || k.includes("block") || k === "precision" || k === "mAP50"
    || k === "mAP50_95";
}

function renderTrainEval(ev) {
  const box = $("trainMetrics");
  if (!ev || !ev.old || !ev.new) { box.innerHTML = ""; return; }
  const old = ev.old, nw = ev.new;
  const keys = Object.keys(nw).filter((k) => typeof nw[k] === "number"
    && !k.endsWith("_total") && !k.endsWith("_n")
    && Object.prototype.hasOwnProperty.call(old, k) && old[k] != null);
  let html = `<table><thead><tr><th>指标</th><th>旧版</th><th>新版</th><th>变化</th></tr></thead><tbody>`;
  for (const k of keys) {
    if (!METRIC_NAMES[k]) continue;
    const a = Number(old[k]), b = Number(nw[k]);
    const delta = b - a;
    const good = k === "neg_fp_rate" ? delta < 0 : delta > 0;
    const cls = Math.abs(delta) < 1e-9 ? "" : (good ? "up" : "down");
    const fmt = isPctKey(k)
      ? (v) => `${(v * 100).toFixed(2)}%`
      : (v) => String(v);
    html += `<tr><td>${METRIC_NAMES[k]}</td><td>${fmt(a)}</td><td>${fmt(b)}</td>`
      + `<td class="${cls}">${delta >= 0 ? "+" : ""}${isPctKey(k)
        ? (delta * 100).toFixed(2) + "%" : delta}</td></tr>`;
  }
  html += "</tbody></table>";
  box.innerHTML = html;
}

const EPOCH_COLS = {
  det: [["mAP50", "mAP50"], ["mAP50_95", "mAP50-95"],
    ["precision", "精确率"], ["recall", "召回率"],
    ["box_loss", "边界框定位损失"], ["cls_loss", "分类损失"],
    ["dfl_loss", "分布焦点损失"], ["lr", "学习率"]],
  gate: [["best_ba", "最优BA"], ["best_thr", "最优阈值"],
    ["balanced_acc", "BA@0.5"], ["pos_recall", "正样本召回@0.5"],
    ["neg_block", "负样本拦截@0.5"], ["loss", "loss"], ["lr", "学习率"]],
  attr: [["tag_acc", "整体标签"], ["h_acc", "跟高"], ["t_acc", "透明"],
    ["b_acc", "鞋型"], ["fish_acc", "鱼嘴"], ["g_acc", "木履"],
    ["loss", "loss"], ["lr", "学习率"]],
};
const EPOCH_PRIMARY = { det: "mAP50", gate: "best_ba", attr: "tag_acc" };
let epochCacheKey = "";

function isPctMetric(k) {
  return k === "mAP50" || k === "mAP50_95" || k === "precision"
    || k === "recall" || k === "best_ba" || k.endsWith("_acc")
    || k.includes("recall") || k.includes("block");
}

function fmtEpochVal(k, v) {
  if (typeof v !== "number" || !isFinite(v)) return "-";
  if (k === "lr") return v > 0 && v < 1e-4 ? v.toExponential(2) : v.toFixed(6);
  if (k === "best_thr") return v.toFixed(2);
  return isPctMetric(k) ? `${(v * 100).toFixed(2)}%` : v.toFixed(3);
}

function renderTrainEpochs(target, rows) {
  const box = $("trainEpochs");
  const cols = EPOCH_COLS[target];
  if (!cols || !Array.isArray(rows) || !rows.length) {
    epochCacheKey = "";
    box.hidden = true;
    box.innerHTML = "";
    return;
  }
  const key = `${target}|${JSON.stringify(rows)}`;
  box.hidden = false;
  if (key === epochCacheKey) return;
  epochCacheKey = key;
  const primary = EPOCH_PRIMARY[target];
  let bestEp = null, bestV = -Infinity;
  for (const r of rows) {
    const v = Number(r[primary] ?? NaN);
    if (isFinite(v) && v > bestV) { bestV = v; bestEp = r.epoch; }
  }
  const oldScroll = box.querySelector(".train-epoch-scroll");
  const hasPrev = !!oldScroll;
  const prevTop = hasPrev ? oldScroll.scrollTop : 0;
  const prevLeft = hasPrev ? oldScroll.scrollLeft : 0;
  const wasAtBottom = hasPrev
    && (oldScroll.scrollHeight - oldScroll.scrollTop - oldScroll.clientHeight) <= 24;
  let html = `<div class="train-epoch-title">每轮指标（已记录 ${rows.length} 轮`
    + `${rows[0].total ? " / 共 " + rows[0].total + " 轮" : ""}）</div>`;
  html += `<div class="train-epoch-scroll"><table><thead><tr><th>轮次</th>`
    + cols.map((c) => `<th>${c[1]}</th>`).join("") + `</tr></thead><tbody>`;
  for (const r of rows) {
    const isBest = r.epoch === bestEp;
    html += `<tr${isBest ? ' class="best"' : ""}><td>${r.epoch}${isBest ? " ★" : ""}</td>`;
    for (const [k] of cols) {
      html += `<td>${fmtEpochVal(k, Number(r[k] ?? NaN))}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table></div>";
  box.innerHTML = html;
  const newScroll = box.querySelector(".train-epoch-scroll");
  if (newScroll && hasPrev) {
    newScroll.scrollLeft = prevLeft;
    newScroll.scrollTop = wasAtBottom ? newScroll.scrollHeight : prevTop;
  }
}

const valMgmtState = {
  tab: "pos", // pos | neg
  expanded: false,
  historyOpen: false,
  previewPlan: null,
  previewAction: "",
  previewScope: "both",
  applying: false,
};

function escValHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function closeValRebuildMenu() {
  const menu = $("valRebuildMenu");
  if (menu) menu.hidden = true;
}

function closeValSplitPreview() {
  const m = $("valSplitPreviewModal");
  if (m) m.hidden = true;
  valMgmtState.previewPlan = null;
  valMgmtState.previewAction = "";
  valMgmtState.applying = false;
}

function renderPreviewListBlock(title, items, badgeCls) {
  const arr = Array.isArray(items) ? items : [];
  const cap = 80;
  const shown = arr.slice(0, cap);
  const extra = arr.length - shown.length;
  return `
    <details class="val-preview-details" ${arr.length > 0 && arr.length <= 20 ? "open" : ""}>
      <summary><span class="ux-badge ${badgeCls}">${escValHtml(title)} ${arr.length}</span></summary>
      ${arr.length === 0
        ? '<div class="val-preview-empty">无</div>'
        : `<ul class="val-preview-ul">${shown.map((x) => `<li><code>${escValHtml(x)}</code></li>`).join("")}${extra > 0 ? `<li class="hint">… 其余 ${extra} 条已省略</li>` : ""}</ul>`}
    </details>
  `;
}

function renderPreviewSideCard(title, sidePlan) {
  const s = sidePlan || {};
  const inactiveBadge = s.active === false ? '<span class="ux-badge">本次不变</span>' : "";
  const sfHtml = s.shortfall > 0 && s.shortfall_message
    ? `<div class="val-shortfall-inline">⚠ ${escValHtml(s.shortfall_message)}</div>`
    : "";
  return `
    <div class="val-preview-side">
      <div class="val-preview-side-head">
        <b>${escValHtml(title)}</b>
        ${inactiveBadge}
        <span class="hint">原 ${s.before_count || 0}（失效 ${s.missing_before_count || 0}）→ 新 ${s.after_count || 0} · 训练集剩余 ${s.train_after_count || 0}</span>
      </div>
      <div class="val-preview-metrics">
        <span class="val-chip err">移除 ${s.removed_count || 0}</span>
        <span class="val-chip">保留 ${s.kept_count || 0}</span>
        <span class="val-chip ok">补入 ${s.added_count || 0}</span>
        ${s.shortfall > 0 ? `<span class="val-chip warn">缺口 ${s.shortfall}</span>` : ""}
      </div>
      ${sfHtml}
      <div class="val-preview-lists">
        ${renderPreviewListBlock("移除明细", s.removed, "error")}
        ${renderPreviewListBlock("补入明细", s.added, "info")}
        ${renderPreviewListBlock("保留明细", s.kept, "warn")}
      </div>
    </div>
  `;
}

async function openValSplitPreview(action, scope = "both") {
  closeValRebuildMenu();
  const m = $("valSplitPreviewModal");
  const body = $("valPreviewBody");
  const titleEl = $("valPreviewTitle");
  const subEl = $("valPreviewSub");
  const okBtn = $("valPreviewConfirmBtn");
  if (!m || !body) return;
  valMgmtState.previewPlan = null;
  valMgmtState.previewAction = action;
  valMgmtState.previewScope = scope;
  m.hidden = false;
  if (titleEl) titleEl.textContent = "验证集变更预览";
  if (subEl) subEl.textContent = "正在计算只读预览，不会修改当前切分文件…";
  body.innerHTML = '<div class="dup-empty">正在计算移除 / 保留 / 补入明细…</div>';
  if (okBtn) { okBtn.disabled = true; okBtn.textContent = "确认生成新版本"; }

  try {
    const plan = await api("/api/studio/split/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, scope }),
    });
    valMgmtState.previewPlan = plan;
    valMgmtState.previewAction = action;
    valMgmtState.previewScope = plan.scope || scope;

    if (titleEl) titleEl.textContent = `验证集变更预览 · ${plan.action_label || action}`;
    if (subEl) {
      const scopeNote = action === "rebuild_all" ? "本次将重建正、负两套验证集 · " : "";
      subEl.textContent = `${scopeNote}版本 v${plan.current_version || 0} → v${plan.next_version || 1} · 验证比例 ${(Number(plan.val_ratio || 0.12) * 100).toFixed(0)}% · 确认后自动备份旧切分并从训练集排除新验证集`;
    }
    const shortfalls = Array.isArray(plan.shortfalls) ? plan.shortfalls : [];
    const sfBanner = shortfalls.length
      ? `<div class="ux-conflict-box"><div class="ux-conflict-head">缺口提示</div><ul class="ux-conflict-list">${shortfalls.map((x) => `<li>${escValHtml(x)}</li>`).join("")}</ul></div>`
      : "";
    const noChangeTip = !plan.has_changes
      ? '<div class="ux-active-bar">当前范围内未检测到失效引用或数量变化；若继续确认仍会保留旧切分并记录新版本快照，或点击「取消」放弃。</div>'
      : "";
    const sides = [["正样本验证集", plan.pos], ["负样本验证集", plan.neg]];
    body.innerHTML =
      `<div class="val-preview-meta">`
      + `<span>旧切分保留：<b>${plan.will_backup_old ? "自动备份旧文件" : "首次生成"}</b></span>`
      + `<span>训练集隔离：<b>新验证集自动排除出训练集</b></span>`
      + `<span>计划摘要：<code>${escValHtml(plan.plan_digest || "-")}</code></span>`
      + `</div>`
      + sfBanner
      + noChangeTip
      + `<div class="val-preview-grid">${sides.map(([title, side]) => renderPreviewSideCard(title, side)).join("")}</div>`;
    if (okBtn) {
      okBtn.disabled = !!(trainStatus && trainStatus.training && trainStatus.training.active);
      okBtn.textContent = `确认生成 v${plan.next_version || 1}`;
    }
  } catch (e) {
    body.innerHTML = `<div class="dup-empty">预览计算失败：${escValHtml(e.message || e)}</div>`;
    if (okBtn) okBtn.disabled = true;
  }
}

async function confirmValSplitApply() {
  if (valMgmtState.applying || !valMgmtState.previewAction) return;
  const planDigest = String((valMgmtState.previewPlan && valMgmtState.previewPlan.plan_digest) || "").trim();
  if (!planDigest) {
    toast("缺少预览摘要，正在重新生成预览，请核对后再确认", true);
    await openValSplitPreview(valMgmtState.previewAction, valMgmtState.previewScope || "both");
    return;
  }
  const okBtn = $("valPreviewConfirmBtn");
  valMgmtState.applying = true;
  if (okBtn) { okBtn.disabled = true; okBtn.textContent = "生成中…"; }
  try {
    const resp = await fetch("/api/studio/split/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: valMgmtState.previewAction,
        scope: valMgmtState.previewScope || "both",
        plan_digest: planDigest,
      }),
    });
    let res = {};
    try { res = await resp.json(); } catch (_) { res = {}; }
    if (!resp.ok) {
      const msg = (typeof res.detail === "string" ? res.detail : (res.detail && res.detail.message))
        || res.error || `HTTP ${resp.status}`;
      if (resp.status === 409 && /预览|不一致|变化|摘要/.test(msg)) {
        toast(`${msg}，已自动刷新最新预览，请核对后重新确认`, true);
        valMgmtState.applying = false;
        await openValSplitPreview(valMgmtState.previewAction, valMgmtState.previewScope || "both");
        return;
      }
      throw new Error(msg);
    }
    toast(
      `验证集已${res.action_label || "更新"}至 v${res.version}：正验证 ${res.pos_val_count} / 负验证 ${res.neg_val_count}`
      + (res.backup ? `（已备份 ${res.backup}）` : "")
    );
    closeValSplitPreview();
    if (typeof refreshTrain === "function") await refreshTrain();
  } catch (e) {
    toast(`生成验证集新版本失败：${e.message || e}`, true);
    if (okBtn) { okBtn.disabled = false; okBtn.textContent = "确认生成新版本"; }
    valMgmtState.applying = false;
  }
}

function renderValMgmt(d) {
  const box = $("trainValMgmt");
  if (!box) return;
  const sp = (d && d.split) || {};
  const busy = !!(d && d.training && d.training.active);
  const posMissing = Number(sp.pos_missing_count || 0);
  const negMissing = Number(sp.neg_missing_count || 0);
  const totalMissing = Number(sp.missing_total || (posMissing + negMissing));
  const spDelta = Number(sp.delta_total || 0);
  const spThr = Number(sp.threshold || 500);
  const spWarn = !!sp.needs_update;
  const activeTab = valMgmtState.tab === "neg" ? "neg" : "pos";
  const activeMissing = activeTab === "neg" ? negMissing : posMissing;
  const activeValCnt = activeTab === "neg" ? Number(sp.neg_val_count || 0) : Number(sp.pos_val_count || 0);
  const activeValidCnt = activeTab === "neg" ? Number(sp.neg_valid_count || 0) : Number(sp.pos_valid_count || 0);
  const activeTotal = activeTab === "neg" ? Number(sp.cur_neg_total || 0) : Number(sp.cur_pos_total || 0);
  const activePreview = activeTab === "neg" ? (sp.neg_missing_preview || []) : (sp.pos_missing_preview || []);
  const hist = Array.isArray(sp.history) ? [...sp.history].reverse() : [];

  const expanded = !!valMgmtState.expanded;
  box.classList.toggle("collapsed", !expanded);
  box.classList.toggle("has-warn", totalMissing > 0 || spWarn);

  box.innerHTML = `
    <div class="val-mgmt-head">
      <div class="val-mgmt-title">
        <b>验证集管理</b>
        <span class="ux-badge info">v${escValHtml(sp.version || 1)}</span>
        ${expanded
          ? `<span class="hint">比例 ${(Number(sp.val_ratio || 0.12) * 100).toFixed(0)}%${sp.updated_at ? ` · 更新于 ${escValHtml(sp.updated_at)}` : ""} · 自动排除出训练集</span>`
          : `<span class="val-mgmt-summary-inline">正 <b>${sp.pos_valid_count ?? sp.pos_val_count ?? 0}</b>/${sp.pos_val_count || 0} · 负 <b>${sp.neg_valid_count ?? sp.neg_val_count ?? 0}</b>/${sp.neg_val_count || 0}${totalMissing > 0 ? ` · <span class="val-miss-dot">失效 ${totalMissing}</span>` : ` · <span class="hint">无失效</span>`}${spWarn ? ` · <span class="val-miss-dot">建议更新 +${spDelta}</span>` : ""}</span>`}
      </div>
      <div class="val-mgmt-head-right">
        ${expanded ? `
          <div class="val-mgmt-tabs" role="tablist" aria-label="验证集库切换">
            <button type="button" class="btn ghost small val-tab-btn ${activeTab === "pos" ? "active" : ""}" data-val-tab="pos">
              正样本验证集 ${sp.pos_val_count || 0}${posMissing > 0 ? ` <span class="val-miss-dot">失效 ${posMissing}</span>` : ""}
            </button>
            <button type="button" class="btn ghost small val-tab-btn ${activeTab === "neg" ? "active" : ""}" data-val-tab="neg">
              负样本验证集 ${sp.neg_val_count || 0}${negMissing > 0 ? ` <span class="val-miss-dot">失效 ${negMissing}</span>` : ""}
            </button>
          </div>` : ""}
        <button id="valMgmtToggleBtn" type="button" class="btn ghost small" aria-expanded="${expanded ? "true" : "false"}">${expanded ? "收起 ▴" : "管理 ▾"}</button>
      </div>
    </div>
    ${expanded ? `
      <div class="val-mgmt-stats">
        <span>正验证：<b>${sp.pos_valid_count ?? sp.pos_val_count ?? 0}</b>/${sp.pos_val_count || 0}（失效 <b class="${posMissing > 0 ? "val-num-warn" : ""}">${posMissing}</b>）</span>
        <span>负验证：<b>${sp.neg_valid_count ?? sp.neg_val_count ?? 0}</b>/${sp.neg_val_count || 0}（失效 <b class="${negMissing > 0 ? "val-num-warn" : ""}">${negMissing}</b>）</span>
        <span>总失效引用：<b class="${totalMissing > 0 ? "val-num-warn" : ""}">${totalMissing}</b></span>
        <span class="hint">距上次更新新增 +${spDelta}（阈值 ${spThr}）</span>
      </div>
      <div class="val-mgmt-focus">
        <span>当前选中：<b>${activeTab === "neg" ? "负样本验证集（负库）" : "正样本验证集（正库）"}</b> · 有效 ${activeValidCnt}/${activeValCnt} · 样本库共 ${activeTotal} · 失效引用 <b class="${activeMissing > 0 ? "val-num-warn" : ""}">${activeMissing}</b></span>
        ${activePreview.length ? `<div class="val-missing-preview">失效示例：${activePreview.slice(0, 3).map((x) => `<code>${escValHtml(x)}</code>`).join(" ")}${activeMissing > 3 ? ` <span class="hint">等共 ${activeMissing} 条</span>` : ""}</div>` : ""}
      </div>
      <div class="val-mgmt-actions">
        <button id="valFillMissingBtn" type="button" class="btn primary small" ${busy ? "disabled" : ""}>补齐缺失条目${totalMissing > 0 ? `（${totalMissing}）` : ""}</button>
        <div class="val-dropdown">
          <button id="valRebuildMenuBtn" type="button" class="btn ghost small" ${busy ? "disabled" : ""}>重建验证集 ▾</button>
          <div id="valRebuildMenu" class="val-dropdown-menu" hidden>
            <button type="button" class="val-dropdown-item" data-val-rebuild="rebuild_pos">重建正样本验证集</button>
            <button type="button" class="val-dropdown-item" data-val-rebuild="rebuild_neg">重建负样本验证集</button>
            <button type="button" class="val-dropdown-item danger" data-val-rebuild="rebuild_all">全量重建验证集</button>
          </div>
        </div>
        <button id="trainSplitUpdateBtn" type="button" class="btn ${spWarn ? "primary" : "ghost"} small" ${busy ? "disabled" : ""}>增量更新考卷</button>
        <button id="valHistoryToggleBtn" type="button" class="btn ghost small" style="margin-left:auto">切分版本记录（${hist.length}）</button>
      </div>
      <div id="valHistoryWrap" class="val-history-wrap" ${valMgmtState.historyOpen ? "" : "hidden"}>
        ${hist.length === 0
          ? '<div class="hint">暂无历史版本记录。</div>'
          : hist.slice(0, 10).map((h) => `
            <div class="val-hist-row">
              <span class="ux-badge info">v${escValHtml(h.version)}</span>
              <b>${escValHtml(h.action_label || h.reason || "更新")}</b>
              <span>正 ${escValHtml(h.pos_val)}（-${escValHtml(h.removed_pos || 0)}/+${escValHtml(h.added_pos || 0)}）</span>
              <span>负 ${escValHtml(h.neg_val)}（-${escValHtml(h.removed_neg || 0)}/+${escValHtml(h.added_neg || 0)}）</span>
              <span class="hint">${escValHtml(h.at || "")}</span>
              ${h.backup ? `<span class="hint">备份：<code>${escValHtml(h.backup)}</code></span>` : ""}
            </div>
          `).join("")}
      </div>` : ""}
  `;

  const toggleBtn = $("valMgmtToggleBtn");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      valMgmtState.expanded = !valMgmtState.expanded;
      renderValMgmt(trainStatus || d);
    });
  }

  box.querySelectorAll("[data-val-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      valMgmtState.tab = btn.dataset.valTab === "neg" ? "neg" : "pos";
      renderValMgmt(trainStatus || d);
    });
  });
  const fillBtn = $("valFillMissingBtn");
  if (fillBtn) {
    fillBtn.addEventListener("click", () => openValSplitPreview("fill_missing", "both"));
  }
  const menuBtn = $("valRebuildMenuBtn");
  const menuEl = $("valRebuildMenu");
  if (menuBtn && menuEl) {
    menuBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      menuEl.hidden = !menuEl.hidden;
    });
    menuEl.querySelectorAll("[data-val-rebuild]").forEach((item) => {
      item.addEventListener("click", () => {
        const act = item.dataset.valRebuild;
        openValSplitPreview(act, act === "rebuild_pos" ? "pos" : (act === "rebuild_neg" ? "neg" : "both"));
      });
    });
  }
  const histBtn = $("valHistoryToggleBtn");
  if (histBtn) {
    histBtn.addEventListener("click", () => {
      valMgmtState.historyOpen = !valMgmtState.historyOpen;
      const w = $("valHistoryWrap");
      if (w) w.hidden = !valMgmtState.historyOpen;
    });
  }
  const spBtn = $("trainSplitUpdateBtn");
  if (spBtn) {
    spBtn.disabled = busy;
    spBtn.addEventListener("click", async () => {
      const msg =
        `将从距上次更新后新增的样本中，按 ${(Number(sp.val_ratio || 0.12) * 100).toFixed(0)}% 比例增量追加至验证考卷（旧考卷自动备份）。\n`
        + `当前版本：v${sp.version || 1}\n`
        + `新增样本：正样本 +${sp.delta_pos || 0} 张 / 负样本 +${sp.delta_neg || 0} 张\n`
        + `确定立即增量更新吗？`;
      const go = await window.ehConfirm(msg, {
        title: "增量更新验证考卷",
        okText: "确认更新",
        tone: spWarn ? "warn" : "info",
      });
      if (!go) return;
      spBtn.disabled = true;
      spBtn.textContent = "更新中…";
      try {
        const res = await api("/api/studio/split/update", { method: "POST" });
        toast(`考卷已更新至 v${res.version}：正验证 +${res.added_pos}（共 ${res.pos_val_count}），负验证 +${res.added_neg}（共 ${res.neg_val_count}）`);
        if (typeof refreshTrain === "function") refreshTrain();
      } catch (e) {
        toast(`更新考卷失败：${e.message}`, true);
        spBtn.disabled = false;
        spBtn.textContent = "增量更新考卷";
      }
    });
  }
}

function focusValSplitCard() {
  if (!valMgmtState.expanded) {
    valMgmtState.expanded = true;
    if (trainStatus) renderValMgmt(trainStatus);
  }
  const el = $("trainValMgmt");
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.remove("val-mgmt-flash");
  void el.offsetWidth;
  el.classList.add("val-mgmt-flash");
  setTimeout(() => el.classList.remove("val-mgmt-flash"), 1800);
}

window.ehOpenValSplitManager = async function (kind) {
  valMgmtState.tab = kind === "neg" ? "neg" : "pos";
  valMgmtState.expanded = true;
  $("trainModal").hidden = false;
  restoreTrainEpochInputs();
  restoreTrainCmInputs();
  updateTrainMosaicBadges();
  refreshModelInfo();
  await refreshTrain();
  focusValSplitCard();
};

function renderTrain(d) {
  trainStatus = d;
  const c = d.counts || {};
  const bases = d.bases || {};
  const outs = d.outputs || {};
  const models = d.models || {};
  $("trainCounts").innerHTML =
    `<div class="train-kpi-row">`
    + `<div class="train-kpi"><span class="k">总正样本</span><span class="v">${c.pos_total || 0}</span></div>`
    + `<div class="train-kpi"><span class="k">精修框</span><span class="v">${c.pos_refined || 0}</span></div>`
    + `<div class="train-kpi"><span class="k">属性难例</span><span class="v">${c.pos_hard || 0}</span></div>`
    + `<div class="train-kpi"><span class="k">总负样本</span><span class="v">${c.neg_total || 0}</span></div>`
    + `</div>`
    + `<div class="train-info-box">`
    + `<div class="train-info-line"><span class="train-info-tag">输出路径</span>`
    + `<span>门控 ${bases.gate || "-"} → ${outs.gate || "-"} · 属性 ${bases.attr || "-"} → ${outs.attr || "-"} · 检测 ${bases.det || "-"} → ${outs.det || "-"}</span></div>`
    + `<div class="train-info-line"><span class="train-info-tag">线上权重</span>`
    + `<span>检测 ${models.det || "-"} · 门控 ${models.gate || "-"} · 属性 ${models.attr || "-"}</span></div>`
    + `</div>`;
  renderValMgmt(d);
  const t = d.training || {};
  state.training = !!t.active;
  setBusy(state.busy);
  if (t.active) {
    $("trainState").textContent = t.stale
      ? `训练中（超过5分钟无新日志，疑似卡住或长耗时验证）：${t.label || t.target} · 已保持锁定防并发`
      : `训练中：${t.label || t.target} · 已暂停线上识别`;
    $("statusText").textContent = t.stale
      ? "训练进程超过5分钟无新日志，已保持锁定…"
      : "训练占用显卡中，识别已暂停…";
  } else if (t.error) {
    $("trainState").textContent = `上次训练失败：${t.error}`;
  } else {
    $("trainState").textContent = "空闲";
    if (($("statusText").textContent || "").startsWith("训练占用")) {
      $("statusText").textContent = "就绪";
    }
  }
  const stopBtn = $("trainStopBtn");
  if (stopBtn) {
    stopBtn.hidden = !t.active;
    if (t.external && t.pid) {
      stopBtn.textContent = `强制结束外部训练 (${t.pid})`;
      stopBtn.title = `核验 PID ${t.pid} 为本项目训练脚本后，强制结束其进程树并等待退出`;
    } else if (t.external) {
      stopBtn.textContent = "解除终端占用";
      stopBtn.title = "未检测到进程 PID，仅解除当前终端任务锁定";
    } else if (Array.isArray(t.queue) && t.queue.length > 1) {
      stopBtn.textContent = "停止全部训练";
      stopBtn.title = "立即终止当前模型并取消剩余串联训练队列";
    } else {
      stopBtn.textContent = "停止训练";
      stopBtn.title = "立即终止当前正在运行的训练进程";
    }
  }
  renderTrainQueueBar(t);
  const logName = $("trainLogName");
  if (logName) logName.textContent = t.log_name || "";
  const log = t.log || "";
  const logEl = $("trainLog");
  logEl.hidden = false;
  if (log) {
    const nearBottom = (logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight) < 80;
    logEl.textContent = log;
    if (nearBottom) logEl.scrollTop = logEl.scrollHeight;
  } else {
    logEl.textContent = t.active
      ? "等待训练输出日志…"
      : "暂无日志，启动训练后会在此实时输出…";
  }
  const p = parseTrainProgress(log);
  $("trainFill").style.width = p ? `${p.pct}%` : "0%";
  renderTrainEpochs(t.target, t.epochs);
  renderTrainEval(t.active ? null : t.eval);
  renderTrainButtons(!!t.active);
  document.querySelectorAll("[data-hot]").forEach((b) => {
    const target = b.dataset.hot;
    const ready = !!(d.candidates && d.candidates[target]);
    const candidate = (d.candidate_models || {})[target];
    const canHot = !t.active && ready;
    b.disabled = !canHot;
    b.classList.toggle("ready", canHot);
    b.title = ready ? `热更新到 ${candidate || "最新验证通过的权重"}`
      : "暂无可上线的候选权重";
  });
}

const TRAIN_EP_STORE_KEY = "eh_train_epochs_v1";
const TRAIN_CM_STORE_KEY = "eh_train_cm_pct_v1";
const TRAIN_DEFAULT_EPOCHS = {
  finetune: { gate: 10, attr: 12, det: 12 },
  retrain: { det: 100, gate: 30, attr: 45 },
};
const DEFAULT_CLOSE_MOSAIC_PCT = 15;

function clampCmPct(pct) {
  const n = Number(pct);
  if (!Number.isFinite(n)) return DEFAULT_CLOSE_MOSAIC_PCT;
  return Math.max(0, Math.min(50, n));
}

function calcCloseMosaic(epochs, pct = DEFAULT_CLOSE_MOSAIC_PCT) {
  const ep = Math.max(1, Math.min(500, parseInt(epochs, 10) || 1));
  const p = clampCmPct(pct);
  if (ep <= 1 || p <= 0) return 0;
  return Math.max(1, Math.min(ep - 1, Math.floor(ep * (p / 100) + 0.5)));
}

function readSavedEpochs() {
  try {
    const raw = localStorage.getItem(TRAIN_EP_STORE_KEY);
    const obj = raw ? JSON.parse(raw) : {};
    return obj && typeof obj === "object" ? obj : {};
  } catch (e) {
    return {};
  }
}

function writeSavedEpochs(obj) {
  try {
    localStorage.setItem(TRAIN_EP_STORE_KEY, JSON.stringify(obj || {}));
  } catch (e) {}
}

function readSavedCmPct() {
  try {
    const raw = localStorage.getItem(TRAIN_CM_STORE_KEY);
    const obj = raw ? JSON.parse(raw) : {};
    return obj && typeof obj === "object" ? obj : {};
  } catch (e) {
    return {};
  }
}

function writeSavedCmPct(obj) {
  try {
    localStorage.setItem(TRAIN_CM_STORE_KEY, JSON.stringify(obj || {}));
  } catch (e) {}
}

function getDefaultCmPct() {
  const fromApi = trainStatus && trainStatus.defaults && trainStatus.defaults.close_mosaic_pct;
  if (fromApi !== undefined && fromApi !== null && Number.isFinite(Number(fromApi))) {
    return clampCmPct(fromApi);
  }
  return DEFAULT_CLOSE_MOSAIC_PCT;
}

function getCmPctInput(target, mode = "finetune") {
  return document.querySelector(`.train-cm-input[data-cm-pct-target="${target}"][data-cm-pct-mode="${mode}"]`);
}

function getSelectedCmPct(target, mode = "finetune") {
  const inp = getCmPctInput(target, mode);
  if (inp) {
    const raw = parseFloat(inp.value);
    if (!Number.isNaN(raw)) return clampCmPct(raw);
  }
  const saved = readSavedCmPct();
  const s = parseFloat(saved[`${mode}:${target}`]);
  if (!Number.isNaN(s)) return clampCmPct(s);
  return getDefaultCmPct();
}

function restoreTrainCmInputs() {
  const saved = readSavedCmPct();
  document.querySelectorAll(".train-cm-input").forEach((inp) => {
    const tg = inp.dataset.cmPctTarget || "det";
    const md = inp.dataset.cmPctMode || "finetune";
    const s = parseFloat(saved[`${md}:${tg}`]);
    const val = !Number.isNaN(s) ? clampCmPct(s) : getDefaultCmPct();
    inp.value = String(val);
  });
}

function getDefaultEpochs(target, mode = "finetune") {
  const fromApi = trainStatus && trainStatus.defaults && trainStatus.defaults[mode] && trainStatus.defaults[mode][target];
  if (fromApi && Number.isFinite(Number(fromApi))) {
    return Math.max(1, Math.min(500, parseInt(fromApi, 10)));
  }
  const byMode = TRAIN_DEFAULT_EPOCHS[mode] || TRAIN_DEFAULT_EPOCHS.finetune;
  return byMode[target] || 12;
}

function getEpochInput(target, mode = "finetune") {
  return document.querySelector(`.train-ep-input[data-ep-target="${target}"][data-ep-mode="${mode}"]`);
}

function getSelectedEpochs(target, mode = "finetune") {
  const inp = getEpochInput(target, mode);
  if (inp) {
    const raw = parseInt(inp.value, 10);
    if (!Number.isNaN(raw)) return Math.max(1, Math.min(500, raw));
  }
  const saved = readSavedEpochs();
  const s = parseInt(saved[`${mode}:${target}`], 10);
  if (!Number.isNaN(s)) return Math.max(1, Math.min(500, s));
  return getDefaultEpochs(target, mode);
}

function restoreTrainEpochInputs() {
  const saved = readSavedEpochs();
  document.querySelectorAll(".train-ep-input").forEach((inp) => {
    const tg = inp.dataset.epTarget;
    const md = inp.dataset.epMode || "finetune";
    const s = parseInt(saved[`${md}:${tg}`], 10);
    const val = !Number.isNaN(s) ? Math.max(1, Math.min(500, s)) : getDefaultEpochs(tg, md);
    inp.value = String(val);
  });
}

function updateTrainMosaicBadges() {
  document.querySelectorAll(".train-ep-cm").forEach((el) => {
    const tg = el.dataset.cmTarget;
    const md = el.dataset.cmMode || "finetune";
    const ep = getSelectedEpochs(tg, md);
    const pct = getSelectedCmPct(tg, md);
    const cm = calcCloseMosaic(ep, pct);
    el.textContent = cm > 0 ? `退火${cm}轮` : "无退火";
    el.title = `按 ${pct}% 比例自动计算：round(${ep} × ${pct}%) = ${cm} 轮`;
  });
}

function renderTrainButtons(active) {
  const d = trainStatus || {};
  const bases = d.bases || {};
  const outs = d.outputs || {};
  const models = d.models || {};
  document.querySelectorAll("#trainModal [data-target]").forEach((b) => {
    const tg = b.dataset.target;
    const mode = b.dataset.mode || "finetune";
    if (tg === "all") {
      b.textContent = mode === "retrain" ? "全部训练（3模型重训）" : "全部训练（3模型微调）";
    } else if (mode === "retrain") {
      const ref = models[tg] || bases[tg] || "-";
      if (tg === "det") {
        b.textContent = `重新训练检测器 ${outs.det || ""}（门禁 ${ref}）`;
      } else if (tg === "gate") {
        b.textContent = `重新训练门控 ${outs.gate || ""}（门禁 ${ref}）`;
      } else if (tg === "attr") {
        b.textContent = `重新训练属性 ${outs.attr || ""}（门禁 ${ref}）`;
      }
    } else if (tg === "gate") {
      b.textContent = `增量微调门控 ${outs.gate || ""}${bases.gate ? "（" + bases.gate + " 起点）" : ""}`;
    } else if (tg === "attr") {
      b.textContent = `增量微调属性 ${outs.attr || ""}（soft-h${bases.attr ? " · " + bases.attr + " 起点" : ""}）`;
    } else if (tg === "det") {
      b.textContent = `增量微调检测器 ${outs.det || ""}${bases.det ? "（" + bases.det + " 起点）" : ""}`;
    }
    b.disabled = !!active;
  });
  const resumeMap = d.resume || {};
  document.querySelectorAll("#trainModal [data-resume-target]").forEach((b) => {
    const tg = b.dataset.resumeTarget;
    const mode = b.dataset.resumeMode || "finetune";
    const info = (resumeMap[tg] && resumeMap[tg][mode]) || null;
    const avail = !!(info && info.available);
    b.hidden = !avail;
    if (avail) {
      const epTxt = info.total ? `${info.epoch}/${info.total}` : `${info.epoch}`;
      b.textContent = `续训 ${epTxt}`;
      b.title = `从第 ${info.epoch} 轮断点继续训练`;
    }
    b.disabled = !!active || !avail;
  });
  document.querySelectorAll(".train-ep-input, .train-cm-input").forEach((inp) => {
    inp.disabled = !!active;
  });
  updateTrainMosaicBadges();
}

async function refreshTrain() {
  try {
    const d = await api("/api/studio/status");
    renderTrain(d);
  } catch (e) {
    $("trainState").textContent = `读取训练状态失败：${e.message}`;
  }
}

function openTrain() {
  $("trainModal").hidden = false;
  restoreTrainEpochInputs();
  restoreTrainCmInputs();
  updateTrainMosaicBadges();
  refreshModelInfo();
  refreshTrain();
}

function closeTrain() {
  $("trainModal").hidden = true;
}

function trainConfirmText(target, mode, epochs, closeMosaicPct) {
  const bases = (trainStatus && trainStatus.bases) || {};
  const outs = (trainStatus && trainStatus.outputs) || {};
  const models = (trainStatus && trainStatus.models) || {};
  const arches = (trainStatus && trainStatus.arches) || {};
  const ep = Math.max(1, Math.min(500, parseInt(epochs, 10) || getSelectedEpochs(target, mode)));
  const pct = target === "det" ? clampCmPct(closeMosaicPct !== undefined ? closeMosaicPct : getSelectedCmPct(target, mode)) : 0;
  const cm = target === "det" ? calcCloseMosaic(ep, pct) : 0;
  const online = models[target] ? `models/${models[target]}` : "当前线上权重";
  const base = bases[target] ? `models/${bases[target]}` : "当前线上权重";
  const out = outs[target] || "新版权重";
  const arch = arches[target] ? `${arches[target]} · ` : "";
  const tail = "\n\n训练期间会暂停线上识别并占用显卡，推理性能可能短暂波动。继续？";
  if (mode === "retrain") {
    if (target === "det") {
      return `全量重新训练检测器 ${out}\n\n底座：${arch}models/yolo11l.pt（从头 ${ep} 轮）`
        + `\n参数：lr=0.001 · batch=2 · nbs=8 · imgsz=1280 · workers=2`
        + `\n增强：old-hard-copies=1.5 · neg-ratio=0.22 · patience=20 · close-mosaic=${cm}（${pct}% 自动计算）`
        + `\n门禁：对比线上 ${online}（mAP50 ≥ 线上且 Recall ≥ 86%，--strict）`
        + `\n输出：${out}${tail}`;
    }
    if (target === "gate") {
      const detRef = models.det ? `models/${models.det}` : "当前线上检测器";
      return `全量重新训练门控 ${out}\n\n底座：${arch}ImageNet ResNet-50 从头 ${ep} 轮（--from-imagenet）`
        + `\n参数：lr=1e-4 · batch=64 · workers=2 · 挖负样本检测器=${detRef}`
        + `\n门禁：留出集 BA 较线上 ${online} 最多下降 0.5 个百分点，正样本召回 ≥ 99%`
        + `\n输出：${out}${tail}`;
    }
    return `全量重新训练属性 ${out}\n\n底座：${arch}ImageNet 从头 ${ep} 轮（--from-imagenet）`
      + `\n参数：lr=1e-4 · warmup=3 · min-lr=1e-6 · batch=8 · accum=2 · hard-weight=2.0 · --soft-h · workers=2`
      + `\n门禁：对比线上 ${online}（overall 与各头容忍度均为 0.0%）`
      + `\n输出：${out}${tail}`;
  }
  if (target === "gate") {
    return `增量微调门控 ${out}\n\n底座：${arch}起点：${base}（${ep} 轮）`
      + `\n数据：样本管理的正负样本清单及固定验证集\n输出：${out}（workers=2）${tail}`;
  }
  if (target === "attr") {
    return `增量微调属性 ${out}\n\n底座：${arch}起点：${base}（${ep} 轮）`
      + `\n数据：样本管理的属性标签，按类别频次和属性难例标记采样`
      + `\n训练：--soft-h 有序软标签\n输出：${out}（workers=2）${tail}`;
  }
  return `增量微调检测器 ${out}\n\n底座：${arch}起点：${base}（${ep} 轮 · close-mosaic=${cm}，${pct}% 自动计算）`
    + `\n数据：样本管理的正负样本，仅标记为检测难例的训练样本做额外采样`
    + `\n调度：cache=False · workers=2\n输出：${out}（workers=2）${tail}`;
}

function renderTrainQueueBar(t) {
  const bar = $("trainQueueBar");
  if (!bar) return;
  const q = Array.isArray(t && t.queue) ? t.queue : [];
  if (!q.length) {
    bar.hidden = true;
    bar.innerHTML = "";
    return;
  }
  const titleMap = { det: "检测器", gate: "门控", attr: "属性" };
  const resMap = new Map();
  for (const r of (t.queue_results || [])) {
    if (r && r.target) resMap.set(r.target, r);
  }
  const stTxt = { done: "完成", running: "训练中", waiting: "排队中", failed: "失败", cancelled: "已取消" };
  bar.innerHTML = "";
  q.forEach((tg, i) => {
    if (i > 0) bar.appendChild(el("span", "train-queue-arrow", "→"));
    const r = resMap.get(tg);
    let cls = "waiting";
    if (r && r.status) cls = r.status;
    else if (t.active && i === (t.queue_idx || 0)) cls = "running";
    else if (!t.active) cls = "cancelled";
    const pill = el("span", `train-queue-step ${cls}`, `${i + 1}. ${titleMap[tg] || tg} · ${stTxt[cls] || cls}`);
    if (r && r.error) pill.title = r.error;
    bar.appendChild(pill);
  });
  bar.hidden = false;
}

async function doTrainAll(mode = "finetune") {
  await refreshTrain();
  const order = ["det", "gate", "attr"];
  const titleMap = { det: "检测器", gate: "门控", attr: "属性" };
  const modeLabel = mode === "retrain" ? "全量重新训练" : "增量微调";
  const outs = (trainStatus && trainStatus.outputs) || {};
  const epochsMap = {
    det: getSelectedEpochs("det", mode),
    gate: getSelectedEpochs("gate", mode),
    attr: getSelectedEpochs("attr", mode),
  };
  const closeMosaicPct = getSelectedCmPct("det", mode);
  const cm = calcCloseMosaic(epochsMap.det, closeMosaicPct);
  const warns = [];
  const resumeAll = (trainStatus && trainStatus.resume) || {};
  for (const tg of order) {
    const r = resumeAll[tg] && resumeAll[tg][mode];
    if (r && r.available) {
      const epTxt = r.total ? `${r.epoch}/${r.total}` : `第 ${r.epoch} 轮`;
      warns.push(`⚠ 「${titleMap[tg]} · ${modeLabel}」已有未完成断点（${epTxt}），全部训练会覆盖该断点。`);
    }
  }
  const lines = [
    `将按顺序串联执行以下 3 个模型的${modeLabel}：`,
    `1. 检测器：${epochsMap.det} 轮 · 退火 ${cm} 轮（${closeMosaicPct}%）→ ${outs.det || "新版权重"}`,
    `2. 门控：${epochsMap.gate} 轮 → ${outs.gate || "新版权重"}`,
    `3. 属性：${epochsMap.attr} 轮 → ${outs.attr || "新版权重"}`,
    "",
    "若中途某个模型出错，会记录失败并继续跑完剩余模型；点击「停止全部训练」会立即中断整个队列。",
    "训练期间会暂停线上识别并占用显卡。继续？",
  ];
  const tip = warns.length ? `${warns.join("\n")}\n\n${"─".repeat(28)}\n\n${lines.join("\n")}` : lines.join("\n");
  const hasWarn = warns.length > 0;
  const ok = await window.ehConfirm(tip, {
    title: `启动全部训练 · ${modeLabel}${hasWarn ? "（存在断点）" : ""}`,
    sub: `检测 ${epochsMap.det}轮 → 门控 ${epochsMap.gate}轮 → 属性 ${epochsMap.attr}轮`,
    tone: hasWarn ? "warn" : (mode === "retrain" ? "retrain" : "info"),
    okText: hasWarn ? "仍要全部训练" : "开始全部训练",
  });
  if (!ok) return;
  try {
    const d = await api("/api/studio/train", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target: "all", mode, epochs_map: epochsMap, close_mosaic_pct: closeMosaicPct }),
    });
    if (!d.ok) { toast(d.error || "启动全部训练失败", true); return; }
    epochCacheKey = "";
    $("trainEpochs").hidden = true;
    $("trainEpochs").innerHTML = "";
    $("trainMetrics").innerHTML = "";
    $("trainLog").textContent = "全部训练队列已启动，等待输出日志…";
    $("trainLog").hidden = false;
    $("trainFill").style.width = "0%";
    toast(`全部${modeLabel}已启动（检测器 → 门控 → 属性），请查看右侧实时日志`);
    refreshTrain();
  } catch (e) {
    toast(e.message, true);
  }
}

async function doTrain(target, mode = "finetune") {
  if (target === "all") return doTrainAll(mode);
  await refreshTrain();
  const epochs = getSelectedEpochs(target, mode);
  const closeMosaicPct = target === "det" ? getSelectedCmPct(target, mode) : null;
  const titleMap = { det: "检测器", gate: "门控", attr: "属性" };
  const modeMap = { finetune: "增量微调", retrain: "全量重训" };
  const resumeMap = (trainStatus && trainStatus.resume && trainStatus.resume[target]) || {};
  const warns = [];
  const same = resumeMap[mode];
  if (same && same.available) {
    const epTxt = same.total ? `${same.epoch}/${same.total}` : `第 ${same.epoch} 轮`;
    warns.push(`⚠ 当前「${titleMap[target] || target} · ${modeMap[mode] || mode}」已有未完成断点（${epTxt}）。`
      + `\n重新开始会覆盖该断点并清空其轮次记录；如需继续请点旁边的「续训」按钮。`);
  }
  if (target === "det") {
    const otherMode = mode === "retrain" ? "finetune" : "retrain";
    const other = resumeMap[otherMode];
    if (other && other.available) {
      const otherEpTxt = other.total ? `${other.epoch}/${other.total}` : `第 ${other.epoch} 轮`;
      warns.push(`⚠ 检测到「检测器 · ${modeMap[otherMode]}」存在未完成断点（${otherEpTxt}）。`
        + `\n两种检测器模式共用数据集目录 det_v5_finetune，重新开始会清空重建该目录，导致另一个断点后续续训的数据口径不一致。`);
    }
  }
  const baseTip = trainConfirmText(target, mode, epochs, closeMosaicPct);
  const tip = warns.length ? `${warns.join("\n\n")}\n\n${"─".repeat(28)}\n\n${baseTip}` : baseTip;
  const hasWarn = warns.length > 0;
  const ok = await window.ehConfirm(tip, {
    title: mode === "retrain"
      ? `启动全量重新训练 · ${titleMap[target] || target}${hasWarn ? "（存在断点）" : ""}`
      : `启动增量微调 · ${titleMap[target] || target}${hasWarn ? "（存在断点）" : ""}`,
    sub: `${epochs} 轮${target === "det" ? ` · 退火 ${calcCloseMosaic(epochs, closeMosaicPct)} 轮 (${closeMosaicPct}%)` : ""}`,
    tone: hasWarn ? "warn" : (mode === "retrain" ? "retrain" : "info"),
    okText: hasWarn ? "仍要重新开始" : "开始训练",
  });
  if (!ok) return;
  try {
    const payload = { target, mode, epochs };
    if (target === "det") payload.close_mosaic_pct = closeMosaicPct;
    const d = await api("/api/studio/train", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!d.ok) { toast(d.error || "启动失败", true); return; }
    epochCacheKey = "";
    $("trainEpochs").hidden = true;
    $("trainEpochs").innerHTML = "";
    $("trainMetrics").innerHTML = "";
    $("trainLog").textContent = "训练已启动，等待输出日志…";
    $("trainLog").hidden = false;
    $("trainFill").style.width = "0%";
    const actualEp = d.epochs || epochs;
    const actualPct = d.close_mosaic_pct !== undefined ? d.close_mosaic_pct : closeMosaicPct;
    const cmNote = target === "det"
      ? (d.close_mosaic > 0 ? `，退火 ${d.close_mosaic} 轮（${actualPct}%）` : "，无退火")
      : "";
    toast(mode === "retrain"
      ? `全量重新训练已启动（${actualEp} 轮${cmNote}），请查看右侧实时日志`
      : `训练已启动（${actualEp} 轮${cmNote}），请查看右侧实时日志`);
    refreshTrain();
  } catch (e) {
    toast(e.message, true);
  }
}

async function doResumeTrain(target, mode = "finetune") {
  await refreshTrain();
  const info = trainStatus && trainStatus.resume && trainStatus.resume[target]
    && trainStatus.resume[target][mode];
  if (!info || !info.available) {
    toast("未找到可用的断点检查点", true);
    return;
  }
  const titleMap = { det: "检测器", gate: "门控", attr: "属性" };
  const epTxt = info.total ? `${info.epoch}/${info.total}` : `第 ${info.epoch} 轮`;
  let diffNote = "";
  let blocking = false;
  if (typeof window.ehCheckResumeBeforeStart === "function") {
    const rc = await window.ehCheckResumeBeforeStart(target, mode, info.total || null, null);
    if (rc && Array.isArray(rc.diffs) && rc.diffs.length) {
      blocking = Boolean(rc.blocking);
      diffNote = "\n\n【续训一致性校验差异】\n" + rc.diffs.map((d) =>
        `• [${d.severity === "error" ? "阻断" : "提示"}] ${d.label}：期望 ${d.expected}，当前 ${d.actual}`
      ).join("\n");
    }
  }
  if (blocking) {
    toast("续训指纹校验未通过，存在数据/切分/底座不一致，已阻断盲目续训", true);
    await window.ehConfirm(
      `无法直接续训${titleMap[target] || target}（${mode === "retrain" ? "全量重训" : "增量微调"}）：${diffNote}\n\n为防止数据口径污染，系统已阻断本次续训。请先核对样本清单、考卷版本与底座权重，或重新开始训练。`,
      { title: "续训校验未通过", sub: epTxt, tone: "danger", okText: "知道了" }
    );
    return;
  }
  const ok = await window.ehConfirm(
    `确认从断点继续训练${titleMap[target] || target}（${mode === "retrain" ? "全量重训" : "增量微调"}）？\n\n`
    + `断点进度：${epTxt}\n`
    + `检查点：${info.path || "-"}${diffNote}\n\n`
    + "续训会跳过重建数据集，保留原有轮次记录并恢复优化器状态。\n训练期间会暂停线上识别并占用显卡。继续？",
    {
      title: `断点续训 · ${titleMap[target] || target}`,
      sub: epTxt,
      tone: "warn",
      okText: "从断点继续",
    }
  );
  if (!ok) return;
  try {
    const d = await api("/api/studio/train", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target, mode, resume: true }),
    });
    if (!d.ok) { toast(d.error || "续训启动失败", true); return; }
    epochCacheKey = "";
    renderTrainEval(null);
    $("trainLog").textContent = "断点续训已启动，等待输出日志…";
    $("trainLog").hidden = false;
    toast(`断点续训已启动（从 ${epTxt} 继续），请查看右侧实时日志`);
    refreshTrain();
  } catch (e) {
    toast(e.message, true);
  }
}

window.ehHasUnsavedBoxEdits = function () {
  const m = $("boxModal");
  if (!m || m.hidden) return false;
  if (boxEd.sample) return sampleDirty();
  const st = state.cards.get(boxEd.id);
  if (!st || st.moved || st.splitIgnored) return false;
  return !boxesEqual(boxEd.boxes, st.boxes)
    || !boxesEqual(boxEd.negBoxes, st.negBoxes)
    || boxEd.cropBoxes.length > 0
    || $("boxRefined").checked !== !!st.boxRefined
    || (!!boxEd.tagBaseline && !boxTagsSame(boxManualTags(), boxEd.tagBaseline));
};

async function doStopTrain() {
  const t = (trainStatus && trainStatus.training) || {};
  const msg = (t.external && t.pid)
    ? `确认强制结束外部训练进程？\n目标：${t.label || t.target}\nPID：${t.pid}\n\n后端会先核验该 PID 确实属于本项目训练脚本，再结束整个进程树并确认退出。`
    : (t.external
      ? "未检测到进程 PID，确认仅解除当前终端任务占用？"
      : "确认停止当前正在运行的训练任务？已完成轮次的断点会自动保留，之后可点击「续训」继续。");
  if (!(await window.ehConfirm(msg, {
    title: "停止训练", tone: "danger", okText: "确认停止",
  }))) return;
  try {
    const d = await api("/api/studio/stop", { method: "POST" });
    if (!d.ok) { toast(d.error || "操作失败", true); return; }
    toast(d.message || "已停止");
    refreshTrain();
  } catch (e) {
    toast(e.message, true);
  }
}

async function doHot(target) {
  const names = { gate: "门控", attr: "属性", det: "检测器" };
  const candidate = ((trainStatus && trainStatus.candidate_models) || {})[target];
  const tip = `确认用最新验证通过的${names[target] || target}权重`
    + `${candidate ? "\n目标：" + candidate : ""}替换线上模型？\n`
    + "旧权重会自动备份，显存会平滑重载。";
  if (!(await window.ehConfirm(tip, {
    title: `热更新${names[target] || target}模型`, tone: "info", okText: "立即热更新",
  }))) return;
  try {
    const d = await api("/api/studio/hot_update", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target, expected_model: candidate }),
    });
    if (!d.ok) { toast(d.error || "热更新失败", true); return; }
    toast(`已热更新：${d.model}`);
    refreshModelInfo();
    refreshTrain();
  } catch (e) {
    toast(e.message, true);
  }
}

async function refreshModelInfo() {
  try {
    const s = await api("/api/status");
    const m = s.models || {};
    const dev = String(s.device || "").toUpperCase();
    $("modelInfo").textContent = m.det
      ? `检测 ${m.det} · 门控 ${m.gate} · 属性 ${m.attr} · ${dev}`
      : `模型：${s.model} · ${dev}`;
    $("modelInfo").title = s.models_dir ? `模型目录：${s.models_dir}` : "";
  } catch (e) {}
}

function bindStudio() {
  $("trainBtn").addEventListener("click", openTrain);
  $("trainClose").addEventListener("click", closeTrain);
  $("trainBg").addEventListener("click", closeTrain);
  if ($("trainValJumpBtn")) $("trainValJumpBtn").addEventListener("click", focusValSplitCard);
  if ($("valPreviewCancelBtn")) $("valPreviewCancelBtn").addEventListener("click", closeValSplitPreview);
  if ($("valPreviewCloseBtn")) $("valPreviewCloseBtn").addEventListener("click", closeValSplitPreview);
  if ($("valPreviewBg")) $("valPreviewBg").addEventListener("click", closeValSplitPreview);
  if ($("valPreviewConfirmBtn")) $("valPreviewConfirmBtn").addEventListener("click", confirmValSplitApply);
  document.addEventListener("click", (ev) => {
    if (!ev.target.closest || !ev.target.closest(".val-dropdown")) closeValRebuildMenu();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      closeValRebuildMenu();
      const pm = $("valSplitPreviewModal");
      if (pm && !pm.hidden) closeValSplitPreview();
    }
  });
  if ($("trainStopBtn")) $("trainStopBtn").addEventListener("click", doStopTrain);
  if ($("trainLogBottom")) {
    $("trainLogBottom").addEventListener("click", () => {
      const el = $("trainLog");
      el.scrollTop = el.scrollHeight;
    });
  }
  document.querySelectorAll(".train-ep-input").forEach((inp) => {
    const syncEp = (normalize = false) => {
      const tg = inp.dataset.epTarget;
      const md = inp.dataset.epMode || "finetune";
      const raw = parseInt(inp.value, 10);
      if (!Number.isNaN(raw)) {
        const ep = Math.max(1, Math.min(500, raw));
        if (normalize) inp.value = String(ep);
        const saved = readSavedEpochs();
        saved[`${md}:${tg}`] = ep;
        writeSavedEpochs(saved);
      } else if (normalize) {
        const ep = getDefaultEpochs(tg, md);
        inp.value = String(ep);
        const saved = readSavedEpochs();
        saved[`${md}:${tg}`] = ep;
        writeSavedEpochs(saved);
      }
      updateTrainMosaicBadges();
      renderTrainButtons(!!(trainStatus && trainStatus.training && trainStatus.training.active));
    };
    inp.addEventListener("input", () => syncEp(false));
    inp.addEventListener("change", () => syncEp(true));
  });
  document.querySelectorAll(".train-cm-input").forEach((inp) => {
    const syncCm = (normalize = false) => {
      const tg = inp.dataset.cmPctTarget || "det";
      const md = inp.dataset.cmPctMode || "finetune";
      const raw = parseFloat(inp.value);
      if (!Number.isNaN(raw)) {
        const pct = Math.max(0, Math.min(50, raw));
        if (normalize) inp.value = String(pct);
        const saved = readSavedCmPct();
        saved[`${md}:${tg}`] = pct;
        writeSavedCmPct(saved);
      } else if (normalize) {
        const pct = getDefaultCmPct();
        inp.value = String(pct);
        const saved = readSavedCmPct();
        saved[`${md}:${tg}`] = pct;
        writeSavedCmPct(saved);
      }
      updateTrainMosaicBadges();
      renderTrainButtons(!!(trainStatus && trainStatus.training && trainStatus.training.active));
    };
    inp.addEventListener("input", () => syncCm(false));
    inp.addEventListener("change", () => syncCm(true));
  });
  restoreTrainEpochInputs();
  restoreTrainCmInputs();
  updateTrainMosaicBadges();
  document.querySelectorAll("#trainModal [data-target]").forEach((b) => {
    b.addEventListener("click", () => doTrain(b.dataset.target, b.dataset.mode || "finetune"));
  });
  document.querySelectorAll("#trainModal [data-resume-target]").forEach((b) => {
    b.addEventListener("click", () => doResumeTrain(b.dataset.resumeTarget, b.dataset.resumeMode || "finetune"));
  });
  document.querySelectorAll("[data-hot]").forEach((b) => {
    b.addEventListener("click", () => doHot(b.dataset.hot));
  });
  setInterval(refreshModelInfo, 15000);
  refreshModelInfo();

  $("boxBg").addEventListener("click", closeBoxEditor);
  $("boxClose").addEventListener("click", closeBoxEditor);
  $("boxSave").addEventListener("click", () => {
    const st = state.cards.get(boxEd.id);
    if (st) {
      st.boxRefined = $("boxRefined").checked || !boxesEqual(boxEd.boxes, boxEd.orig);
      pushBoxTagsToCard(st);
    }
    commitBoxEditor();
    toast("框和标签已保存到卡片，复制样本时自动入库");
    closeBoxEditor();
  });
  fillAttrSelect($("boxH"), "h", ATTR_TEXT.skip, { wood: true });
  fillAttrSelect($("boxT"), "t", ATTR_TEXT.skip);
  for (const o of C_BASE_OPTS) {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = o;
    lab.append(cb, document.createTextNode(o));
    $("boxC").appendChild(lab);
    cb.addEventListener("change", () => {
      if (!cb.checked) return;
      for (const b of C_BASE_OPTS) {
        if (b !== o) {
          const other = boxCBoxes().find((c) => c.value === b);
          if (other) other.checked = false;
        }
      }
      // 一字带与鱼嘴互斥：自动联动选中非鱼嘴
      if (o === "一字带") boxSetFish(0);
    });
  }
  for (const o of C_FISH_OPTS) {
    const lab = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = o;
    lab.append(cb, document.createTextNode(o));
    $("boxFish").appendChild(lab);
    cb.addEventListener("change", () => {
      if (!cb.checked) return;
      for (const c of boxFishBoxes()) if (c !== cb) c.checked = false;
      // 鱼嘴与一字带互斥：勾选鱼嘴时取消一字带
      if (o === "鱼嘴") {
        const one = boxCBoxes().find((c) => c.value === "一字带");
        if (one) one.checked = false;
      }
    });
  }
  $("boxH").addEventListener("change", boxTagLock);
  $("boxCarryBtn").addEventListener("click", () => {
    boxEd.carry = !boxEd.carry;
    syncCarryBtn();
  });
  syncCarryBtn();
  $("boxPosBtn").addEventListener("click", () => {
    if (boxEd.sample) sampleSaveNext();
    else boxMove("auto");
  });
  $("boxNegBtn").addEventListener("click", () => {
    if (boxEd.sample) sampleConvertNeg();
    else boxMove("auto");
  });
  $("boxUndoBtn").addEventListener("click", boxUndo);
  $("boxSplitBtn").addEventListener("click", () => splitPerson(boxEd.id, "editor"));
  $("boxCropMode").addEventListener("click", () => setCropMode(!boxEd.cropMode));
  if ($("boxNegDrawMode")) {
    $("boxNegDrawMode").addEventListener("click", () => setNegDrawMode(!boxEd.negDrawMode));
  }
  $("boxCropMake").addEventListener("click", boxMakeCrops);
  $("boxCropClear").addEventListener("click", () => {
    boxPushUndo(boxSnapshot());
    boxEd.cropBoxes = [];
    boxEd.cropSel = -1;
    drawBoxCanvas(); updateBoxInfo(); syncCropUI();
  });
  $("boxClear").addEventListener("click", () => {
    boxPushUndo(boxSnapshot());
    if (boxEd.negDrawMode) {
      boxEd.negBoxes = []; boxEd.negSel = -1;
    } else {
      boxEd.boxes = []; boxEd.sel = -1;
    }
    drawBoxCanvas(); updateBoxInfo();
  });
  $("boxReset").addEventListener("click", () => {
    boxPushUndo(boxSnapshot());
    boxEd.boxes = cloneBoxes(boxEd.orig); boxEd.sel = -1;
    drawBoxCanvas(); updateBoxInfo();
  });
  $("boxPrev").addEventListener("click", () => boxStep(-1));
  $("boxNext").addEventListener("click", () => boxStep(1));
  bindBoxCanvas();
  document.addEventListener("keydown", boxHotkeys);
  window.addEventListener("resize", () => {
    if (!$("boxModal").hidden) {
      layoutBoxCanvas();
      drawBoxCanvas();
    }
  });
  refreshTrain();
  clearInterval(trainTimer);
  trainTimer = setInterval(refreshTrain, 5000);
}

bindStudio();
