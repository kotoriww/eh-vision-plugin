# -*- coding: utf-8 -*-
"""ROI 工具：YOLO-Pose 关键点脚部框 + letterbox。训练与推理共用。"""
import numpy as np
from PIL import Image, ImageOps

SIZE = 320


def open_rgb(p):
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def letterbox(im, size=SIZE):
    w, h = im.size
    s = min(size / w, size / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def foot_crop(img, res):
    """以脚踝关键点为中心的完整鞋区框；横躺/关键点不可靠时返回 None（调用方回退整图）。"""
    if res.keypoints is None or res.keypoints.xy is None:
        return None
    kx = res.keypoints.xy.cpu().numpy()
    kc = res.keypoints.conf.cpu().numpy()
    W, H = img.size
    best, best_score = None, 0.0
    for p in range(len(kx)):
        ankles = [i for i in (15, 16) if kc[p][i] > 0.20]
        if not ankles:
            continue
        sh = [i for i in (5, 6) if kc[p][i] > 0.30]
        hp = [i for i in (11, 12) if kc[p][i] > 0.30]
        if len(sh) and len(hp):
            sx = sum(float(kx[p][i][0]) for i in sh) / len(sh)
            sy = sum(float(kx[p][i][1]) for i in sh) / len(sh)
            hx = sum(float(kx[p][i][0]) for i in hp) / len(hp)
            hy = sum(float(kx[p][i][1]) for i in hp) / len(hp)
            if abs(sx - hx) > abs(sy - hy) * 1.3:
                continue
        score = sum(float(kc[p][i]) for i in ankles)
        if score < best_score:
            continue
        y_ankle = max(float(kx[p][i][1]) for i in ankles)
        knees = [i for i in (13, 14) if kc[p][i] > 0.20]
        if knees:
            y_knee = sum(float(kx[p][i][1]) for i in knees) / len(knees)
            leg = abs(y_ankle - y_knee)
        else:
            leg = H * 0.18
        leg = min(max(leg, H * 0.10), H * 0.45)
        xs = [float(kx[p][i][0]) for i in ankles]
        span = max(max(xs) - min(xs), W * 0.05, 40)
        cx = sum(xs) / len(xs)
        width = max(span * 2.6, leg * 1.5, W * 0.20)
        top = y_ankle - leg * 0.65
        bottom = y_ankle + leg * 0.85
        left, right = cx - width / 2, cx + width / 2
        mw, mh = (right - left) * 0.12, (bottom - top) * 0.12
        left, right = max(0.0, left - mw), min(float(W), right + mw)
        top, bottom = max(0.0, top - mh), min(float(H), bottom + mh)
        if right - left < 128:
            add = (128 - (right - left)) / 2
            left, right = max(0.0, left - add), min(float(W), right + add)
        if bottom - top < 128:
            add = (128 - (bottom - top)) / 2
            top, bottom = max(0.0, top - add), min(float(H), bottom + add)
        if right - left < 64 or bottom - top < 64:
            continue
        best = img.crop((int(left), int(top), int(right), int(bottom)))
        best_score = score
    return best


def roi_of(img, res, size=SIZE):
    crop = foot_crop(img, res)
    return letterbox(crop if crop is not None else img, size)
