# -*- coding: utf-8 -*-
"""图片压缩（Web 后端内置）：超过阈值压到指定上限，PNG 转 JPG。

规则与原先 tools/compress_images.py 一致：优先保留分辨率与可用质量，
体积受限时才等比缩小（长边不低于 1600）。
"""
import io
import math
import shutil
import uuid
from pathlib import Path

from PIL import Image

MB = 1024 * 1024
IMG_EXTS = (".jpg", ".jpeg", ".png")
# 单张最多解码 16MP；17MB 大图常见 80-100MP，全量解码会占数百 MB 并拖垮主进程
MAX_DECODE_PIXELS = 16_000_000


def load_rgb(path, max_pixels=MAX_DECODE_PIXELS):
    """读取图片为 RGB；带透明通道的合成到白底，避免透明区域变黑。

    返回 (rgb, exif, icc, draft, (原宽, 原高))。超大 JPEG 先用 draft 在
    DCT 域降采样，再解码，避免几十 MP 的整图 RGB 同时驻留内存。
    """
    with Image.open(path) as im:
        ow, oh = im.size
        draft = 1
        if im.format == "JPEG":
            while (draft < 8
                   and (ow // (draft * 2)) * (oh // (draft * 2)) > max_pixels
                   and max(ow // (draft * 2), oh // (draft * 2)) >= 2000):
                draft *= 2
            if draft > 1:
                im.draft("RGB", (max(1, ow // draft), max(1, oh // draft)))
        im.load()
        exif = im.info.get("exif")
        icc = im.info.get("icc_profile")
        has_alpha = im.mode in ("RGBA", "LA") or (
            im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            rgba = im.convert("RGBA")
            alpha = rgba.getchannel("A")
            if alpha.getextrema()[0] < 255:
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=alpha)
                rgb = bg
            else:
                rgb = rgba.convert("RGB")
        else:
            rgb = im.convert("RGB")
        return rgb, exif, icc, draft, (ow, oh)


def _save_kwargs(quality, exif, icc):
    # 使用标准 4:2:0 色度采样（subsampling=2），编码更快且同画质体积小 ~35%，大幅减少被迫缩图
    kw = dict(format="JPEG", quality=int(quality), subsampling=2)
    if exif:
        kw["exif"] = exif
    if icc:
        kw["icc_profile"] = icc
    return kw


def encode_fast(im, quality, exif, icc):
    buf = io.BytesIO()
    im.save(buf, **_save_kwargs(quality, exif, icc))
    return buf.getvalue()


def _best_quality(im, lo, hi, max_bytes, exif, icc):
    """在 [lo, hi] 内找体积不超上限的最高质量；最小质量都超限则返回 None。"""
    if lo > hi:
        return None
    data = encode_fast(im, lo, exif, icc)
    if len(data) > max_bytes:
        return None
    best_data, best_q = data, lo
    while lo <= hi:
        mid = (lo + hi) // 2
        d = encode_fast(im, mid, exif, icc)
        if len(d) <= max_bytes:
            best_data, best_q = d, mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best_data, best_q


QUALITY_LADDER = (85, 78, 70)


def fit_image(rgb, max_mb, exif, icc, min_dim=160):
    """在 85→78→70 中选不超上限的最高质量；仍超限才等比缩小尺寸。返回 (data,q,im,scale)。

    先测最低档 q=70：若连 q=70 都超限，直接跳过 85/78 并按本次编码体积估算缩放比例，
    避免每张大图白做 3 次无效全分辨率编码。
    """
    max_bytes = int(max_mb * MB * 0.98)
    w, h = rgb.size
    floor_scale = min(1.0, float(min_dim) / max(w, h))
    scale = 1.0
    im = rgb
    q_low = QUALITY_LADDER[-1]
    while True:
        d_low = encode_fast(im, q_low, exif, icc)
        if len(d_low) <= max_bytes:
            for q in QUALITY_LADDER[:-1]:
                data = encode_fast(im, q, exif, icc)
                if len(data) <= max_bytes:
                    return data, q, im, scale
            return d_low, q_low, im, scale
        if max(w, h) * scale <= min_dim * 1.001:
            return d_low, q_low, im, scale
        ratio = math.sqrt(max_bytes / float(max(len(d_low), 1))) * 0.96
        new_scale = max(scale * min(1.0, ratio), floor_scale)
        if new_scale >= scale:
            new_scale = scale * 0.9
        scale = max(new_scale, floor_scale)
        im = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                        Image.Resampling.BICUBIC)


def _unique(p: Path) -> Path:
    stem, suffix = p.stem, p.suffix
    i = 2
    while (p.parent / f"{stem}_{i}{suffix}").exists():
        i += 1
    return p.parent / f"{stem}_{i}{suffix}"


def _compress_to_dst(src: Path, dst: Path, threshold_mb, max_mb, inplace: bool):
    """读取 src 并直接把压缩结果写到 dst（或 PNG 转 JPG 后的新路径），避免先拷贝大图再重读。"""
    ext = src.suffix.lower()
    if ext not in IMG_EXTS:
        if not inplace:
            shutil.copy2(src, dst)
        return dst, None
    try:
        orig = src.stat().st_size
    except Exception:
        if not inplace:
            shutil.copy2(src, dst)
        return dst, None
    max_bytes = int(float(max_mb) * MB)
    if orig <= int(float(threshold_mb) * MB) or orig <= max_bytes:
        if not inplace:
            shutil.copy2(src, dst)
        return dst, None
    tmp = None
    try:
        rgb, exif, icc, draft, (ow, oh) = load_rgb(str(src))
        final, quality, final_im, scale = fit_image(rgb, float(max_mb), exif, icc)
        if len(final) < 4 or not final.startswith(b"\xff\xd8") or not final.endswith(b"\xff\xd9"):
            raise RuntimeError("JPEG 编码输出异常")
        stat = {"old_mb": round(orig / MB, 2), "quality": quality,
                "scale": round(scale / draft, 6),
                "new_w": final_im.width, "new_h": final_im.height,
                "old_w": ow, "old_h": oh}
        tmp = dst.with_name(f".~cmp_{uuid.uuid4().hex[:8]}.tmp")
        written = tmp.write_bytes(final)
        if written != len(final):
            raise RuntimeError("压缩文件写入不完整")
        if ext == ".png":
            target = dst.with_suffix(".jpg")
            if target.exists():
                target = _unique(target)
            tmp.replace(target)
            try:
                if dst.exists() and dst != target:
                    dst.unlink()
            except Exception:
                pass
            stat["new_mb"] = round(len(final) / MB, 2)
            return target, stat
        tmp.replace(dst)
        stat["new_mb"] = round(len(final) / MB, 2)
        return dst, stat
    except Exception as e:
        if tmp is not None and tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
        if not inplace:
            shutil.copy2(src, dst)
        return dst, {"error": str(e)}


def compress_file(path, threshold_mb, max_mb):
    """> threshold_mb 且 > max_mb 的 jpg/png 压到 max_mb 以下；PNG 转 JPG 返回新路径。"""
    p = Path(path)
    return _compress_to_dst(p, p, threshold_mb, max_mb, inplace=True)


def process_copy(src, dst, threshold_mb, max_mb):
    """批量复制用：超阈值的图直接从源图解码压缩写入目标，省去一次完整大文件拷贝。"""
    out, stat = _compress_to_dst(Path(src), Path(dst), threshold_mb, max_mb, inplace=False)
    return str(out), stat
