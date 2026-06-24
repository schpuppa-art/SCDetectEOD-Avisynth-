#!/usr/bin/env python3
"""
scenes_review.py — Scene-cut review and editing tool for SCDetectEOD.

Usage:
    python scenes_review.py [scenes.txt] [video_file]
    python scenes_review.py scenes.txt video_file

    Or drag-and-drop files onto the window (requires: pip install windnd).


Dependencies:
    pip install av Pillow numpy
    pip install windnd          (optional — Windows drag-and-drop)

Keyboard shortcuts:
    Left / Right        ±1 frame
    Up / Down           ±25 frames  (same as AvsPmod)
    Shift+Left/Right    ±10 frames
    Ctrl+Left/Right     ±100 frames
    PageUp / PageDown   previous / next scene marker
    Home / End          first / last scene marker
    Delete              remove marker at current frame
    A  or  Insert       add marker at current frame
    P                   patrol segment (current → next marker)
    G                   go to frame number (dialog)
    Ctrl+S              save scenes.txt
    Ctrl+Z              undo last edit
    Space               next scene marker (review flow)
    Escape              close patrol strip
"""

import os
import sys
import bisect
import csv
import subprocess
import threading
import shutil
import re
from fractions import Fraction
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext, simpledialog
from collections import OrderedDict

# ── mandatory deps ─────────────────────────────────────────────────────────
try:
    from PIL import Image, ImageTk, ImageChops, ImageStat, ImageFilter
except ImportError:
    sys.exit("Pillow required:  pip install Pillow")

try:
    import numpy as np
except ImportError:
    sys.exit("numpy required:  pip install numpy")

try:
    import av
except ImportError:
    sys.exit("PyAV required:  pip install av")

# ── optional deps ──────────────────────────────────────────────────────────
HAS_WINDND = False
try:
    import windnd
    import ctypes
    HAS_WINDND = True
except ImportError:
    pass

# fade_lora.py рядом с этим файлом. Импорт не падает без torch — модуль сам
# держит HAS_TORCH; проверка torch — в момент открытия диалога.
HAS_FADELORA = False
try:
    import fade_lora
    HAS_FADELORA = True
except Exception:
    pass

VIDEO_EXTS = {'.avs', '.mkv', '.avi', '.mp4', '.mpg', '.mpeg', '.vob',
              '.ts', '.m2ts', '.mov', '.wmv'}


# ═══════════════════════════════════════════════════════════════════════════

# ---------------------------------------------------------------------------
#  Motion lag-2 measure (validation axis for the flicker residue, see
#  scdetect-flicker-residue.md). Hypothesis: at a flicker FP, frame n-2 is
#  in the SAME lighting state and motion-compensating n-2 -> n restores the
#  frame well (the underlying scene continues); at a real cut there is
#  nothing to restore from. The delta=1 motion gate fails here precisely
#  because n-1 is in the OTHER lighting state: compensation moves blocks but
#  cannot change luma. Output: per-frame ssim(src, mc1) and ssim(src, mc2)
#  on the 160x120 thumb, same SSIM formula as the datasheet metrics.
# ---------------------------------------------------------------------------

# Источник — как в Analyze: Import того же файла, который открыл
# просмотрщик (project-AVS; загрузка источника, DGI-приоритет и
# cachefile живут там). LWLibavVideoSource здесь не место: просмотрщик
# принимает .avs, и кормить его avformat'у — гарантированный
# Failed to avformat_open_input.
MC2_AVS_TEMPLATE = (
    'Import("{video}")\n'
    'ConvertToYV12()\n'
    'Trim({start}, {end})\n'
    'src = last\n'
    'sup = src.MSuper(pel=2, sharp=2)\n'
    # isb=false: reference = n-delta (isb=true смотрит к n+delta — с ним
    # склейки восстанавливаются из будущего и измерение слепнет).
    # Два размера блока в одном прогоне: 4x4 — как в продакшен-шаблоне,
    # но это patch-match, способный собрать что угодно из чего угодно
    # (TP 7829: тёмная склейка восстановилась на 991); 16x16 — честное
    # движение: чужую сцену из крупных блоков не собрать.
    # scbehavior=false: на SC отдавать референс, не исходник.
    'vec1b4  = sup.MAnalyse(isb=false, delta=1, blksize=4,  overlap=2)\n'
    'vec2b4  = sup.MAnalyse(isb=false, delta=2, blksize=4,  overlap=2)\n'
    'vec1b16 = sup.MAnalyse(isb=false, delta=1, blksize=16, overlap=8)\n'
    'vec2b16 = sup.MAnalyse(isb=false, delta=2, blksize=16, overlap=8)\n'
    'm1b4  = src.MCompensate(sup, vec1b4,  thSCD1=999999, thSCD2=255, scbehavior=false)\n'
    'm2b4  = src.MCompensate(sup, vec2b4,  thSCD1=999999, thSCD2=255, scbehavior=false)\n'
    'm1b16 = src.MCompensate(sup, vec1b16, thSCD1=999999, thSCD2=255, scbehavior=false)\n'
    'm2b16 = src.MCompensate(sup, vec2b16, thSCD1=999999, thSCD2=255, scbehavior=false)\n'
    'StackHorizontal(src, m1b4, m2b4, m1b16, m2b16)\n'
)


def read_y4m_y_planes(stream):
    """Generator of Y planes (h, w) uint8 from a y4m byte stream."""
    header = b''
    while not header.endswith(b'\n'):
        b1 = stream.read(1)
        if not b1:
            raise RuntimeError("y4m: empty avs2pipemod output")
        header += b1
    w = h = None
    subsamp = '420'
    for fld in header.decode('ascii', 'replace').split()[1:]:
        if fld.startswith('W'):
            w = int(fld[1:])
        elif fld.startswith('H'):
            h = int(fld[1:])
        elif fld.startswith('C'):
            subsamp = fld[1:]
    if not w or not h:
        raise RuntimeError(f"y4m: bad header {header!r}")
    if subsamp.startswith('420'):
        chroma = (w // 2) * (h // 2) * 2
    elif subsamp.startswith('422'):
        chroma = (w // 2) * h * 2
    elif subsamp.startswith('444'):
        chroma = w * h * 2
    else:
        raise RuntimeError(f"y4m: unsupported chroma {subsamp}")
    ysize = w * h
    while True:
        line = b''
        while not line.endswith(b'\n'):
            b1 = stream.read(1)
            if not b1:
                return
            line += b1
        if not line.startswith(b'FRAME'):
            raise RuntimeError(f"y4m: expected FRAME, got {line!r}")
        buf = stream.read(ysize + chroma)
        if len(buf) < ysize + chroma:
            return
        yield np.frombuffer(buf, dtype=np.uint8, count=ysize).reshape(h, w)


#  avs2pipemod detection (for "Analyze new video" feature)
# ═══════════════════════════════════════════════════════════════════════════

def _find_avs2pipemod():
    """Return path to avs2pipemod64.exe / avs2pipemod.exe or None."""
    env = os.environ.get('AVS2PIPEMOD')
    if env and os.path.isfile(env):
        return env
    candidates = [
        r'C:\avs2\avs2pipemod64.exe',
        r'C:\avs2\avs2pipemod.exe',
        r'C:\AviSynth+\avs2pipemod64.exe',
        r'C:\AviSynth+\avs2pipemod.exe',
        r'C:\Program Files\AviSynth+\avs2pipemod64.exe',
        r'C:\Program Files\AviSynth+\avs2pipemod.exe',
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    found = shutil.which('avs2pipemod64') or shutil.which('avs2pipemod')
    return found

AVS2PIPE = _find_avs2pipemod()
HAS_AVS2PIPE = AVS2PIPE is not None



# AVS template для analysis pass — Import пользовательского .avs +
# MVTools motion-compensated clip + SCDetectEOD с mc_clip параметром.
#
# КРИТИЧНО: MVTools имеет встроенный scene-change detector. По умолчанию
# на cut'ах он отказывается компенсировать (vectors=0), и MCompensate
# возвращает копию текущего кадра — это даёт ложно-высокий ssim_mc.
# thSCD1=255, thSCD2=255 отключают этот SC detector, MVTools компенсирует
# даже на cut'ах. На реальном cut компенсация будет с рандомными vectors
# и не восстановит SSIM → cut проходит. На motion компенсация работает
# → SSIM высокий → cut отбрасывается.
#
# pel=2 — subpixel precision (точнее compensation). blksize=8 — мелкие
# blocks для тонкого motion field. overlap=4 — сглаживание границ.
AVS_TEMPLATE = '''Import("{avs_path}")
src = last
sup = src.MSuper(pel=2, sharp=2)
vec_b = sup.MAnalyse(isb=true, blksize=4, overlap=2)
vec_f = sup.MAnalyse(isb=false, blksize=4, overlap=2)
mc_b  = src.MCompensate(sup, vec_b, thSCD1=999999, thSCD2=255)
mc_f  = src.MCompensate(sup, vec_f, thSCD1=999999, thSCD2=255)
src
SCDetectEOD(th_ssim=900, th_tratio=200, th_hist_gate=150, flash_window=10, flash_recovery_ssim=800, mc_clip=mc_b, mc_clip_f=mc_f, motion_recovery=700, strong_cut_ssim=400, alt_ssim_max=700, uv_strong=250, uv_strong_block=600, dark_meanY_thr=25, spatial_pixel_thr=30, min_spread=100, edge_threshold=100, verbose=true)
'''


def build_avs_script_from_params(ap, p):
    """Builds the AVS_TEMPLATE-shaped script, with SCDetectEOD args
    substituted from a tuned params dict. Preserves MV chain and
    flash params (which the tuner doesn't touch)."""
    return (
        f'Import("{ap}")\n'
        f'src = last\n'
        f'sup = src.MSuper(pel=2, sharp=2)\n'
        f'vec_b = sup.MAnalyse(isb=true, blksize=4, overlap=2)\n'
        f'vec_f = sup.MAnalyse(isb=false, blksize=4, overlap=2)\n'
        f'mc_b  = src.MCompensate(sup, vec_b, thSCD1=999999, thSCD2=255)\n'
        f'mc_f  = src.MCompensate(sup, vec_f, thSCD1=999999, thSCD2=255)\n'
        f'src\n'
        f'SCDetectEOD('
        f"th_ssim={p['th_ssim']}, "
        f"th_tratio={p['th_tratio']}, "
        f"th_hist_gate={p['th_hist_gate']}, "
        f"flash_window=10, flash_recovery_ssim=800, "
        f"mc_clip=mc_b, mc_clip_f=mc_f, "
        f"motion_recovery={p.get('motion_recovery', 700)}, "
        f"strong_cut_ssim={p['strong_cut_ssim']}, "
        f"alt_ssim_max={p['alt_ssim_max']}, "
        f"uv_strong={p['uv_strong']}, "
        f"uv_strong_block={p['uv_strong_block']}, "
        f"dark_meanY_thr={p['dark_meanY_thr']}, "
        f"spatial_pixel_thr=30, "
        f"min_spread={p['min_spread']}, "
        f"edge_threshold={p['edge_threshold']}, "
        f"verbose=true)\n"
    )




# ═══════════════════════════════════════════════════════════════════════════
#  Auto-tune (coordinate descent) — decision-rule simulator + scoring.
#
#  Used by DebugDatasheet's "Auto-tune from labels" button. Same logic
#  as tune_params.py CLI (kept in sync — if you change one, update the
#  other). Operates on the per-frame metric cache the datasheet has
#  already computed; no I/O of its own.
#
#  KNOWN LIMITATIONS (simulation vs real plugin):
#  - Flash gate not simulated (needs look-ahead frames outside the range).
#    Templates use flash_window=10, so a frame the tuner counts as TP may
#    be dropped by the real flash gate. Expect minor score drift on
#    flash-heavy material.
#  - Assumes hist_metric=0 (L1). If the plugin ran with hist_metric=1
#    (chi²), CSV dHist values are on a different scale and the tuned
#    th_hist_gate / uv_strong values will not transfer.
#  - Motion gate applied only where ssim_mc data exists; for frames
#    without it the gate is assumed to pass.
# ═══════════════════════════════════════════════════════════════════════════

DEFAULT_TUNE_PARAMS = {
    'th_ssim':         850,
    'th_hist_gate':    150,
    'th_tratio':       200,
    'min_spread':      100,
    'edge_threshold':  100,
    'strong_cut_ssim': 400,
    'alt_ssim_max':    700,
    'uv_strong':       250,
    'uv_strong_block': 600,
    'dark_meanY_thr':  25,
    # Adaptive background gate (v3.4). 0 = OFF. Threshold is ratio x10
    # (18 = require metric >= 1.8x median of the previous 15 frames).
    # UNCONDITIONAL gate — applies even when bypass fires, because on
    # flicker material strong_cut bypass is exactly what lets FP through.
    # Fixed (not tunable from CSV — would need extra data):
    'motion_recovery': 700,
    'min_scene':       6,
}

# Sweep ranges for coordinate descent. (start, stop, step), inclusive.
#
# Bypass-related params (strong_cut_ssim, alt_ssim_max, uv_strong,
# uv_strong_block, dark_meanY_thr) start at 0, which DISABLES that bypass
# path. This matters on turbulent / surreal material (rapid intercutting,
# flicker, sparks) where the bypass logic — built on "one strong signal =
# definitely a cut" — backfires: intra-scene frames there are as different
# as real cuts, so bypass opens the floodgates to FP. On such material the
# tuner correctly drives bypass params to 0, letting the t_ratio gate
# (which DOES separate real cuts from flicker) do its job.
TUNE_PARAM_RANGES = {
    'th_ssim':         (700, 950, 10),
    'th_hist_gate':    (100, 600, 20),
    'th_tratio':       (0,   400, 20),
    'min_spread':      (0,   250, 10),
    'edge_threshold':  (0,   200, 10),
    'strong_cut_ssim': (0,   500, 25),   # 0 = strong_cut bypass OFF
    'alt_ssim_max':    (0,   800, 50),   # 0 = palette bypass OFF
    'uv_strong':       (0,   400, 25),   # 0 = global-UV bypass OFF
    'uv_strong_block': (0,   900, 50),   # 0 = block-UV bypass OFF
    'dark_meanY_thr':  (0,   40,  2),    # 0 = dark bypass OFF
}


def adaptive_ratio_map(rows, window):
    """
    Backward-window adaptive ratios (v3.4 gate).

    For every row: ratio = metric(n) / max(median(metric over frames
    [n-window, n-1] of the same source), 1.0), for dHistY and dLBP.
    Physics: flicker keeps the palette oscillating between the SAME
    states → dHist is high but STEADILY high → ratio ≈ 1.1; a real cut
    jumps into a NEW palette → burst ~3x over the local background.

    Backward-only window validated against full ±window on the
    7642-9289 / 112408-113872 CSVs: AUC 0.870 vs 0.882, identical TP
    set at the 1.8/1.3 gate — lookahead is not worth the complexity.

    Returns {(source, frame): (r_hist, r_lbp)}; rows with an empty
    background window map to (None, None) → gate auto-passes (mirrors
    the plugin at clip start).
    """
    by_src = {}
    for r in rows:
        f = r.get('frame')
        if f is None:
            continue
        by_src.setdefault(r.get('source', ''), []).append(r)

    out = {}
    for src, lst in by_src.items():
        lst.sort(key=lambda r: r['frame'])
        n = len(lst)
        lo = 0
        for i, r in enumerate(lst):
            f = r['frame']
            while lo < i and lst[lo]['frame'] < f - window:
                lo += 1
            bh = [(lst[j].get('dHistY') or 0)
                  for j in range(lo, i) if lst[j]['frame'] < f]
            bl = [(lst[j].get('dLBP') or 0)
                  for j in range(lo, i) if lst[j]['frame'] < f]
            if not bh:
                out[(src, f)] = (None, None)
                continue
            bh.sort(); bl.sort()
            m = len(bh)
            med_h = bh[m // 2] if m % 2 else (bh[m//2 - 1] + bh[m//2]) / 2
            med_l = bl[m // 2] if m % 2 else (bl[m//2 - 1] + bl[m//2]) / 2
            med_h = max(med_h, 1.0)
            med_l = max(med_l, 1.0)
            out[(src, f)] = ((r.get('dHistY') or 0) / med_h,
                             (r.get('dLBP') or 0) / med_l)
    return out


def tune_simulate(rows, p):
    """
    Simulate SCDetectEOD decision rule with parameters p over rows.
    Each row is a dict with metric keys (ssim, t_ratio, spread, dHistY,
    dHistUV, max_block_uv, mean_block_uv, dLBP, dMeanY, meanY,
    edge_mass_cur, edge_mass_prev, ssim_mc_b, ssim_mc_f) — same shape
    as DebugDatasheet's per-frame metric dict, with 'frame' field added.
    Missing metric → row is ignored (cannot decide).
    Returns set of frame numbers that would be flagged as boundary.
    """
    candidates = []  # (frame, ssim)

    for r in rows:
        ssim = r.get('ssim')
        if ssim is None:
            continue

        if ssim > p['th_ssim']:
            continue

        dHY = r.get('dHistY') or 0
        dHUV = r.get('dHistUV') or 0
        if dHY + dHUV < p['th_hist_gate']:
            continue

        meanY = r.get('meanY') or 0
        max_blk = r.get('max_block_uv') or 0
        is_dark = (meanY < p['dark_meanY_thr'])
        strong_cut = (p['strong_cut_ssim'] > 0
                      and ssim <= p['strong_cut_ssim'])
        alt_global = (p['uv_strong'] > 0 and dHUV >= p['uv_strong'])
        alt_block = (p['uv_strong_block'] > 0
                     and max_blk >= p['uv_strong_block'])
        strong_cut_alt = (p['alt_ssim_max'] > 0
                          and ssim <= p['alt_ssim_max']
                          and (alt_global or alt_block))
        bypass = strong_cut or strong_cut_alt or is_dark

        # spread
        if not bypass and p['min_spread'] > 0:
            sp = r.get('spread')
            if sp is None or sp < p['min_spread']:
                continue
        # edge ratio
        if not bypass and p['edge_threshold'] > 0:
            ec = r.get('edge_mass_cur') or r.get('edge_cur') or 0
            ep = r.get('edge_mass_prev') or r.get('edge_prev') or 0
            mx = max(ec, ep)
            if mx > 0:
                ratio = abs(ec - ep) * 1000 // mx
                if ratio < p['edge_threshold']:
                    continue
        # t_ratio (v3.3): bypass обходит (как в плагине v3.3 — гейт под
        # !bypass). adaptive/lag-2 в v3.3 нет.
        if not bypass and p['th_tratio'] > 0:
            tr = r.get('t_ratio')
            if tr is None or tr < p['th_tratio']:
                continue

        # motion gate: apply only when ssim_mc data present
        # motion gate — UNCONDITIONAL (bypass does NOT skip).
        if p['motion_recovery'] > 0:
            mc_b = r.get('ssim_mc_b')
            mc_f = r.get('ssim_mc_f')
            if mc_b is not None and mc_b >= 0:
                b_rec = (mc_b < 990 and mc_b >= p['motion_recovery'])
                if mc_f is not None and mc_f >= 0:
                    f_rec = (mc_f < 990 and mc_f >= p['motion_recovery'])
                    if b_rec and f_rec:
                        continue
                else:
                    if b_rec:
                        continue

        candidates.append((r['frame'], ssim))

    # Best-in-window selection.
    # Tie-break mirrors the plugin: at equal SSIM the EARLIER frame wins
    # (plugin's pending loop keeps the existing candidate on pit->ssim <= pc.ssim).
    ms = p['min_scene']
    if ms <= 0:
        return {f for f, _ in candidates}
    candidates.sort(key=lambda x: x[0])
    selected = set()
    for i, (f, s) in enumerate(candidates):
        is_best = True
        for j, (f2, s2) in enumerate(candidates):
            if i == j:
                continue
            if abs(f - f2) < ms:
                if s2 < s or (s2 == s and f2 < f):
                    is_best = False
                    break
        if is_best:
            selected.add(f)
    return selected


def tune_score(rows, selected, beta=0.5):
    """
    F-beta score against gt_label field. 'unsure' and unlabeled ignored.
    Returns (f_beta, tp, fp, fn).
    """
    tp = fp = fn = 0
    for r in rows:
        gt = r.get('gt_label', '')
        if gt not in ('cut', 'not_cut'):
            continue
        is_sel = r['frame'] in selected
        if gt == 'cut':
            if is_sel:
                tp += 1
            else:
                fn += 1
        else:
            if is_sel:
                fp += 1
    if tp + fp == 0 or tp + fn == 0:
        return 0.0, tp, fp, fn
    P = tp / (tp + fp)
    R = tp / (tp + fn)
    if P == 0 and R == 0:
        return 0.0, tp, fp, fn
    b2 = beta * beta
    f = (1 + b2) * P * R / (b2 * P + R)
    return f, tp, fp, fn


def tune_coordinate_descent(rows, beta=0.5, max_iter=5,
                             progress_callback=None):
    """
    Coordinate descent. progress_callback(message_str) is called between
    parameter sweeps so the UI can show progress.
    Returns (best_params, best_score, history) where history is a list
    of (iter, param_name, old_value, new_value, score) tuples.
    """
    params = dict(DEFAULT_TUNE_PARAMS)
    best_score, _, _, _ = tune_score(rows, tune_simulate(rows, params), beta)
    history = []

    for iteration in range(max_iter):
        any_change = False
        for pname, (lo, hi, step) in TUNE_PARAM_RANGES.items():
            cur_value = params[pname]
            cur_best_value = cur_value
            cur_best_score = best_score

            if progress_callback:
                progress_callback(f"iter {iteration+1}: sweeping {pname}…")

            v = lo
            while v <= hi:
                params[pname] = v
                s, _, _, _ = tune_score(rows, tune_simulate(rows, params),
                                         beta)
                if s > cur_best_score + 1e-9:
                    cur_best_score = s
                    cur_best_value = v
                v += step

            params[pname] = cur_best_value
            if cur_best_value != cur_value:
                any_change = True
                best_score = cur_best_score
                history.append((iteration + 1, pname, cur_value,
                                cur_best_value, best_score))
        if not any_change:
            break

    return params, best_score, history


# ═══════════════════════════════════════════════════════════════════════════
#  Frame cache
# ═══════════════════════════════════════════════════════════════════════════

class FrameCache:
    """LRU cache for decoded PIL images."""

    def __init__(self, maxsize=300):
        self._d = OrderedDict()
        self._max = maxsize

    def get(self, key):
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        return None

    def put(self, key, val):
        if key in self._d:
            self._d.move_to_end(key)
        else:
            if len(self._d) >= self._max:
                self._d.popitem(last=False)
        self._d[key] = val

    def clear(self):
        self._d.clear()


# ═══════════════════════════════════════════════════════════════════════════
#  Auto-AVS generator — для drop'а источников (mkv/vob/ts/mp4/avi и т.д.)
# ═══════════════════════════════════════════════════════════════════════════
#  Главное правило: если рядом с источником УЖЕ есть .avs — использовать его,
#  не создавать новый. Это защита от рассинхрона: scenes.txt привязан к
#  конкретному .avs (через который его создали), и если просмотрщик откроет
#  ДРУГОЙ .avs (например со своим IVTC) — нумерация разойдётся.
#  Поиск приоритетом: scuts.avs → <base>.avs → <base>.auto.avs.

DGDECODENV_DLL_CANDIDATES = [
    r"C:\dgdecnv_251\DGDecodeNV.dll",
    r"C:\dgdecnv\DGDecodeNV.dll",
    r"C:\Program Files\DGDecNV\DGDecodeNV.dll",
]

DGINDEXNV_EXE_CANDIDATES = [
    os.environ.get("DGINDEXNV", ""),
    r"C:\dgdecnv_251\DGIndexNV.exe",
    r"C:\dgdecnv\DGIndexNV.exe",
    r"C:\Program Files\DGDecNV\DGIndexNV.exe",
]


def _find_ffmpeg():
    """ffmpeg.exe для FFV1 cache build."""
    env = os.environ.get("FFMPEG")
    if env and os.path.isfile(env):
        return env
    for p in [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\avs2\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ]:
        if os.path.isfile(p):
            return p
    return shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")


FFMPEG = _find_ffmpeg()
HAS_FFMPEG = FFMPEG is not None


def _find_dgdecodenv_dll():
    for p in DGDECODENV_DLL_CANDIDATES:
        if p and os.path.isfile(p):
            return p
    return None


def _find_dgindexnv_exe():
    for p in DGINDEXNV_EXE_CANDIDATES:
        if p and os.path.isfile(p):
            return p
    return None


def find_existing_avs(source_path):
    """Поиск рядом с источником УЖЕ существующего .avs.
    Приоритет:
      1) <src_dir>/<base>.avs
      2) <src_dir>/<base>.auto.avs
    Возвращает путь или None.
    """
    src_dir = os.path.dirname(os.path.abspath(source_path))
    base = os.path.splitext(os.path.basename(source_path))[0]
    for candidate in [
        os.path.join(src_dir, base + ".avs"),
        os.path.join(src_dir, base + ".auto.avs"),
    ]:
        if os.path.isfile(candidate):
            return candidate
    return None


def _find_dgi_for(source_path):
    """Поиск .dgi рядом с источником (стандарт: dgi/<base>.dgi)."""
    base = os.path.splitext(os.path.basename(source_path))[0]
    src_dir = os.path.dirname(os.path.abspath(source_path))
    for c in [
        os.path.join(src_dir, "dgi", base + ".dgi"),
        os.path.join(src_dir, base + ".dgi"),
        os.path.join(os.path.dirname(src_dir), "dgi", base + ".dgi"),
    ]:
        if os.path.isfile(c):
            return c
    return None


def _expected_dgi_path(source_path):
    base = os.path.splitext(os.path.basename(source_path))[0]
    src_dir = os.path.dirname(os.path.abspath(source_path))
    return os.path.join(src_dir, "dgi", base + ".dgi")


def generate_dgi(source_path, on_log=lambda s: None,
                 on_progress=lambda v: None,
                 on_error=lambda title, msg: None):
    """DGIndexNV.exe -i src -o dgi -h -e — пишет .dgi в <src_dir>/dgi/.
    Возвращает путь к .dgi при успехе, None при отказе.
    При неудаче зовёт on_error(title, full_log) — caller может показать
    в messagebox чтобы юзер увидел.
    """
    exe = _find_dgindexnv_exe()
    if not exe:
        on_log("[dgi] DGIndexNV.exe не найден")
        on_error("DGIndexNV.exe не найден",
                 f"Не нашёл DGIndexNV.exe в стандартных путях:\n" +
                 "\n".join(f"  • {p}" for p in DGINDEXNV_EXE_CANDIDATES if p) +
                 "\n\nУстанови переменную окружения DGINDEXNV "
                 "или положи DGIndexNV.exe в один из этих путей.")
        return None
    dgi_path = _expected_dgi_path(source_path)
    if os.path.isfile(dgi_path):
        on_log(f"[dgi] {os.path.basename(dgi_path)} уже есть")
        return dgi_path
    os.makedirs(os.path.dirname(dgi_path), exist_ok=True)

    on_log(f"[dgi] {exe}")
    on_log(f"[dgi] indexing: {os.path.basename(source_path)}")
    cmd = [exe, "-i", source_path, "-o", dgi_path, "-h", "-e"]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="cp1251", errors="replace",
            bufsize=1,
        )
    except Exception as exc:
        on_log(f"[dgi] spawn failed: {exc}")
        on_error("DGIndexNV запуск провалился", str(exc))
        return None

    output_buf = []
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        stripped = line.rstrip()
        m = re.match(r"^\s*(\d+)\s*$", stripped)
        if m:
            v = int(m.group(1))
            if 0 <= v <= 100:
                on_progress(v)
                continue
        if stripped:
            output_buf.append(stripped)
    proc.wait()

    if proc.returncode != 0 or not os.path.isfile(dgi_path):
        full_log = "\n".join(output_buf) if output_buf else "(нет вывода)"
        on_log(f"[dgi] FAILED (exit={proc.returncode})")
        for line in output_buf[-20:]:
            on_log(f"[dgi]   {line}")
        try:
            if os.path.isfile(dgi_path) and os.path.getsize(dgi_path) == 0:
                os.remove(dgi_path)
        except OSError:
            pass
        on_error(
            f"DGIndexNV failed (exit={proc.returncode})",
            f"Команда:\n{' '.join(cmd)}\n\n"
            f"Output:\n{full_log}\n\n"
            f"Возможные причины:\n"
            f"  • DGIndexNV не поддерживает этот контейнер из CLI\n"
            f"    (попробуй индексировать руками через GUI: запусти\n"
            f"    DGIndexNV.exe, File → Open, выбери {os.path.basename(source_path)},\n"
            f"    File → Save Project)\n"
            f"  • Источник Hi10P / VC-1 / другой формат не для NVDEC\n\n"
            f"Просмотрщик откроется через LWLibavVideoSource (медленнее).")
        return None
    on_log(f"[dgi] wrote {os.path.basename(dgi_path)}")
    return dgi_path


def _probe_video(source_path):
    """Через ffprobe — width, height, fps_num, fps_den. None при ошибке.
    Использует ffprobe вместо PyAV, потому что PyAV из стека убран."""
    ffprobe = (os.environ.get("FFPROBE")
               or shutil.which("ffprobe")
               or r"C:\ffmpeg\bin\ffprobe.exe"
               or r"C:\avs2\ffprobe.exe")
    if not ffprobe or not os.path.isfile(ffprobe):
        return None
    try:
        out = subprocess.check_output(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,r_frame_rate",
             "-of", "default=noprint_wrappers=1", source_path],
            stderr=subprocess.STDOUT, timeout=30,
        )
    except Exception:
        return None
    text = out.decode("utf-8", errors="replace")
    info = {}
    for line in text.splitlines():
        if line.startswith("width="):
            try: info["width"] = int(line.split("=", 1)[1])
            except ValueError: pass
        elif line.startswith("height="):
            try: info["height"] = int(line.split("=", 1)[1])
            except ValueError: pass
        elif line.startswith("r_frame_rate="):
            v = line.split("=", 1)[1]
            if "/" in v:
                a, b = v.split("/", 1)
                try:
                    info["fps_num"] = int(a)
                    info["fps_den"] = int(b)
                except ValueError:
                    pass
    if not all(k in info for k in ("width", "height", "fps_num", "fps_den")):
        return None
    return info


def build_ffv1_cache(source_path, cache_mkv,
                     target_h=480,
                     on_log=lambda s: None,
                     on_progress=lambda v: None):
    """Один проход IVTC через avs2pipemod | ffmpeg → FFV1 lossless cache.mkv.
    
    Создаёт временный pre-pass AVS:
      LoadPlugin DGDecodeNV.dll          (если .dgi есть)
      DGSource(...)  /  LWLibavVideoSource(...)
      TFM().TDecimate()
      Spline36Resize(W, target_h)        (если нужен downscale)
      Prefetch(4)
    Прогоняет через avs2pipemod -y4mp ... | ffmpeg -c:v ffv1 ...
    
    После этого cache.mkv содержит ровно те же кадры что выдаёт TFM().TDecimate()
    при последовательном проходе. Любой дальнейший reader (AvsPmod, просмотрщик)
    читает cache.mkv через LWLibavVideoSource — нумерация фиксированная,
    никакого IVTC на лету.
    """
    if not (AVS2PIPE and HAS_FFMPEG):
        on_log("[cache] нужны avs2pipemod + ffmpeg")
        return False

    info = _probe_video(source_path)
    if not info:
        on_log("[cache] probe failed")
        return False

    # Pre-pass AVS строим во временном файле рядом с источником.
    # DGI к этому моменту уже создан в auto_generate_avs (если возможно).
    pre_avs = source_path + ".prepass.avs"

    dgi = _find_dgi_for(source_path)
    dll = _find_dgdecodenv_dll() if dgi else None

    lines = []
    if dgi and dll:
        lines.append(f'LoadPlugin("{dll}")')
        lines.append('')
        lines.append(f'DGSource("{dgi}")')
    else:
        lines.append(f'LWLibavVideoSource("{source_path}")')
    lines.append('TFM().TDecimate()')

    if info["height"] > target_h:
        target_w = max(2, (info["width"] * target_h // info["height"]) & ~1)
        lines.append(f'Spline36Resize({target_w}, {target_h})')
    lines.append('Prefetch(4)')

    try:
        with open(pre_avs, "w", encoding="cp1251") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as exc:
        on_log(f"[cache] save pre-pass AVS failed: {exc}")
        return False

    # Запуск avs2pipemod | ffmpeg в pipe.
    on_log(f"[cache] start FFV1 build → {os.path.basename(cache_mkv)}")
    try:
        p1 = subprocess.Popen(
            [AVS2PIPE, "-y4mp", pre_avs],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        p2 = subprocess.Popen(
            [FFMPEG, "-y",
             "-f", "yuv4mpegpipe", "-i", "-",
             "-c:v", "ffv1", "-level", "3", "-slicecrc", "1",
             "-progress", "pipe:2",
             cache_mkv],
            stdin=p1.stdout, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True, encoding="cp1251", errors="replace",
        )
        p1.stdout.close()
    except Exception as exc:
        on_log(f"[cache] spawn failed: {exc}")
        try: os.remove(pre_avs)
        except OSError: pass
        return False

    # Грубая оценка total_frames после IVTC: 30000/1001 → 24000/1001 = ×4/5.
    src_frames = info.get("frames")
    if src_frames and 29.96 < info["fps_num"] / info["fps_den"] < 29.98:
        expected_frames = src_frames * 4 // 5
    else:
        expected_frames = src_frames or 0

    frame_re = re.compile(r"frame=\s*(\d+)")
    last_pct = -1
    for line in p2.stderr:
        m = frame_re.search(line)
        if m and expected_frames:
            n = int(m.group(1))
            pct = min(99, n * 100 // expected_frames)
            if pct != last_pct:
                on_progress(pct)
                last_pct = pct

    p1.wait()
    p2.wait()

    try: os.remove(pre_avs)
    except OSError: pass

    if p2.returncode != 0 or not os.path.isfile(cache_mkv):
        on_log(f"[cache] FAILED (ffmpeg rc={p2.returncode})")
        try: os.remove(cache_mkv)
        except OSError: pass
        return False

    on_progress(100)
    on_log(f"[cache] OK → {os.path.basename(cache_mkv)}")
    return True


def auto_generate_avs(source_path, target_h=480,
                      on_log=lambda s: None,
                      on_progress=lambda v: None,
                      on_confirm=lambda msg: True,
                      on_error=lambda title, msg: None):
    """Создаёт <src>.auto.avs.

    Логика:
      1) Если есть существующий <src>.auto.avs — берём его.
      2) Probe источника → fps, w, h.
      3) **DGI всегда** — если есть DGIndexNV и .dgi ещё нет, индексируем
         сразу (NVDEC random access нужен и для cache build, и для прямого
         просмотра).
      4) Если NTSC pulldown (29.97) — нужен IVTC. Чтобы избежать
         non-determinism TFM/TDecimate при random seek, СНАЧАЛА строим
         FFV1 lossless cache.mkv (один раз, sequential через
         TFM().TDecimate()), потом .auto.avs читает cache.mkv.
         Перед билдом cache спрашиваем подтверждение через on_confirm().
      5) Если не NTSC pulldown — обычный .auto.avs c DGSource или LWLibav,
         без IVTC, опц. resize, Prefetch(4).
    Возвращает путь к .auto.avs или None.
    """
    save_to = os.path.splitext(source_path)[0] + ".auto.avs"
    if os.path.isfile(save_to):
        on_log(f"[auto-avs] using existing {os.path.basename(save_to)}")
        return save_to

    info = _probe_video(source_path)
    if not info:
        on_log(f"[auto-avs] probe failed for {os.path.basename(source_path)}")
        return None

    w, h = info["width"], info["height"]
    fps = info["fps_num"] / info["fps_den"] if info["fps_den"] else 0

    # Если это уже cache.mkv (FFV1 lossless после-IVTC) — индексировать
    # и применять IVTC не нужно. Просто LWLibav.
    is_cache_mkv = source_path.lower().endswith(".cache.mkv")
    if is_cache_mkv:
        on_log("[auto-avs] cache.mkv detected — skip IVTC/DGI, plain LWLibav")
        lines = [
            f'LWLibavVideoSource("{source_path}")',
            'Prefetch(4)',
        ]
        try:
            with open(save_to, "w", encoding="cp1251") as f:
                f.write("\n".join(lines) + "\n")
        except OSError as exc:
            on_log(f"[auto-avs] save failed: {exc}")
            return None
        on_log(f"[auto-avs] wrote {os.path.basename(save_to)}")
        return save_to

    # ── DGI всегда первым — нужен и для cache build, и для прямого ────
    dgi = _find_dgi_for(source_path)
    if not dgi:
        dgi = generate_dgi(source_path,
                          on_log=on_log, on_progress=on_progress,
                          on_error=on_error)
    dll = _find_dgdecodenv_dll() if dgi else None

    is_ntsc_film = (info["fps_num"] == 30000 and info["fps_den"] == 1001) or \
                   (29.96 < fps < 29.98)

    if is_ntsc_film:
        # ── Путь через FFV1 cache (детерминированный random access) ────
        cache_mkv = os.path.splitext(source_path)[0] + ".cache.mkv"

        if not os.path.isfile(cache_mkv):
            target_w = (max(2, (w * target_h // h) & ~1)
                        if h > target_h else w)
            est_h = target_h if h > target_h else h
            est_size_gb = (info.get("frames", 0) * target_w * est_h * 1.5
                           // (1024**3))
            confirm_msg = (
                f"Источник: {os.path.basename(source_path)}\n"
                f"NTSC pulldown (29.97 fps) — нужен IVTC.\n\n"
                f"Чтобы кадры после TFM().TDecimate() были одинаковые "
                f"в просмотрщике и AvsPmod, нужно один раз построить "
                f"lossless FFV1 cache:\n\n"
                f"  → {os.path.basename(cache_mkv)}\n"
                f"  ≈ {est_size_gb} GB, {target_w}×{est_h} 23.976fps FFV1\n\n"
                f"После этого все плагины будут читать cache.mkv, "
                f"никакого IVTC на лету — кадры детерминированы.\n\n"
                f"Запустить build cache?"
            )
            if not on_confirm(confirm_msg):
                on_log("[auto-avs] cache build отменён")
                return None
            ok = build_ffv1_cache(
                source_path, cache_mkv, target_h=target_h,
                on_log=on_log, on_progress=on_progress,
            )
            if not ok:
                return None

        # auto.avs читает FFV1 cache — без TFM/TDecimate на лету.
        lines = [
            f'LWLibavVideoSource("{cache_mkv}")',
            'Prefetch(4)',
        ]
        on_log("[auto-avs] using FFV1 cache (deterministic random access)")

    else:
        # ── Обычный путь без IVTC ──────────────────────────────────────
        lines = []
        if dgi and dll:
            lines.append(f'LoadPlugin("{dll}")')
            lines.append('')
            lines.append(f'DGSource("{dgi}")')
            on_log(f"[auto-avs] DGSource ({os.path.basename(dgi)})")
        else:
            lines.append(f'LWLibavVideoSource("{source_path}")')
            on_log("[auto-avs] LWLibavVideoSource")

        if h > target_h:
            target_w = max(2, (w * target_h // h) & ~1)
            lines.append(f'Spline36Resize({target_w}, {target_h})')
            on_log(f"[auto-avs] Spline36Resize({target_w}, {target_h})")

        lines.append('Prefetch(4)')

    try:
        with open(save_to, "w", encoding="cp1251") as f:
            f.write("\n".join(lines) + "\n")
    except OSError as exc:
        on_log(f"[auto-avs] save failed: {exc}")
        return None

    on_log(f"[auto-avs] wrote {os.path.basename(save_to)}")
    return save_to


# ═══════════════════════════════════════════════════════════════════════════
#  AviSynth+ C API reader — random access через avisynth.dll напрямую.
#  Так делает AvsPmod. Никакого streaming/-trim/respawn'ов: GetFrame(N)
#  прямо возвращает кадр N. Гарантированно тот же кадр что в AvsPmod.
# ═══════════════════════════════════════════════════════════════════════════

import ctypes as _ct

_AVS_PLANAR_Y = 1 << 0
_AVS_PLANAR_U = 1 << 1
_AVS_PLANAR_V = 1 << 2

# AVS_Value union — для Windows x64 имеет размер 8 байт (самое большое поле)
class _AVSValueUnion(_ct.Union):
    _fields_ = [
        ("clip",        _ct.c_void_p),
        ("boolean",     _ct.c_byte),
        ("integer",     _ct.c_int),
        ("floating_pt", _ct.c_float),
        ("string",      _ct.c_char_p),
        ("array_p",     _ct.c_void_p),
    ]


class AVSValue(_ct.Structure):
    _fields_ = [
        ("type",       _ct.c_short),   # 'c'/'b'/'i'/'f'/'s'/'a'/'v'
        ("array_size", _ct.c_short),
        ("d",          _AVSValueUnion),
    ]


class AVSVideoInfo(_ct.Structure):
    _fields_ = [
        ("width",                    _ct.c_int),
        ("height",                   _ct.c_int),
        ("fps_numerator",            _ct.c_uint),
        ("fps_denominator",          _ct.c_uint),
        ("num_frames",               _ct.c_int),
        ("pixel_type",               _ct.c_int),
        ("audio_samples_per_second", _ct.c_int),
        ("sample_type",              _ct.c_int),
        ("num_audio_samples",        _ct.c_int64),
        ("nchannels",                _ct.c_int),
        ("image_type",               _ct.c_int),
    ]


class AvsCApiReader:
    """Backend через прямой AviSynth+ C API.

    Random access на любой кадр N — просто avs_get_frame(clip, N).
    Никаких трюков с trim, respawn, streaming.
    """

    _dll = None

    @classmethod
    def _load_dll(cls):
        if cls._dll is not None:
            return cls._dll
        last_err = None
        for path in [
            "avisynth",
            r"C:\Windows\System32\avisynth.dll",
            r"C:\Program Files\AviSynth+\avisynth.dll",
            r"C:\Program Files (x86)\AviSynth+\avisynth.dll",
        ]:
            try:
                # AviSynth+ C API — stdcall на Windows.
                cls._dll = _ct.WinDLL(path)
                break
            except OSError as e:
                last_err = e
        if cls._dll is None:
            raise RuntimeError(
                f"avisynth.dll не найден ({last_err}). "
                f"Установи AviSynth+ или положи avisynth.dll в System32.")
        cls._setup_signatures(cls._dll)
        return cls._dll

    @staticmethod
    def _setup_signatures(d):
        d.avs_create_script_environment.argtypes = [_ct.c_int]
        d.avs_create_script_environment.restype  = _ct.c_void_p

        d.avs_delete_script_environment.argtypes = [_ct.c_void_p]
        d.avs_delete_script_environment.restype  = None

        d.avs_invoke.argtypes = [_ct.c_void_p, _ct.c_char_p,
                                 AVSValue, _ct.POINTER(_ct.c_char_p)]
        d.avs_invoke.restype  = AVSValue

        d.avs_take_clip.argtypes = [AVSValue, _ct.c_void_p]
        d.avs_take_clip.restype  = _ct.c_void_p

        d.avs_release_clip.argtypes = [_ct.c_void_p]
        d.avs_release_clip.restype  = None

        d.avs_release_value.argtypes = [AVSValue]
        d.avs_release_value.restype  = None

        d.avs_get_video_info.argtypes = [_ct.c_void_p]
        d.avs_get_video_info.restype  = _ct.POINTER(AVSVideoInfo)

        d.avs_get_frame.argtypes = [_ct.c_void_p, _ct.c_int]
        d.avs_get_frame.restype  = _ct.c_void_p

        d.avs_release_video_frame.argtypes = [_ct.c_void_p]
        d.avs_release_video_frame.restype  = None

        d.avs_get_read_ptr_p.argtypes = [_ct.c_void_p, _ct.c_int]
        d.avs_get_read_ptr_p.restype  = _ct.c_void_p

        d.avs_get_pitch_p.argtypes = [_ct.c_void_p, _ct.c_int]
        d.avs_get_pitch_p.restype  = _ct.c_int

        d.avs_get_row_size_p.argtypes = [_ct.c_void_p, _ct.c_int]
        d.avs_get_row_size_p.restype  = _ct.c_int

        d.avs_get_height_p.argtypes = [_ct.c_void_p, _ct.c_int]
        d.avs_get_height_p.restype  = _ct.c_int

    def __init__(self, avs_path):
        if not os.path.isfile(avs_path):
            raise RuntimeError(f"AVS not found: {avs_path}")
        self.avs_path = os.path.abspath(avs_path)
        self.dll = self._load_dll()

        # Создаём AviSynth environment v6 (compatible с AviSynth+ 3.x)
        self.env = self.dll.avs_create_script_environment(6)
        if not self.env:
            raise RuntimeError("avs_create_script_environment failed")

        self.clip = None
        self.wrapper_path = self.avs_path + "._capi_wrapper.avs"

        # Wrapper: Import + ConvertToYV12. Без resize — используем native.
        # Если нужен preview-resize, добавим Spline36 после получения VI.
        wrapper_src = (
            f'Import("{self.avs_path.replace(chr(92), "/")}")\n'
            f'ConvertToYV12()\n'
        )
        with open(self.wrapper_path, "w", encoding="cp1251") as f:
            f.write(wrapper_src)

        # avs_invoke "Import" с одним строковым аргументом
        arg = AVSValue()
        arg.type = ord('s')
        arg.array_size = 1
        # Encode path в cp1251 (system ANSI на ru-Windows).
        # Сохраняем bytes в self чтобы GC не сожрал во время вызова.
        self._wrapper_bytes = self.wrapper_path.encode("cp1251")
        arg.d.string = self._wrapper_bytes

        result = self.dll.avs_invoke(self.env, b"Import", arg, None)

        try:
            if result.type != ord('c'):
                # type 'e' = error (string in d.string)
                err = "Import returned non-clip"
                if result.type == ord('s') and result.d.string:
                    try:
                        err = result.d.string.decode("cp1251", errors="replace")
                    except Exception:
                        pass
                raise RuntimeError(f"AVS Import failed: {err}")

            self.clip = self.dll.avs_take_clip(result, self.env)
        finally:
            self.dll.avs_release_value(result)

        if not self.clip:
            raise RuntimeError("avs_take_clip returned NULL")

        vi_ptr = self.dll.avs_get_video_info(self.clip)
        if not vi_ptr:
            raise RuntimeError("avs_get_video_info returned NULL")
        vi = vi_ptr.contents

        self.w_native = vi.width
        self.h_native = vi.height
        self.fps_frac = Fraction(vi.fps_numerator, vi.fps_denominator)
        self.fps = float(self.fps_frac)
        self.tb_frac = Fraction(self.fps_frac.denominator, self.fps_frac.numerator)
        self.tb = float(self.tb_frac)
        self.num_frames = vi.num_frames

        self.w = self.w_native
        self.h = self.h_native

        self._cache = FrameCache(maxsize=300)

    def get_frame(self, n):
        """Запрос кадра N → PIL.Image. Random access, мгновенный."""
        n = max(0, min(n, self.num_frames - 1))
        cached = self._cache.get(n)
        if cached is not None:
            return cached

        frame = self.dll.avs_get_frame(self.clip, n)
        if not frame:
            return None

        try:
            y_ptr   = self.dll.avs_get_read_ptr_p(frame, _AVS_PLANAR_Y)
            u_ptr   = self.dll.avs_get_read_ptr_p(frame, _AVS_PLANAR_U)
            v_ptr   = self.dll.avs_get_read_ptr_p(frame, _AVS_PLANAR_V)
            y_pitch = self.dll.avs_get_pitch_p(frame, _AVS_PLANAR_Y)
            u_pitch = self.dll.avs_get_pitch_p(frame, _AVS_PLANAR_U)
            v_pitch = self.dll.avs_get_pitch_p(frame, _AVS_PLANAR_V)
            y_h     = self.dll.avs_get_height_p(frame, _AVS_PLANAR_Y)
            u_h     = self.dll.avs_get_height_p(frame, _AVS_PLANAR_U)

            yw = self.w_native
            uw = self.w_native // 2

            # Read planes считая pitch (может содержать padding).
            # ctypes.string_at читает физическую память по адресу.
            y_buf = _ct.string_at(y_ptr, y_pitch * y_h)
            u_buf = _ct.string_at(u_ptr, u_pitch * u_h)
            v_buf = _ct.string_at(v_ptr, v_pitch * u_h)

            Y = np.frombuffer(y_buf, dtype=np.uint8).reshape(y_h, y_pitch)[:, :yw]
            U = np.frombuffer(u_buf, dtype=np.uint8).reshape(u_h, u_pitch)[:, :uw]
            V = np.frombuffer(v_buf, dtype=np.uint8).reshape(u_h, v_pitch)[:, :uw]

            # YV12 → RGB через BT.601 integer matrix
            Uf = U.repeat(2, axis=0).repeat(2, axis=1)
            Vf = V.repeat(2, axis=0).repeat(2, axis=1)
            Yi = Y.astype(np.int32)
            Ui = Uf.astype(np.int32) - 128
            Vi = Vf.astype(np.int32) - 128
            R = np.clip(Yi + ((359 * Vi) >> 8), 0, 255).astype(np.uint8)
            G = np.clip(Yi - ((88 * Ui + 183 * Vi) >> 8), 0, 255).astype(np.uint8)
            B = np.clip(Yi + ((454 * Ui) >> 8), 0, 255).astype(np.uint8)
            rgb = np.dstack([R, G, B])
            pil = Image.fromarray(rgb)
        finally:
            self.dll.avs_release_video_frame(frame)

        self._cache.put(n, pil)
        return pil

    def close(self):
        if getattr(self, 'clip', None):
            try: self.dll.avs_release_clip(self.clip)
            except Exception: pass
            self.clip = None
        if getattr(self, 'env', None):
            try: self.dll.avs_delete_script_environment(self.env)
            except Exception: pass
            self.env = None
        try:
            os.remove(self.wrapper_path)
        except OSError:
            pass


# ── Layout-independent clipboard shortcuts ─────────────────────────────────
# On Russian (or other non-Latin) keyboard layouts, Tkinter's <Control-c>
# binding doesn't fire because event.keysym becomes 'Cyrillic_es' instead
# of 'c'. event.keycode, however, is the physical key — same value on any
# layout. We bind by keycode so Ctrl+C / V / X / A work regardless of
# what layout is currently active.
#
# Windows VK codes for the relevant physical keys:
#   C = 67, V = 86, X = 88, A = 65, Z = 90
_CLIP_KEYCODES = {
    67: 'copy',
    86: 'paste',
    88: 'cut',
    65: 'select_all',
    90: 'undo',
}

def _make_readonly(text_widget):
    """Block keyboard input on a Text widget while keeping selection,
    scrolling, and clipboard copy fully functional. Needed instead of
    state=tk.DISABLED, which blocks copy too."""
    def block(event):
        # Allow modifier-only events and cursor/scroll keys
        if event.state & 0x0004:  # Control held — let bind_clipboard_keycode handle
            return None
        nav = ('Up', 'Down', 'Left', 'Right', 'Prior', 'Next',
               'Home', 'End', 'Shift_L', 'Shift_R',
               'Control_L', 'Control_R', 'Alt_L', 'Alt_R')
        if event.keysym in nav:
            return None
        return 'break'
    text_widget.bind('<KeyPress>', block, add='+')


def bind_clipboard_keycode(widget, *, allow_undo=False):
    """Make Ctrl+C / V / X / A work on a Text/Entry widget regardless of
    keyboard layout. Pass allow_undo=True for editable widgets where
    Ctrl+Z should undo (Text widgets need undo=True at construction)."""
    def on_key(event):
        if not (event.state & 0x0004):   # Control modifier
            return None
        action = _CLIP_KEYCODES.get(event.keycode)
        if action is None:
            return None
        try:
            if action == 'copy':
                widget.event_generate('<<Copy>>')
            elif action == 'paste':
                widget.event_generate('<<Paste>>')
            elif action == 'cut':
                widget.event_generate('<<Cut>>')
            elif action == 'select_all':
                if isinstance(widget, tk.Text) or isinstance(widget, scrolledtext.ScrolledText):
                    widget.tag_add('sel', '1.0', 'end-1c')
                else:
                    widget.select_range(0, 'end')
                    widget.icursor('end')
            elif action == 'undo' and allow_undo:
                widget.event_generate('<<Undo>>')
            else:
                return None
        except tk.TclError:
            return None
        return 'break'
    widget.bind('<KeyPress>', on_key, add='+')


def fit_image(img, max_w, max_h):
    w, h = img.size
    if w == 0 or h == 0:
        return img
    ratio = min(max_w / w, max_h / h)
    return img.resize((max(1, int(w * ratio)),
                        max(1, int(h * ratio))),
                       Image.LANCZOS)


def frame_diff(a, b):
    la = a.convert('L').resize((80, 60), Image.BILINEAR)
    lb = b.convert('L').resize((80, 60), Image.BILINEAR)
    stat = ImageStat.Stat(ImageChops.difference(la, lb))
    return stat.mean[0]


# ═══════════════════════════════════════════════════════════════════════════
#  Main application
# ═══════════════════════════════════════════════════════════════════════════

class SceneReviewer(tk.Tk):

    FRAME_W = 530
    FRAME_H = 400
    THUMB_W = 88
    THUMB_H = 66
    PATROL_N = 14

    def __init__(self):
        super().__init__()
        self.title("scenes_review — SCDetectEOD")
        self.geometry("1280x820")
        self.minsize(900, 600)

        self.video = None
        self.scenes = []
        self._avs_scenes = []
        self.scenes_path = ""
        self._video_path = ""
        self._source_path = ""               # path user opened (must be .avs)
        self.current_frame = 0
        self.modified = False
        self._undo_stack = []
        self._patrol_photos = []
        self._metrics_cache = {}
        # Refine-range markers (None = not set). Set with Ctrl+[/Ctrl+],
        # consumed by LocalAnalysisDialog (hotkey R).
        self._range_start = None
        self._range_end = None

        # Tuned parameters from DebugDatasheet Auto-tune. When set, the
        # Analyze dialogs (full / local) use these as initial values
        # instead of defaults. Cleared by clicking "Use defaults" in the
        # dialog or restarting the app. Format: dict matching DEFAULT_TUNE_PARAMS.
        self.tuned_params = None

        self._build_toolbar()
        self._build_main_area()
        self._build_controls()
        self._build_patrol_area()
        self._build_status_bar()
        self._bind_keys()

        if HAS_WINDND:
            windnd.hook_dropfiles(self, func=self._on_drop)

        for arg in sys.argv[1:]:
            self._auto_load(arg)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ═══════════════════════════════════════════════════════════════════════
    #  UI construction
    # ═══════════════════════════════════════════════════════════════════════

    def _build_toolbar(self):
        tb = ttk.Frame(self, padding=4)
        tb.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(tb, text="Open Video",  command=self._open_video_dlg).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Open Scenes", command=self._open_scenes_dlg).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Save  Ctrl+S", command=self.save_scenes).pack(side=tk.LEFT, padx=2)
        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(tb, text="Analyze…",
                    command=self._analyze_btn).pack(side=tk.LEFT, padx=2)
        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        # Refine range — set markers, then open local refine dialog
        ttk.Button(tb, text="[ Start  Ctrl+[",
                   command=self._set_range_start).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="] End  Ctrl+]",
                   command=self._set_range_end).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Refine…  R",
                   command=self._open_refine_dialog).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Debug…",
                   command=self._open_debug_datasheet).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Fade-scan…",
                   command=self._open_fade_scan).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Fade-audit…",
                   command=self._open_fade_audit).pack(side=tk.LEFT, padx=2)
        self._lbl_range = ttk.Label(tb, text="range: —",
                                     foreground="gray", font=("Consolas", 9))
        self._lbl_range.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(tb, text="Undo  Ctrl+Z", command=self._undo).pack(side=tk.LEFT, padx=2)
        ttk.Separator(tb, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(tb, text="Export CSV", command=self._export_csv).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Recompute", command=self._recompute_all).pack(side=tk.LEFT, padx=2)
        self._lbl_file = ttk.Label(tb, text="  Drop video + scenes.txt here", foreground="gray")
        self._lbl_file.pack(side=tk.LEFT, padx=12)

    def _build_main_area(self):
        body = ttk.Frame(self)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4, pady=2)

        left = ttk.Frame(body, width=130)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 4))
        left.pack_propagate(False)

        ttk.Label(left, text="Scenes", font=("", 10, "bold")).pack(anchor=tk.W)
        list_fr = ttk.Frame(left)
        list_fr.pack(fill=tk.BOTH, expand=True)

        self._scene_lb = tk.Listbox(list_fr, width=10, font=("Consolas", 10),
                                     selectmode=tk.SINGLE, activestyle='none')
        sb = ttk.Scrollbar(list_fr, orient=tk.VERTICAL,
                           command=self._scene_lb.yview)
        self._scene_lb.config(yscrollcommand=sb.set)
        self._scene_lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._scene_lb.bind("<<ListboxSelect>>", self._on_scene_select)
        # Wheel on listbox navigates scenes (down = next, up = prev).
        # Overrides default scroll-the-list behavior — use the scrollbar
        # for scrolling the list itself.
        self._scene_lb.bind("<MouseWheel>",
            lambda e: (self.prev_scene() if e.delta > 0 else self.next_scene(),
                       "break")[-1])
        self._scene_lb.bind("<Button-4>", lambda e: (self.prev_scene(), "break")[-1])
        self._scene_lb.bind("<Button-5>", lambda e: (self.next_scene(), "break")[-1])

        self._lbl_total = ttk.Label(left, text="Total: 0")
        self._lbl_total.pack(anchor=tk.W, pady=(4, 0))

        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        frames_row = ttk.Frame(right)
        frames_row.pack(fill=tk.BOTH, expand=True)

        col_a = ttk.LabelFrame(frames_row, text=" before ")
        col_a.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))
        self._img_before = ttk.Label(col_a, anchor=tk.CENTER)
        self._img_before.pack(fill=tk.BOTH, expand=True)

        col_b = ttk.LabelFrame(frames_row, text=" current ")
        col_b.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(2, 0))
        self._img_current = ttk.Label(col_b, anchor=tk.CENTER)
        self._img_current.pack(fill=tk.BOTH, expand=True)

        self._right = right

    def _build_controls(self):
        ctl = ttk.Frame(self._right, padding=(0, 6))
        ctl.pack(fill=tk.X)

        self._lbl_info = ttk.Label(ctl, text="Frame: —", font=("Consolas", 11))
        self._lbl_info.pack(anchor=tk.W)
        self._lbl_metrics = ttk.Label(ctl, text="", font=("Consolas", 9), foreground="#555555")
        self._lbl_metrics.pack(anchor=tk.W)
        self._lbl_metrics2 = ttk.Label(ctl, text="", font=("Consolas", 9), foreground="#555555")
        self._lbl_metrics2.pack(anchor=tk.W)

        row = ttk.Frame(ctl)
        row.pack(fill=tk.X, pady=4)
        ttk.Button(row, text="◄◄",  width=3, command=lambda: self._step(-100)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row, text="◄25", width=4, command=lambda: self._step(-25)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row, text="◄10", width=4, command=lambda: self._step(-10)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row, text="◄",   width=3, command=lambda: self._step(-1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row, text="►",   width=3, command=lambda: self._step(1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row, text="►10", width=4, command=lambda: self._step(10)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row, text="►25", width=4, command=lambda: self._step(25)).pack(side=tk.LEFT, padx=1)
        ttk.Button(row, text="►►",  width=3, command=lambda: self._step(100)).pack(side=tk.LEFT, padx=1)

        ttk.Separator(row, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Label(row, text="Frame:").pack(side=tk.LEFT, padx=(0, 2))
        self._entry_frame = ttk.Entry(row, width=8, font=("Consolas", 10))
        self._entry_frame.pack(side=tk.LEFT)
        self._entry_frame.bind("<Return>", self._on_go_entry)
        bind_clipboard_keycode(self._entry_frame)
        ttk.Button(row, text="Go", width=3, command=self._on_go_entry).pack(side=tk.LEFT, padx=2)

        row2 = ttk.Frame(ctl)
        row2.pack(fill=tk.X, pady=2)
        ttk.Button(row2, text="Delete  Del",     command=self.delete_scene).pack(side=tk.LEFT, padx=2)
        ttk.Button(row2, text="Add Here  A",     command=self.add_scene).pack(side=tk.LEFT, padx=2)
        ttk.Button(row2, text="Patrol ►  P",     command=self.patrol).pack(side=tk.LEFT, padx=2)
        ttk.Button(row2, text="Patrol ◄",        command=lambda: self.patrol(backward=True)).pack(side=tk.LEFT, padx=2)

    def _build_patrol_area(self):
        self._patrol_frame = ttk.LabelFrame(self._right, text="  patrol  ")
        self._patrol_inner = ttk.Frame(self._patrol_frame)
        self._patrol_inner.pack(fill=tk.X, padx=4, pady=4)
        self._lbl_patrol = ttk.Label(self._patrol_frame, text="")
        self._lbl_patrol.pack(anchor=tk.W, padx=4)

    def _build_status_bar(self):
        sb = ttk.Frame(self, padding=(6, 2))
        sb.pack(side=tk.BOTTOM, fill=tk.X)
        self._lbl_status = ttk.Label(sb, text="Ready", foreground="gray")
        self._lbl_status.pack(side=tk.LEFT)
        self._lbl_mod = ttk.Label(sb, text="", foreground="red")
        self._lbl_mod.pack(side=tk.RIGHT)

    def _bind_keys(self):
        self.bind("<Left>",         lambda e: self._step(-1))
        self.bind("<Right>",        lambda e: self._step(1))
        self.bind("<Shift-Left>",   lambda e: self._step(-10))
        self.bind("<Shift-Right>",  lambda e: self._step(10))
        self.bind("<Control-Left>", lambda e: self._step(-100))
        self.bind("<Control-Right>",lambda e: self._step(100))
        self.bind("<Prior>",        lambda e: self.prev_scene())
        self.bind("<Next>",         lambda e: self.next_scene())
        self.bind("<Up>",           lambda e: (self._step(-25),  "break")[-1])
        self.bind("<Down>",         lambda e: (self._step(25),   "break")[-1])
        self.bind("<Home>",         lambda e: self.goto_scene(0))
        self.bind("<End>",          lambda e: self.goto_scene(-1))
        self.bind("<Delete>",       lambda e: self.delete_scene())
        self.bind("<Insert>",       lambda e: self.add_scene())
        self.bind("<space>",        lambda e: self.next_scene())
        self.bind("<Escape>",       lambda e: self._hide_patrol())
        self.bind("a",              lambda e: self.add_scene())
        self.bind("p",              lambda e: self.patrol())
        self.bind("g",              lambda e: self._go_dialog())
        self.bind("<Control-s>",    lambda e: self.save_scenes())
        self.bind("<Control-z>",    lambda e: self._undo())
        # Refine-range markers — Ctrl+[ / Ctrl+] = mark start/end at current frame.
        # Bound on keycode (VK 219 = '[', VK 221 = ']') so layout-independent.
        self.bind("<Control-bracketleft>",  lambda e: self._set_range_start())
        self.bind("<Control-bracketright>", lambda e: self._set_range_end())
        self.bind("<KeyPress>", self._range_key_handler, add="+")
        self.bind("r",          lambda e: self._open_refine_dialog())
        self.bind("R",          lambda e: self._open_refine_dialog())

    # ═══════════════════════════════════════════════════════════════════════
    #  File I/O
    # ═══════════════════════════════════════════════════════════════════════

    def _auto_load(self, path):
        path = os.path.normpath(path)
        ext = os.path.splitext(path)[1].lower()
        if ext == '.txt':
            self.load_scenes(path)
        elif ext in VIDEO_EXTS:
            self.load_video(path)
        else:
            messagebox.showerror(
                "Unsupported file",
                f"Не могу открыть: {os.path.basename(path)}\n\n"
                f"Принимаются: видео ({', '.join(sorted(VIDEO_EXTS))}) "
                f"или scenes.txt")

    def _on_drop(self, raw):
        cp = ctypes.windll.kernel32.GetACP() if HAS_WINDND else 65001
        for f in raw:
            try:
                if isinstance(f, bytes):
                    f = f.decode(f'cp{cp}', errors='replace')
                self._auto_load(f.strip())
            except Exception as exc:
                messagebox.showerror("Drop error", str(exc))

    def _open_video_dlg(self):
        p = filedialog.askopenfilename(
            title="Open video",
            filetypes=[("Video", "*.avs *.mkv *.avi *.mp4 *.mpg *.vob *.ts *.m2ts *.mov *.wmv"),
                       ("All", "*.*")])
        if p:
            self.load_video(p)

    def _open_scenes_dlg(self):
        p = filedialog.askopenfilename(
            title="Open scenes.txt",
            filetypes=[("Text", "*.txt"), ("All", "*.*")])
        if p:
            self.load_scenes(p)

    def load_video(self, path):
        """Open .avs through avs2pipemod.

        Drop .avs           → opens that .avs directly.
        Drop source (mkv/...): сначала ищет существующий .avs РЯДОМ
            (scuts.avs / <base>.avs / <base>.auto.avs). Если есть —
            использует его (важно: scenes.txt привязан к конкретному .avs,
            и существующий .avs скорее всего тот, по которому scenes.txt
            и был сделан → нумерация совпадает). Если нет — генерирует
            <base>.auto.avs (DGSource или LWLibav + IVTC если NTSC + resize).
        """
        if self.video:
            self.video.close()
            self.video = None

        self._source_path = path
        is_avs = path.lower().endswith(".avs")

        if not is_avs:
            # 1) Сначала — существующий .avs рядом (защита от рассинхрона).
            existing = find_existing_avs(path)
            if existing:
                self._status(f"using existing .avs: {os.path.basename(existing)}")
                path = existing
                is_avs = True
            else:
                # 2) Нет — генерируем .auto.avs.
                if not HAS_AVS2PIPE:
                    messagebox.showerror(
                        "avs2pipemod not found",
                        "Не найден avs2pipemod — нужен для просмотра .avs.")
                    return
                def _log(s):
                    self._status(s); self.update_idletasks()
                def _prog(v):
                    self._status(f"progress: {v}%"); self.update_idletasks()
                def _confirm(msg):
                    return messagebox.askyesno("Build FFV1 cache?", msg)
                def _err(title, msg):
                    messagebox.showwarning(title, msg)
                generated = auto_generate_avs(
                    path, on_log=_log, on_progress=_prog,
                    on_confirm=_confirm, on_error=_err)
                if not generated:
                    return
                path = generated
                is_avs = True

        try:
            self.video = AvsCApiReader(path)
        except Exception as exc:
            messagebox.showerror("AVS read error", str(exc))
            self.video = None
            return

        self._lbl_file.config(
            text=f"{os.path.basename(path)}  "
                 f"({self.video.w}×{self.video.h}  {self.video.fps:.3f} fps  "
                 f"{self.video.num_frames} fr)",
            foreground="black")
        self._video_path = path
        # Полный путь в title bar — чтобы было однозначно видно ЧТО открыто.
        self.title(f"scenes_review — {path}")
        self._status(f"Loaded {path}")

        # scenes.txt — рядом с .avs по конвенции SCDetectEOD: <script>.scenes.txt
        candidates = self._scenes_txt_candidates(path)
        existing_scenes = next((p for p in candidates if os.path.isfile(p)), None)
        if existing_scenes:
            self.load_scenes(existing_scenes)
        elif HAS_AVS2PIPE and not self.scenes:
            ans = messagebox.askyesno(
                "No scenes.txt found",
                f"No scenes.txt found next to:\n{os.path.basename(path)}\n\n"
                f"Run SCDetectEOD analysis pass now?")
            if ans:
                self.run_analysis(path)
                return

        if self.scenes and self.current_frame == 0:
            self.current_frame = self.scenes[0]
        self._show()

    def _project_dir(self, video_path):
        """Folder for sidecar files (scenes.txt) — рядом с .avs."""
        return os.path.dirname(os.path.abspath(video_path))

    def _scenes_txt_candidates(self, video_path):
        """Common naming patterns for scenes.txt next to a video.
        Searches both real project dir (preferred) and the video's own dir."""
        d_proj = self._project_dir(video_path)
        d_vid  = os.path.dirname(os.path.abspath(video_path))
        base   = os.path.splitext(os.path.basename(video_path))[0]
        candidates = [
            os.path.join(d_proj, 'scuts.avs.scenes.txt'),
            os.path.join(d_proj, base + '.scenes.txt'),
        ]
        if os.path.normcase(d_vid) != os.path.normcase(d_proj):
            candidates += [
                os.path.join(d_vid, 'scuts.avs.scenes.txt'),
                video_path + '.scenes.txt',
                os.path.splitext(video_path)[0] + '.scenes.txt',
            ]
        return candidates

    # ═══════════════════════════════════════════════════════════════════════
    #  Analysis pass (avs2pipemod -benchmark)
    # ═══════════════════════════════════════════════════════════════════════

    def run_analysis(self, video_path):
        """Open analysis dialog: edit AVS script, run avs2pipemod, load result."""
        if not HAS_AVS2PIPE:
            messagebox.showerror("avs2pipemod not found",
                "Install avs2pipemod (set AVS2PIPEMOD env var or "
                "place at C:\\avs2\\avs2pipemod64.exe)")
            return

        # Use real project dir, not video dir — for AVFS mounts this avoids
        # writing into C:\\Volumes\\ which gets wiped on unmount.
        d = self._project_dir(video_path)
        avs_path     = os.path.join(d, 'scuts.avs')
        scenes_path  = avs_path + '.scenes.txt'

        # If old result exists, give option to reuse
        if os.path.isfile(scenes_path):
            ans = messagebox.askyesnocancel(
                "Existing scenes.txt",
                f"{scenes_path}\n\n"
                f"Yes  — reuse (just load it)\n"
                f"No   — re-analyze (old file archived as .bakN)\n"
                f"Cancel — abort")
            if ans is None:
                return
            if ans:
                self.load_scenes(scenes_path)
                return
            # Archive instead of deleting — operator may want to compare
            # runs (e.g. after Auto-tune'ing parameters).
            n = 1
            while os.path.exists(f"{scenes_path}.bak{n}"):
                n += 1
            try:
                os.rename(scenes_path, f"{scenes_path}.bak{n}")
            except OSError:
                try:
                    os.unlink(scenes_path)
                except OSError:
                    pass

        AnalysisDialog(self, video_path, avs_path, scenes_path)

    # ═══════════════════════════════════════════════════════════════════════
    #  Scenes I/O
    # ═══════════════════════════════════════════════════════════════════════

    def load_scenes(self, path):
        try:
            entries = []
            plugin_metrics = {}
            with open(path, 'r', encoding='utf-8-sig') as fh:
                for raw in fh:
                    parsed = parse_scene_line(raw)
                    if parsed is None:
                        continue
                    n, m = parsed
                    entries.append(n)
                    if m:
                        # Mark metrics as plugin-source (vs PIL-recomputed).
                        # _show() будет показывать их as-is, без подмены PIL-числами.
                        m = dict(m)
                        m['_source'] = 'plugin'
                        plugin_metrics[n] = m
            entries.sort()
        except Exception as exc:
            messagebox.showerror("Scenes error", str(exc))
            return
        self._avs_scenes = entries
        self.scenes = list(entries)
        self.scenes_path = path
        self.modified = False
        self._undo_stack.clear()
        self._metrics_cache.clear()
        self._metrics_cache.update(plugin_metrics)
        self._refresh_scene_list()
        self._status(f"Loaded {len(entries)} scenes from {path}"
                     f" ({len(plugin_metrics)} with plugin metrics)")
        if entries:
            self.current_frame = self.scenes[0]
        self._show()

    def save_scenes(self, event=None):
        if not self.scenes_path:
            p = filedialog.asksaveasfilename(
                title="Save scenes.txt", defaultextension=".txt",
                filetypes=[("Text", "*.txt")])
            if not p:
                return
            self.scenes_path = p

        try:
            with open(self.scenes_path, 'w', encoding='utf-8') as fh:
                for n in self.scenes:
                    m = self._metrics_cache.get(n)
                    if m:
                        # Optional metrics — пишем только если присутствуют
                        # (SCDetectEOD v2 не пишет varY/edge/ncc, v1 писал).
                        parts = [f"dHistY={m.get('dHistY','-')}",
                                 f"dHistUV={m.get('dHistUV','-')}",
                                 f"dMeanY={m.get('dMeanY','-')}",
                                 f"meanY={m.get('meanY','-')}"]
                        for k in ('varY', 'edge', 'ssim', 'ncc', 't_ratio'):
                            if m.get(k) is not None:
                                parts.append(f"{k}={m[k]}")
                        fh.write(f"{n}  # " + " ".join(parts) + "\n")
                    else:
                        fh.write(f"{n}\n")
        except Exception as exc:
            messagebox.showerror("Save error", str(exc))
            return
        self._avs_scenes = list(self.scenes)
        self.modified = False
        self._lbl_mod.config(text="")
        self._status(f"Saved {len(self.scenes)} scenes to {self.scenes_path}")

    def _export_csv(self):
        if not self.video:
            self._status("Load video first to compute metrics")
            return
        p = filedialog.asksaveasfilename(
            title="Export CSV", defaultextension=".csv",
            filetypes=[("CSV", "*.csv")])
        if not p:
            return
        self._status("Computing metrics for all scenes…")
        self.update_idletasks()
        try:
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write("frame,dHistY,dHistUV,dMeanY,meanY,meanY_prev,"
                         "varY,varY_prev,edge,ssim,ncc,t_ratio\n")
                cols = ('dHistY', 'dHistUV', 'dMeanY', 'meanY',
                        'meanY_prev', 'varY', 'varY_prev', 'edge',
                        'ssim', 'ncc', 't_ratio')
                for n in self.scenes:
                    m = self._compute_metrics(n)
                    if m:
                        # Missing keys → empty cell в CSV (v2 не пишет varY/edge/ncc)
                        vals = [str(m.get(k, '')) for k in cols]
                        fh.write(f"{n}," + ",".join(vals) + "\n")
                    else:
                        fh.write(f"{n}," + ","*(len(cols)-1) + "\n")
        except Exception as exc:
            messagebox.showerror("Export error", str(exc))
            return
        self._status(f"Exported {len(self.scenes)} scenes to {p}")

    def _recompute_all(self):
        if not self.video:
            self._status("Load video first")
            return
        if not self.scenes:
            self._status("Load scenes.txt first")
            return
        total = len(self.scenes)
        self._metrics_cache.clear()
        for i, n in enumerate(self.scenes):
            self._compute_metrics(n)
            if (i + 1) % 10 == 0 or i == total - 1:
                self._status(f"Recomputing {i+1}/{total}…")
                self.update_idletasks()
        self.save_scenes()
        self._status(f"Recomputed {total} scenes, saved to {self.scenes_path}")

    def _open_debug_datasheet(self):
        if not self.video:
            self._status("Load video first")
            return
        s, e = self._range_start, self._range_end
        if s is None or e is None:
            messagebox.showinfo("Debug range",
                "Set range first:\n"
                "  Ctrl+[  at start frame\n"
                "  Ctrl+]  at end frame\n"
                "  Debug…  open datasheet for the range")
            return
        if s >= e:
            messagebox.showerror("Debug range",
                f"Invalid range: {s}–{e}")
            return
        if e - s > 2000:
            if not messagebox.askyesno(
                "Large range",
                f"{e - s} frames is a lot. Continue?"):
                return
        DebugDatasheet(self, s, e)

    # ═══════════════════════════════════════════════════════════════════════
    #  Frame metrics
    # ═══════════════════════════════════════════════════════════════════════

    def _compute_metrics(self, n):
        if n in self._metrics_cache:
            return self._metrics_cache[n]
        if not self.video or n <= 0:
            return None

        img_cur  = self.video.get_frame(n)
        img_prev = self.video.get_frame(n - 1)
        if not img_cur or not img_prev:
            return None

        DS = (160, 120)
        small_cur  = img_cur.convert('L').resize(DS, Image.BILINEAR)
        small_prev = img_prev.convert('L').resize(DS, Image.BILINEAR)
        gray_cur  = img_cur.convert('L')
        gray_prev = img_prev.convert('L')

        # Histogram metrics
        h_cur  = gray_cur.histogram()
        h_prev = gray_prev.histogram()
        total  = gray_cur.size[0] * gray_cur.size[1]
        dHistY = sum(abs(a - b) for a, b in zip(h_cur, h_prev)) * 1000 // max(total, 1)

        stat_cur  = ImageStat.Stat(gray_cur)
        stat_prev = ImageStat.Stat(gray_prev)
        meanY      = int(stat_cur.mean[0])
        meanY_prev = int(stat_prev.mean[0])
        dMeanY     = abs(meanY - meanY_prev)
        varY       = int(stat_cur.stddev[0])
        varY_prev  = int(stat_prev.stddev[0])

        # UV histogram
        ycbcr_cur  = img_cur.convert('YCbCr')
        ycbcr_prev = img_prev.convert('YCbCr')
        cw, ch = gray_cur.size[0] // 2, gray_cur.size[1] // 2
        cb_cur  = ycbcr_cur.split()[1].resize((cw, ch), Image.BILINEAR)
        cr_cur  = ycbcr_cur.split()[2].resize((cw, ch), Image.BILINEAR)
        cb_prev = ycbcr_prev.split()[1].resize((cw, ch), Image.BILINEAR)
        cr_prev = ycbcr_prev.split()[2].resize((cw, ch), Image.BILINEAR)
        huv_cur  = [0] * 256
        huv_prev = [0] * 256
        cb_cur_d, cr_cur_d   = cb_cur.tobytes(), cr_cur.tobytes()
        cb_prev_d, cr_prev_d = cb_prev.tobytes(), cr_prev.tobytes()
        for i in range(len(cb_cur_d)):
            huv_cur[(cb_cur_d[i] >> 4) * 16 + (cr_cur_d[i] >> 4)] += 1
            huv_prev[(cb_prev_d[i] >> 4) * 16 + (cr_prev_d[i] >> 4)] += 1
        uv_total = cw * ch
        dHistUV = sum(abs(a - b) for a, b in zip(huv_cur, huv_prev)) * 1000 // max(uv_total, 1)

        # Edge energy
        small_e = gray_cur.resize((320, 240), Image.BILINEAR)
        sx = small_e.filter(ImageFilter.Kernel((3, 3), [-1,0,1,-2,0,2,-1,0,1], scale=1, offset=128))
        sy = small_e.filter(ImageFilter.Kernel((3, 3), [-1,-2,-1,0,0,0,1,2,1], scale=1, offset=128))
        edge_stat = ImageStat.Stat(ImageChops.add(
            ImageChops.difference(sx, Image.new('L', sx.size, 128)),
            ImageChops.difference(sy, Image.new('L', sy.size, 128))))
        edge_energy = int(edge_stat.mean[0])

        # SSIM
        a = np.frombuffer(small_cur.tobytes(),  dtype=np.uint8).astype(np.float64)
        b = np.frombuffer(small_prev.tobytes(), dtype=np.uint8).astype(np.float64)
        mu_a, mu_b = a.mean(), b.mean()
        var_a, var_b = a.var(), b.var()
        cov_ab = ((a - mu_a) * (b - mu_b)).mean()
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        ssim_val = ((2*mu_a*mu_b + C1) * (2*cov_ab + C2)) / \
                   ((mu_a**2 + mu_b**2 + C1) * (var_a + var_b + C2))
        ssim = int(ssim_val * 1000)

        # NCC
        a0 = a - mu_a
        b0 = b - mu_b
        denom = np.sqrt((a0**2).sum() * (b0**2).sum())
        ncc = int(((a0 * b0).sum() / denom if denom > 0 else 0.0) * 1000)

        # Temporal ratio
        mae_cur = np.abs(a - b).mean()
        t_ratio = 0.0
        img_prev2 = self.video.get_frame(n - 2) if n >= 2 else None
        if img_prev2:
            small_prev2 = img_prev2.convert('L').resize(DS, Image.BILINEAR)
            c = np.frombuffer(small_prev2.tobytes(), dtype=np.uint8).astype(np.float64)
            mae_prev = np.abs(b - c).mean()
            t_ratio = mae_cur / mae_prev if mae_prev > 0.5 else mae_cur
        t_ratio_i = int(t_ratio * 100)

        m = {'dHistY': dHistY, 'dHistUV': dHistUV, 'dMeanY': dMeanY,
             'meanY': meanY, 'meanY_prev': meanY_prev,
             'varY': varY, 'varY_prev': varY_prev,
             'edge': edge_energy,
             'ssim': ssim, 'ncc': ncc, 't_ratio': t_ratio_i}

        if len(self._metrics_cache) > 2000:
            self._metrics_cache.clear()
        self._metrics_cache[n] = m
        return m

    # ═══════════════════════════════════════════════════════════════════════
    #  Frame display
    # ═══════════════════════════════════════════════════════════════════════

    def _show(self):
        n = self.current_frame

        idx_str = ""
        if self.scenes:
            pos = bisect.bisect_left(self.scenes, n)
            if pos < len(self.scenes) and self.scenes[pos] == n:
                idx_str = f"  ●  scene {pos + 1}/{len(self.scenes)}"
            else:
                idx_str = f"  ○  between scenes"
        avs_str = ""
        self._lbl_info.config(text=f"Frame: {n}{avs_str}{idx_str}")

        self._entry_frame.delete(0, tk.END)
        self._entry_frame.insert(0, str(n))
        self._sync_listbox(n)
        self._lbl_mod.config(text="● modified" if self.modified else "")

        if not self.video:
            self._img_before.config(image='', text="drop video file")
            self._img_current.config(image='', text="drop video file")
            self._lbl_metrics.config(text="")
            self._lbl_metrics2.config(text="")
            return

        self.update_idletasks()
        avail_w = max(200, self._img_current.winfo_width())
        avail_h = max(150, self._img_current.winfo_height())
        fw = min(self.FRAME_W, avail_w - 10)
        fh = min(self.FRAME_H, avail_h - 10)

        img_cur = self.video.get_frame(n)
        if img_cur:
            tk_cur = ImageTk.PhotoImage(fit_image(img_cur, fw, fh))
            self._img_current.config(image=tk_cur, text='')
            self._img_current._photo = tk_cur

        img_prev = self.video.get_frame(n - 1) if n > 0 else img_cur
        if img_prev:
            tk_prev = ImageTk.PhotoImage(fit_image(img_prev, fw, fh))
            self._img_before.config(image=tk_prev, text='')
            self._img_before._photo = tk_prev

        # Metrics. v2 plugin пишет 6 ключей: ssim, t_ratio, dHistY, dHistUV,
        # dMeanY, meanY. v1 писал также varY, edge, ncc.
        # Просмотрщик может пересчитать метрики PIL'ом (для recompute / для
        # сцен которые загружены без метрик). Источник помечаем тегом, чтобы
        # оператор не путал плагинные числа с PIL-пересчётом.
        m = self._compute_metrics(n)
        if m:
            src = m.get('_source', 'PIL')
            tag = "[plugin]" if src == 'plugin' else "[PIL recomputed]"
            def _opt(key):
                v = m.get(key)
                return f"{key}={v}  " if v is not None else ""
            self._lbl_metrics.config(
                text=(f"{tag}  "
                      f"dHistY={m.get('dHistY','-')}  "
                      f"dHistUV={m.get('dHistUV','-')}  "
                      f"dMeanY={m.get('dMeanY','-')}  "
                      f"meanY={m.get('meanY','-')}  "
                      + _opt('varY') + _opt('edge')).rstrip())
            self._lbl_metrics2.config(
                text=(f"SSIM={m.get('ssim','-')}  "
                      + _opt('ncc')
                      + f"t_ratio={m.get('t_ratio','-')}").rstrip())
        else:
            self._lbl_metrics.config(text="")
            self._lbl_metrics2.config(text="")

    def _sync_listbox(self, n):
        self._scene_lb.selection_clear(0, tk.END)
        if not self.scenes:
            return
        pos = bisect.bisect_left(self.scenes, n)
        if pos < len(self.scenes) and self.scenes[pos] == n:
            idx = pos
        elif pos > 0:
            idx = pos - 1
        else:
            idx = 0
        self._scene_lb.selection_set(idx)
        self._scene_lb.see(idx)

    def _refresh_scene_list(self):
        self._scene_lb.delete(0, tk.END)
        for s in self.scenes:
            self._scene_lb.insert(tk.END, str(s))
        self._lbl_total.config(text=f"Total: {len(self.scenes)}")

    # ═══════════════════════════════════════════════════════════════════════
    #  Navigation
    # ═══════════════════════════════════════════════════════════════════════

    def _step(self, delta):
        self.current_frame = max(0, self.current_frame + delta)
        self._show()

    def go_to_frame(self, n):
        self.current_frame = max(0, n)
        self._show()

    def next_scene(self, event=None):
        if not self.scenes:
            return
        pos = bisect.bisect_right(self.scenes, self.current_frame)
        if pos < len(self.scenes):
            self.current_frame = self.scenes[pos]
            self._show()

    def prev_scene(self, event=None):
        if not self.scenes:
            return
        pos = bisect.bisect_left(self.scenes, self.current_frame) - 1
        if pos >= 0:
            self.current_frame = self.scenes[pos]
            self._show()

    def goto_scene(self, idx):
        if not self.scenes:
            return
        self.current_frame = self.scenes[idx]
        self._show()

    def _on_scene_select(self, event):
        sel = self._scene_lb.curselection()
        if sel and sel[0] < len(self.scenes):
            self.current_frame = self.scenes[sel[0]]
            self._show()

    def _on_go_entry(self, event=None):
        txt = self._entry_frame.get().strip()
        if txt.isdigit():
            self.go_to_frame(int(txt))

    def _go_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title("Go to frame")
        dlg.geometry("250x80")
        dlg.transient(self)
        dlg.grab_set()
        ttk.Label(dlg, text="Frame number:").pack(pady=(10, 2))
        entry = ttk.Entry(dlg, width=12, font=("Consolas", 11))
        entry.pack()
        entry.focus_set()
        bind_clipboard_keycode(entry)
        def go(e=None):
            txt = entry.get().strip()
            if txt.isdigit():
                self.go_to_frame(int(txt))
            dlg.destroy()
        entry.bind("<Return>", go)
        entry.bind("<Escape>", lambda e: dlg.destroy())

    # ═══════════════════════════════════════════════════════════════════════
    #  Scene editing
    # ═══════════════════════════════════════════════════════════════════════

    def _push_undo(self):
        self._undo_stack.append(list(self.scenes))
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)

    def _undo(self, event=None):
        if not self._undo_stack:
            self._status("Nothing to undo")
            return
        self.scenes = self._undo_stack.pop()
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status("Undone")

    def delete_scene(self, event=None):
        n = self.current_frame
        if n not in self.scenes:
            self._status(f"Frame {n} is not a scene marker")
            return
        self._push_undo()
        self.scenes.remove(n)
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status(f"Deleted marker at {n}")

    def add_scene(self, event=None):
        n = self.current_frame
        if n in self.scenes:
            self._status(f"Frame {n} is already a marker")
            return
        self._push_undo()
        bisect.insort(self.scenes, n)
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status(f"Added marker at {n}")

    # ── Refine-range integration ────────────────────────────────────────────

    def _range_key_handler(self, event):
        # Layout-independent Ctrl+[ / Ctrl+]
        # On Russian layout keysym becomes 'Cyrillic_kha'/'Cyrillic_hard_sign'.
        # VK 219 = '[', VK 221 = ']'
        if not (event.state & 0x4):
            return
        if event.keycode == 219:
            self._set_range_start()
            return "break"
        if event.keycode == 221:
            self._set_range_end()
            return "break"

    def _set_range_start(self):
        self._range_start = self.current_frame
        if self._range_end is not None and self._range_end < self._range_start:
            self._range_end = None
        self._update_range_status()

    def _set_range_end(self):
        self._range_end = self.current_frame
        if self._range_start is not None and self._range_start > self._range_end:
            self._range_start = None
        self._update_range_status()

    def _update_range_status(self):
        s, e = self._range_start, self._range_end
        if s is None and e is None:
            self._lbl_range.config(text="range: —", foreground="gray")
            self._status("Range cleared")
        elif s is None:
            self._lbl_range.config(text=f"range: ?–{e}", foreground="orange")
            self._status(f"Range end: {e}  (Ctrl+[ to set start, R to refine)")
        elif e is None:
            self._lbl_range.config(text=f"range: {s}–?", foreground="orange")
            self._status(f"Range start: {s}  (Ctrl+] to set end, R to refine)")
        else:
            self._lbl_range.config(
                text=f"range: {s}–{e}  ({e-s+1} fr)",
                foreground="darkgreen")
            self._status(f"Range: {s}–{e} ({e-s+1} frames)  press R to refine")

    def _open_refine_dialog(self):
        if not self.video:
            self._status("Load video first")
            return
        if not HAS_AVS2PIPE:
            messagebox.showerror("avs2pipemod not found",
                "Install avs2pipemod (set AVS2PIPEMOD env var or "
                "place at C:\\avs2\\avs2pipemod64.exe)")
            return
        s, e = self._range_start, self._range_end
        if s is None or e is None:
            messagebox.showinfo("Refine range",
                "Set range first:\n"
                "  Ctrl+[  at start frame\n"
                "  Ctrl+]  at end frame\n"
                "  R       open this dialog")
            return
        if s >= e:
            messagebox.showerror("Refine range",
                f"Invalid range: {s}–{e}")
            return
        # Pull existing scenes inside [s, e] for the dialog.
        existing = [n for n in self.scenes if s <= n <= e]
        existing_metrics = {n: self._metrics_cache.get(n) for n in existing}
        LocalAnalysisDialog(
            self, self._video_path, s, e, existing, existing_metrics
        )

    def apply_refine_result(self, range_start, range_end, accepted_candidates):
        """Called by LocalAnalysisDialog on Apply.
        Replaces all scenes in [range_start, range_end] with accepted_candidates.
        accepted_candidates: list of (frame_n, metrics_dict).
        """
        self._push_undo()
        # Drop everything in range
        kept = [n for n in self.scenes if not (range_start <= n <= range_end)]
        # Add accepted
        for n, _m in accepted_candidates:
            bisect.insort(kept, n)
        self.scenes = kept
        # Update metrics cache
        for n in list(self._metrics_cache.keys()):
            if range_start <= n <= range_end:
                self._metrics_cache.pop(n, None)
        for n, m in accepted_candidates:
            if m:
                self._metrics_cache[n] = m
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._range_start = self._range_end = None
        self._update_range_status()
        self._status(
            f"Refined {range_start}–{range_end}: "
            f"+{len(accepted_candidates)} new, removed {len([n for n in self._undo_stack[-1] if range_start <= n <= range_end])}")

    # ── Fade-lora scan integration (база нетронута, аддитивное добавление) ───

    def _open_fade_scan(self):
        """Прогон фейд-лоры по фильму (см. fade_lora.py). База на дефолтах —
        кандидаты-пропуски добавляются в scenes.txt аддитивно, ничего не
        удаляется и не переставляется."""
        if not self.video:
            self._status("Load video first")
            return
        if not HAS_FADELORA:
            messagebox.showerror(
                "Fade-lora",
                "Модуль fade_lora.py не найден рядом со scenes_review.py.")
            return
        if not getattr(fade_lora, "HAS_TORCH", False):
            messagebox.showerror(
                "Fade-lora",
                "Нужен PyTorch (CUDA-сборка):  pip install torch\n"
                "Первый запуск скачает веса DINOv2 ViT-S/14 (~85 МБ).")
            return
        fade_lora.FadeLoraScanDialog(self)

    def fadelora_add_scenes(self, frames):
        """Аддитивно добавить кадры-границы (от фейд-лора-скана), не трогая
        существующие границы и базу. Возвращает число реально добавленных.
        Поведение и undo — как у add_scene, только пачкой."""
        existing = set(self.scenes)
        new = sorted(n for n in frames if n not in existing)
        if not new:
            self._status("Fade-lora: новых границ нет")
            return 0
        self._push_undo()
        for n in new:
            bisect.insort(self.scenes, n)
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status(f"Fade-lora: +{len(new)} границ (Ctrl+S чтобы сохранить)")
        return len(new)

    def _open_fade_audit(self):
        """Аудит уже расставленных границ базы (см. fade_lora.py): смещённые /
        законные / возможно ложные. Ничего не меняет автоматически — снятие и
        сдвиг по кнопке после просмотра кадров."""
        if not self.video:
            self._status("Load video first")
            return
        if not self.scenes:
            messagebox.showinfo("Fade-audit", "В scenes.txt нет границ для проверки.")
            return
        if not HAS_FADELORA:
            messagebox.showerror(
                "Fade-lora",
                "Модуль fade_lora.py не найден рядом со scenes_review.py.")
            return
        if not getattr(fade_lora, "HAS_TORCH", False):
            messagebox.showerror(
                "Fade-lora",
                "Нужен PyTorch (CUDA-сборка):  pip install torch")
            return
        fade_lora.FadeLoraAuditDialog(self)

    def fadelora_remove_scene(self, frame):
        """Снять границу (из аудита). undo как у delete_scene."""
        if frame not in self.scenes:
            self._status(f"{frame} не граница")
            return False
        self._push_undo()
        self.scenes.remove(frame)
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status(f"Fade-lora: снята граница {frame} (Ctrl+S)")
        return True

    def fadelora_move_scene(self, old, new):
        """Подвинуть границу old → new (из аудита, при смещении). Если new уже
        граница — просто снять old. undo одной операцией."""
        if old not in self.scenes:
            self._status(f"{old} не граница")
            return False
        self._push_undo()
        self.scenes.remove(old)
        if new not in self.scenes:
            bisect.insort(self.scenes, new)
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status(f"Fade-lora: граница {old} → {new} (Ctrl+S)")
        return True

    def fadelora_move_scenes(self, pairs):
        """Пакетно подвинуть границы (из аудита). pairs: [(old, new)].
        Одна undo-запись на всю пачку. Снимаем все old, ставим все new."""
        valid = [(o, n) for (o, n) in pairs if o in set(self.scenes)]
        if not valid:
            self._status("Fade-lora: нечего двигать")
            return 0
        self._push_undo()
        cur = set(self.scenes)
        cur -= {o for o, _n in valid}
        cur |= {n for _o, n in valid}
        self.scenes = sorted(cur)
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status(f"Fade-lora: подвинуто {len(valid)} границ (Ctrl+S)")
        return len(valid)

    def fadelora_remove_scenes(self, frames):
        """Пакетно снять границы (из аудита). Одна undo-запись на всю пачку."""
        cur = set(self.scenes)
        rem = [f for f in frames if f in cur]
        if not rem:
            self._status("Fade-lora: нечего снимать")
            return 0
        self._push_undo()
        cur -= set(rem)
        self.scenes = sorted(cur)
        self.modified = True
        self._refresh_scene_list()
        self._show()
        self._status(f"Fade-lora: снято {len(rem)} границ (Ctrl+S)")
        return len(rem)

    # ═══════════════════════════════════════════════════════════════════════
    #  Patrol
    # ═══════════════════════════════════════════════════════════════════════

    def patrol(self, event=None, backward=False):
        if not self.video or not self.scenes:
            self._status("Load video and scenes first")
            return

        n = self.current_frame
        pos = bisect.bisect_left(self.scenes, n)

        if backward:
            end = n
            start = self.scenes[pos - 1] if pos > 0 else 0
        else:
            start = n
            if pos < len(self.scenes) and self.scenes[pos] == n:
                end = self.scenes[pos + 1] if pos + 1 < len(self.scenes) else (self.video.num_frames - 1 if self.video.num_frames else start + 500)
            else:
                end = self.scenes[pos] if pos < len(self.scenes) else (self.video.num_frames - 1 if self.video.num_frames else start + 500)

        seg_len = end - start
        if seg_len < 2:
            self._status("Segment too short to patrol")
            return

        count = min(self.PATROL_N, seg_len)
        sample_frames = sorted(set(start + int(i * seg_len / count) for i in range(count + 1)))

        self._status(f"Patrolling frames {start}–{end} …")
        self.update_idletasks()

        thumbs = []
        for fn in sample_frames:
            try:
                img = self.video.get_frame(fn)
            except Exception:
                img = None
            if img:
                thumbs.append((fn, img))

        if len(thumbs) < 2:
            self._status("Could not decode frames for patrol")
            return

        diffs = [frame_diff(thumbs[i][1], thumbs[i + 1][1]) for i in range(len(thumbs) - 1)]
        max_diff_idx = diffs.index(max(diffs)) if diffs else 0
        suspect_idx = max_diff_idx + 1

        for w in self._patrol_inner.winfo_children():
            w.destroy()
        self._patrol_photos.clear()

        for i, (fn, pil) in enumerate(thumbs):
            th = fit_image(pil, self.THUMB_W, self.THUMB_H)
            photo = ImageTk.PhotoImage(th)
            self._patrol_photos.append(photo)

            is_suspect = (i == suspect_idx and max(diffs) > 5.0)
            is_marker = fn in self.scenes
            border_color = "#ff3333" if is_suspect else ("#3399ff" if is_marker else "#cccccc")
            border_width = 3 if (is_suspect or is_marker) else 1

            frm = tk.Frame(self._patrol_inner,
                           highlightbackground=border_color,
                           highlightthickness=border_width, cursor="hand2")
            frm.pack(side=tk.LEFT, padx=1, pady=1)

            lbl = tk.Label(frm, image=photo)
            lbl.pack()

            cap = f"{fn}"
            if is_suspect and max(diffs) > 5.0:
                cap += " ◆"
            tk.Label(frm, text=cap, font=("Consolas", 7)).pack()

            lbl.bind("<Button-1>", lambda e, f=fn: self._patrol_click(f))
            frm.bind("<Button-1>", lambda e, f=fn: self._patrol_click(f))

        self._lbl_patrol.config(
            text=f"Segment {start}→{end}  ({seg_len} frames)  │  "
                 f"max diff at frame {thumbs[suspect_idx][0]} "
                 f"({max(diffs):.1f})"
            if diffs else "")
        self._patrol_frame.pack(fill=tk.X, padx=4, pady=(4, 2))
        self._status(f"Patrol: {start}→{end}, suspect at {thumbs[suspect_idx][0]}")

    def _patrol_click(self, fn):
        self.current_frame = fn
        self._show()

    def _hide_patrol(self):
        self._patrol_frame.pack_forget()
        self._patrol_photos.clear()

    # ═══════════════════════════════════════════════════════════════════════
    #  Status / actions
    # ═══════════════════════════════════════════════════════════════════════

    def _status(self, text):
        self._lbl_status.config(text=text, foreground="black")

    def _analyze_btn(self):
        """Toolbar 'Analyze…' button — uses currently loaded video."""
        if not self._video_path:
            p = filedialog.askopenfilename(
                title="Select video for analysis",
                filetypes=[("Video", "*.avs *.mkv *.avi *.mp4 *.mpg *.vob *.ts *.m2ts *.mov *.wmv"),
                           ("All", "*.*")])
            if not p:
                return
            self.load_video(p)
            if not self._video_path:
                return
        # Analyze whatever is currently loaded — for converted sources
        # this is .viewer.mkv (so scenes.txt will be in viewer.mkv's
        # frame numbering, matching what the user sees in the panel).
        self.run_analysis(self._video_path)

    def _on_close(self):
        if self.modified:
            ans = messagebox.askyesnocancel(
                "Unsaved changes",
                "Scene list modified. Save before closing?")
            if ans is None:
                return
            if ans:
                self.save_scenes()

        if self.video:
            self.video.close()
        self.destroy()


# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
#  Analysis dialog — edit AVS script, run avs2pipemod, watch progress
# ═══════════════════════════════════════════════════════════════════════════

class AnalysisDialog(tk.Toplevel):

    def __init__(self, parent, video_path, avs_path, scenes_path):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path
        self.avs_path = avs_path
        self.scenes_path = scenes_path
        self.proc = None
        self._stop_requested = False

        self.title(f"Analyze — {os.path.basename(video_path)}")
        self.geometry("780x520")
        self.transient(parent)

        self._build_ui()
        self._populate_template()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill=tk.X)
        ttk.Label(top, text="AVS script (edit as needed):",
                  font=("", 10, "bold")).pack(anchor=tk.W)
        ttk.Label(top, text=f"Will be saved to: {self.avs_path}",
                  foreground="gray", font=("Consolas", 9)).pack(anchor=tk.W)

        self.txt_avs = scrolledtext.ScrolledText(
            self, font=("Consolas", 10), wrap=tk.NONE, height=10, undo=True)
        self.txt_avs.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        bind_clipboard_keycode(self.txt_avs, allow_undo=True)

        # Output console
        ttk.Label(self, text="avs2pipemod output:",
                  font=("", 10, "bold")).pack(anchor=tk.W, padx=6)
        self.txt_log = scrolledtext.ScrolledText(
            self, font=("Consolas", 9), wrap=tk.NONE, height=8,
            background="#202020", foreground="#cccccc")
        self.txt_log.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        bind_clipboard_keycode(self.txt_log)
        _make_readonly(self.txt_log)

        # Buttons
        btn_row = ttk.Frame(self, padding=6)
        btn_row.pack(fill=tk.X)
        self.btn_run = ttk.Button(btn_row, text="Run analysis",
                                   command=self._run)
        self.btn_run.pack(side=tk.LEFT, padx=2)
        self.btn_stop = ttk.Button(btn_row, text="Stop",
                                    command=self._stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="Close", command=self._on_close).pack(side=tk.RIGHT, padx=2)
        self.lbl_status = ttk.Label(btn_row, text="Ready", foreground="gray")
        self.lbl_status.pack(side=tk.LEFT, padx=12)

    def _populate_template(self):
        # Видео всегда .avs (просмотрщик принимает только .avs).
        # Шаблон AVS = Import(тот же файл) + SCDetectEOD.
        # Если в SceneReviewer есть tuned_params (от Auto-tune в DebugDatasheet) —
        # используем их вместо дефолтов AVS_TEMPLATE.
        self.txt_avs.delete('1.0', tk.END)
        ap = self.video_path.replace('\\', '/')

        tp = getattr(self.parent, 'tuned_params', None)
        if tp:
            script = build_avs_script_from_params(ap, tp)
        else:
            script = AVS_TEMPLATE.format(avs_path=ap)
        self.txt_avs.insert('1.0', script)

    # ── execution ──────────────────────────────────────────────────────────

    def _run(self):
        # Save current AVS content
        avs_content = self.txt_avs.get('1.0', tk.END)
        try:
            # AviSynth reads .avs as system ANSI codepage on Russian Windows
            import locale
            enc = locale.getpreferredencoding() or 'utf-8'
            with open(self.avs_path, 'w', encoding=enc) as f:
                f.write(avs_content)
        except Exception as exc:
            messagebox.showerror("Save AVS error", str(exc))
            return

        # Clean up old .tmp if any
        tmp_path = self.scenes_path + '.tmp'
        if os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        # Archive existing scenes.txt rather than deleting — operator may
        # want to compare runs (e.g. after Auto-tune'ing parameters).
        # Pattern: scenes.txt → scenes.txt.bak1 → .bak2 → ...
        if os.path.isfile(self.scenes_path):
            n = 1
            while True:
                bak = f"{self.scenes_path}.bak{n}"
                if not os.path.exists(bak):
                    break
                n += 1
            try:
                os.rename(self.scenes_path, bak)
                self._log(f"# Archived previous scenes.txt → {os.path.basename(bak)}\n")
            except OSError as exc:
                self._log(f"# WARNING: couldn't archive scenes.txt: {exc}\n")
                # If rename fails, fall back to delete so analysis can start
                try:
                    os.unlink(self.scenes_path)
                except OSError:
                    pass

        self._log_clear()
        self._log(f"$ {AVS2PIPE} -benchmark {self.avs_path}\n")
        self.btn_run.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.lbl_status.config(text="Running…", foreground="black")
        self._stop_requested = False

        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            # avs2pipemod -benchmark reads every frame, drives SCDetectEOD,
            # writes scenes.txt as side effect.
            self.proc = subprocess.Popen(
                [AVS2PIPE, '-benchmark', self.avs_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=False)

            # Read line by line (avs2pipemod uses CR for FPS updates)
            buf = b''
            while True:
                ch = self.proc.stdout.read(1)
                if not ch:
                    break
                if ch in (b'\n', b'\r'):
                    line = buf.decode('utf-8', errors='replace')
                    buf = b''
                    if line.strip():
                        self.after(0, self._log, line + '\n')
                else:
                    buf += ch

            self.proc.wait()
            rc = self.proc.returncode
            self.after(0, self._on_finished, rc)
        except Exception as exc:
            self.after(0, self._log, f"\n[error] {exc}\n")
            self.after(0, self._on_finished, -1)

    def _stop(self):
        self._stop_requested = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self._log("\n[stopped by user]\n")

    def _on_finished(self, rc):
        self.btn_run.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)

        # Clean up .avs (its job is done)
        try:
            os.unlink(self.avs_path)
        except OSError:
            pass

        if self._stop_requested:
            self.lbl_status.config(text="Stopped", foreground="red")
            return

        if rc != 0:
            self.lbl_status.config(text=f"Failed (rc={rc})", foreground="red")
            return

        # Success — load result
        if os.path.isfile(self.scenes_path):
            n_scenes = self._count_scenes(self.scenes_path)
            self.lbl_status.config(
                text=f"Done — {n_scenes} scenes detected", foreground="green")
            self._log(f"\n[loaded {n_scenes} scenes from {self.scenes_path}]\n")
            self.parent.load_scenes(self.scenes_path)
        else:
            self.lbl_status.config(text="No scenes.txt produced",
                                    foreground="red")

    @staticmethod
    def _count_scenes(path):
        n = 0
        try:
            with open(path, 'r', encoding='utf-8-sig', errors='replace') as f:
                for line in f:
                    s = line.split('#')[0].strip()
                    if s and s.lstrip('-').isdigit():
                        n += 1
        except OSError:
            pass
        return n

    # ── log helpers ────────────────────────────────────────────────────────

    def _log(self, text):
        self.txt_log.insert(tk.END, text)
        self.txt_log.see(tk.END)

    def _log_clear(self):
        self.txt_log.delete('1.0', tk.END)

    # ── close ──────────────────────────────────────────────────────────────

    def _on_close(self):
        if self.proc and self.proc.poll() is None:
            ans = messagebox.askyesno(
                "Analysis running",
                "Analysis is still running. Stop and close?")
            if not ans:
                return
            self._stop()
        self.destroy()


# ═══════════════════════════════════════════════════════════════════════════
#  Helpers for refine dialog
# ═══════════════════════════════════════════════════════════════════════════

def parse_scene_line(line):
    """Parse one line of scenes.txt.
    Returns (frame_n, metrics_dict) or None if not a scene entry.
    Format: '<n>  # key1=v1 key2=v2 ...'
    """
    line = line.rstrip('\r\n').lstrip('\ufeff')
    if '#' in line:
        head, _, tail = line.partition('#')
    else:
        head, tail = line, ''
    head = head.strip()
    if not head or not head.lstrip('-').isdigit():
        return None
    n = int(head)
    metrics = {}
    for k, v in re.findall(r'(\w+)\s*=\s*(-?\d+)', tail):
        try:
            metrics[k] = int(v)
        except ValueError:
            pass
    return n, metrics


def format_metrics(m):
    if not m:
        return ""
    keys = ['ssim', 't_ratio', 'dHistY', 'dHistUV', 'dMeanY', 'meanY']
    parts = [f"{k}={m[k]}" for k in keys if k in m]
    return "  ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════
#  Local analysis dialog — refine scuts in a frame range
# ═══════════════════════════════════════════════════════════════════════════

class LocalAnalysisDialog(tk.Toplevel):
    """Re-run SCDetectEOD on a narrow frame range with custom params.
    On Apply: removes all existing scenes in [range_start, range_end] and
    inserts the candidates that were checked.
    """

    DEFAULT_BUFFER = 50

    def __init__(self, parent, video_path, range_start, range_end,
                 existing_scenes, existing_metrics):
        super().__init__(parent)
        self.parent = parent
        self.video_path = video_path
        self.range_start = range_start
        self.range_end = range_end
        self.existing_scenes = list(existing_scenes)
        self.existing_metrics = existing_metrics
        self.proc = None
        self._stop_requested = False
        self.candidates = []   # populated after run

        self.title(f"Refine range {range_start}–{range_end}  "
                   f"({range_end - range_start + 1} frames)")
        self.geometry("1000x1080")
        self.transient(parent)

        # Tmp files in project dir (real folder), not video dir.
        # For AVFS-mounted virtual AVI the video dir is C:\Volumes\... which
        # gets wiped on unmount; project dir is where original .avs lives.
        d = parent._project_dir(video_path) or "."
        self.tmp_avs    = os.path.join(d, "_refine_local.avs")
        self.tmp_scenes = self.tmp_avs + ".scenes.txt"

        self._build_ui()
        self._reset_avs()
        self._populate_existing()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI ──────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Range + buffer + params row
        top = ttk.Frame(self, padding=6)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Range:").grid(row=0, column=0, sticky=tk.W, padx=2)
        self.var_start = tk.StringVar(value=str(self.range_start))
        self.var_end   = tk.StringVar(value=str(self.range_end))
        self.var_buf   = tk.StringVar(value=str(self.DEFAULT_BUFFER))
        ttk.Entry(top, textvariable=self.var_start, width=8).grid(row=0, column=1, padx=2)
        ttk.Label(top, text="–").grid(row=0, column=2)
        ttk.Entry(top, textvariable=self.var_end,   width=8).grid(row=0, column=3, padx=2)
        ttk.Label(top, text="  buffer ±").grid(row=0, column=4, padx=(10, 0))
        ttk.Entry(top, textvariable=self.var_buf,   width=6).grid(row=0, column=5, padx=2)

        ttk.Label(top, text="  Params:").grid(row=0, column=6, padx=(20, 2))
        # If SceneReviewer has tuned params (from DebugDatasheet Auto-tune),
        # pre-fill the relevant entry widgets. Others stay at defaults.
        tp = getattr(self.parent, 'tuned_params', None) or {}
        self.var_ssim    = tk.StringVar(value=str(tp.get('th_ssim', 850)))
        self.var_tratio  = tk.StringVar(value=str(tp.get('th_tratio', 200)))
        self.var_hist    = tk.StringVar(value=str(tp.get('th_hist_gate', 150)))
        self.var_minscn  = tk.StringVar(value=str(tp.get('min_scene', 1)))
        self.var_flashW  = tk.StringVar(value="10")
        self.var_flashRS = tk.StringVar(value="800")
        for col, (lbl, var) in enumerate([
            ("th_ssim",   self.var_ssim),
            ("th_tratio", self.var_tratio),
            ("th_hist",   self.var_hist),
            ("min_scene", self.var_minscn),
            ("flashW",    self.var_flashW),
            ("flashRS",   self.var_flashRS),
        ]):
            ttk.Label(top, text=lbl).grid(row=0, column=7 + col*2, padx=(8, 0))
            ttk.Entry(top, textvariable=var, width=5).grid(row=0, column=8 + col*2, padx=2)

        ttk.Button(top, text="Reset AVS", command=self._reset_avs).grid(
            row=0, column=20, padx=(20, 2))

        # AVS preview
        ttk.Label(self, text="AVS script (editable):",
                  font=("", 10, "bold")).pack(anchor=tk.W, padx=6)
        self.txt_avs = scrolledtext.ScrolledText(
            self, font=("Consolas", 10), wrap=tk.NONE, height=7, undo=True)
        self.txt_avs.pack(fill=tk.X, padx=6, pady=2)
        bind_clipboard_keycode(self.txt_avs, allow_undo=True)

        # Run controls
        run_row = ttk.Frame(self, padding=4)
        run_row.pack(fill=tk.X)
        self.btn_run = ttk.Button(run_row, text="Run analysis", command=self._run)
        self.btn_run.pack(side=tk.LEFT, padx=2)
        self.btn_stop = ttk.Button(run_row, text="Stop",
                                    command=self._stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=2)
        self.lbl_status = ttk.Label(run_row, text="Ready", foreground="gray")
        self.lbl_status.pack(side=tk.LEFT, padx=12)

        # Log
        self.txt_log = scrolledtext.ScrolledText(
            self, font=("Consolas", 9), wrap=tk.NONE, height=6,
            background="#202020", foreground="#cccccc")
        self.txt_log.pack(fill=tk.X, padx=6, pady=2)
        bind_clipboard_keycode(self.txt_log)
        _make_readonly(self.txt_log)

        # Two columns: existing-in-range (left), candidates (right)
        cols = ttk.Frame(self, padding=4)
        cols.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(cols, text="Existing in range — will be REMOVED")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        self.lst_existing = tk.Listbox(
            left, font=("Consolas", 9), activestyle='none')
        self.lst_existing.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        bind_clipboard_keycode(self.lst_existing)

        right = ttk.LabelFrame(cols, text="Candidates — check to add")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        cand_inner = ttk.Frame(right)
        cand_inner.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        cand_btns = ttk.Frame(cand_inner)
        cand_btns.pack(fill=tk.X)
        ttk.Button(cand_btns, text="All",  width=6,
                   command=lambda: self._set_all_cand(True)).pack(side=tk.LEFT)
        ttk.Button(cand_btns, text="None", width=6,
                   command=lambda: self._set_all_cand(False)).pack(side=tk.LEFT)
        # Treeview with checkbox-via-symbol in first column.
        self.tv_cand = ttk.Treeview(
            cand_inner,
            columns=("acc", "frame", "metrics"),
            show="headings", selectmode="browse", height=8)
        self.tv_cand.heading("acc",     text="✓")
        self.tv_cand.heading("frame",   text="Frame")
        self.tv_cand.heading("metrics", text="Metrics")
        self.tv_cand.column("acc",     width=30,  anchor=tk.CENTER)
        self.tv_cand.column("frame",   width=80,  anchor=tk.E)
        self.tv_cand.column("metrics", width=400, anchor=tk.W)
        self.tv_cand.pack(fill=tk.BOTH, expand=True)
        self.tv_cand.bind("<Button-1>", self._on_cand_click)
        self.tv_cand.bind("<space>",     self._on_cand_space)
        self.tv_cand.bind("<Double-Button-1>", self._on_cand_dblclick)
        self.tv_cand.bind("<<TreeviewSelect>>", self._on_cand_select)
        # Стрелки ←/→ — подгонка кадра текущего candidate ±1.
        # Shift+←/→ — ±10. Up/Down остаются native Treeview navigation.
        self.tv_cand.bind("<Left>",        lambda e: self._nudge_cand(-1))
        self.tv_cand.bind("<Right>",       lambda e: self._nudge_cand(+1))
        self.tv_cand.bind("<Shift-Left>",  lambda e: self._nudge_cand(-10))
        self.tv_cand.bind("<Shift-Right>", lambda e: self._nudge_cand(+10))

        # ── Preview panel: prev / cur thumbnails for selected candidate ────
        # Сразу видно что за scut обнаружен. Парные кадры подгружаются из
        # основного просмотрщика (тот же AVS, та же нумерация).
        prev_frame = ttk.LabelFrame(self, text="Preview: prev (left)  /  cur (right)")
        prev_frame.pack(fill=tk.X, padx=6, pady=(4, 2))
        thumb_box = ttk.Frame(prev_frame)
        thumb_box.pack(fill=tk.X, padx=4, pady=4)
        self.PREV_THUMB_W = 360
        self.PREV_THUMB_H = 270
        self.lbl_thumb_prev = tk.Label(
            thumb_box, width=self.PREV_THUMB_W, height=self.PREV_THUMB_H,
            background="#1a1a1a", foreground="gray",
            text="(select a candidate to preview)",
            anchor=tk.CENTER)
        self.lbl_thumb_prev.pack(side=tk.LEFT, padx=4)
        self.lbl_thumb_cur = tk.Label(
            thumb_box, width=self.PREV_THUMB_W, height=self.PREV_THUMB_H,
            background="#1a1a1a", foreground="gray",
            text="",
            anchor=tk.CENTER)
        self.lbl_thumb_cur.pack(side=tk.LEFT, padx=4)
        self.lbl_thumb_caption = ttk.Label(
            prev_frame, text="", foreground="gray", font=("Consolas", 9))
        self.lbl_thumb_caption.pack(anchor=tk.W, padx=8, pady=(0, 4))

        # Apply / Cancel
        bot = ttk.Frame(self, padding=6)
        bot.pack(fill=tk.X)
        self.btn_apply = ttk.Button(bot, text="Apply",
                                     command=self._on_apply, state=tk.DISABLED)
        self.btn_apply.pack(side=tk.LEFT, padx=2)
        ttk.Button(bot, text="Cancel", command=self._on_close).pack(side=tk.LEFT, padx=2)
        self.lbl_summary = ttk.Label(bot, text="", foreground="gray")
        self.lbl_summary.pack(side=tk.LEFT, padx=12)

    # ── AVS template ────────────────────────────────────────────────────────

    def _reset_avs(self):
        try:
            s = int(self.var_start.get())
            e = int(self.var_end.get())
            buf = int(self.var_buf.get())
            ts = int(self.var_ssim.get())
            tr = int(self.var_tratio.get())
            th = int(self.var_hist.get())
            ms = int(self.var_minscn.get())
            fw = int(self.var_flashW.get())
            frs= int(self.var_flashRS.get())
        except ValueError:
            messagebox.showerror("Refine", "Numeric fields must be integers")
            return

        # video_path всегда .avs (просмотрщик принимает только их).
        # Refine использует Import того же .avs — нумерация после Trim
        # ведёт себя одинаково с просмотрщиком и main analyze.
        src_line = f'Import("{self.video_path.replace(chr(92), "/")}")'

        a = max(0, s - buf)
        b = e + buf

        scenes_path = self.tmp_scenes.replace('\\', '/')
        # Pull tunable params from parent reviewer if present (after Auto-tune),
        # else fall back to safe defaults. Only params NOT exposed as entry
        # widgets in the toolbar — those (ssim/tratio/hist/min_scene/flashW/RS)
        # already come from the entry widgets above.
        tp = getattr(self.parent, 'tuned_params', None) or {}
        scs = tp.get('strong_cut_ssim', 400)
        alts = tp.get('alt_ssim_max', 700)
        uvs = tp.get('uv_strong', 250)
        uvsb = tp.get('uv_strong_block', 600)
        dmy = tp.get('dark_meanY_thr', 25)
        mins_sp = tp.get('min_spread', 100)
        edge_t = tp.get('edge_threshold', 100)

        script = (
            f'{src_line}\n'
            f'Trim({a}, {b})\n'
            f'src = last\n'
            f'sup = src.MSuper(pel=2, sharp=2)\n'
            f'vec_b = sup.MAnalyse(isb=true, blksize=4, overlap=2)\n'
            f'vec_f = sup.MAnalyse(isb=false, blksize=4, overlap=2)\n'
            f'mc_b  = src.MCompensate(sup, vec_b, thSCD1=999999, thSCD2=255)\n'
            f'mc_f  = src.MCompensate(sup, vec_f, thSCD1=999999, thSCD2=255)\n'
            f'src\n'
            f'SCDetectEOD(th_ssim={ts}, th_tratio={tr}, th_hist_gate={th}, '
            f'min_scene={ms}, flash_window={fw}, flash_recovery_ssim={frs}, '
            f'mc_clip=mc_b, mc_clip_f=mc_f, motion_recovery=700, '
            f'strong_cut_ssim={scs}, alt_ssim_max={alts}, uv_strong={uvs}, '
            f'uv_strong_block={uvsb}, '
            f'dark_meanY_thr={dmy}, '
            f'spatial_pixel_thr=30, min_spread={mins_sp}, edge_threshold={edge_t}, '
            f'scenes_file="{scenes_path}", verbose=true)\n'
        )
        self.txt_avs.delete('1.0', tk.END)
        self.txt_avs.insert('1.0', script)
        self._reset_avs_offset = a   # remember offset to map local→global

    def _populate_existing(self):
        self.lst_existing.delete(0, tk.END)
        for n in self.existing_scenes:
            m = self.existing_metrics.get(n)
            row = f"  {n:>7}    {format_metrics(m)}" if m else f"  {n:>7}"
            self.lst_existing.insert(tk.END, row)

    # ── Candidate UI ────────────────────────────────────────────────────────

    def _add_candidate(self, n, metrics, accepted=True):
        symbol = "●" if accepted else " "
        iid = self.tv_cand.insert(
            "", "end",
            values=(symbol, n, format_metrics(metrics)),
            tags=("acc",) if accepted else ())
        # Stash full metrics dict under iid → (n, metrics, accepted)
        self.candidates.append([iid, n, metrics, accepted])

    def _toggle_cand(self, iid):
        for c in self.candidates:
            if c[0] == iid:
                c[3] = not c[3]
                self.tv_cand.set(iid, "acc", "●" if c[3] else " ")
                self._update_summary()
                return

    def _set_all_cand(self, accepted):
        for c in self.candidates:
            c[3] = accepted
            self.tv_cand.set(c[0], "acc", "●" if accepted else " ")
        self._update_summary()

    def _on_cand_click(self, event):
        # Clicks in 'acc' column toggle acceptance
        region = self.tv_cand.identify("region", event.x, event.y)
        if region != "cell":
            return
        col = self.tv_cand.identify_column(event.x)
        if col != "#1":
            return
        iid = self.tv_cand.identify_row(event.y)
        if iid:
            self._toggle_cand(iid)

    def _on_cand_space(self, event):
        sel = self.tv_cand.selection()
        if sel:
            self._toggle_cand(sel[0])
        return "break"

    def _on_cand_dblclick(self, event):
        # Jump main viewer to clicked frame (don't toggle)
        region = self.tv_cand.identify("region", event.x, event.y)
        if region != "cell":
            return
        iid = self.tv_cand.identify_row(event.y)
        if not iid:
            return
        for c in self.candidates:
            if c[0] == iid:
                self.parent.current_frame = c[1]
                self.parent._show()
                return

    def _nudge_cand(self, delta):
        """Сдвинуть текущий выбранный candidate на delta кадров.
        Обновляет Treeview row, метрики (через _compute_metrics родителя
        если есть), preview-thumbnails. Метрики кэшируются под новым номером;
        Apply отправит уже скорректированный кадр.
        Возвращает 'break' чтобы Treeview не отдавал стрелку дальше.
        """
        sel = self.tv_cand.selection()
        if not sel:
            return "break"
        for c in self.candidates:
            if c[0] == sel[0]:
                new_n = c[1] + delta
                # Clamp к диапазону клипа
                vmax = (self.parent.video.num_frames - 1
                        if self.parent.video else new_n)
                new_n = max(0, min(new_n, vmax))
                if new_n == c[1]:
                    return "break"
                c[1] = new_n
                # Recompute метрики на новом кадре (дешевле чем хранить
                # старые — оператор должен видеть актуал для подвинутого).
                try:
                    new_m = self.parent._compute_metrics(new_n)
                except Exception:
                    new_m = None
                if new_m:
                    c[2] = new_m
                self.tv_cand.item(c[0],
                    values=(self.tv_cand.set(c[0], "acc"),
                            new_n, format_metrics(c[2])))
                self._on_cand_select()  # refresh thumbnails
                self._update_summary()
                return "break"
        return "break"

    def _on_cand_select(self, event=None):
        """Show prev/cur thumbnails for the selected candidate.
        Frames pulled from the main viewer's video reader — same AVS, same
        numbering, so what you see here is exactly what you'd get jumping
        in the main window.
        """
        sel = self.tv_cand.selection()
        if not sel or not self.parent.video:
            return
        n_cur = None
        for c in self.candidates:
            if c[0] == sel[0]:
                n_cur = c[1]
                break
        if n_cur is None:
            return
        n_prev = max(0, n_cur - 1)

        try:
            img_prev = self.parent.video.get_frame(n_prev)
            img_cur  = self.parent.video.get_frame(n_cur)
        except Exception:
            img_prev = img_cur = None

        if img_prev:
            tk_prev = ImageTk.PhotoImage(
                fit_image(img_prev, self.PREV_THUMB_W, self.PREV_THUMB_H))
            self.lbl_thumb_prev.config(image=tk_prev, text="",
                                       width=self.PREV_THUMB_W,
                                       height=self.PREV_THUMB_H)
            self.lbl_thumb_prev._photo = tk_prev
        if img_cur:
            tk_cur = ImageTk.PhotoImage(
                fit_image(img_cur, self.PREV_THUMB_W, self.PREV_THUMB_H))
            self.lbl_thumb_cur.config(image=tk_cur, text="",
                                      width=self.PREV_THUMB_W,
                                      height=self.PREV_THUMB_H)
            self.lbl_thumb_cur._photo = tk_cur
        self.lbl_thumb_caption.config(
            text=f"frame {n_prev}  →  frame {n_cur}    "
                 f"(←/→ ±1   Shift+←/→ ±10   double-click row to jump main viewer)")

    def _update_summary(self):
        accepted = sum(1 for c in self.candidates if c[3])
        rem = len(self.existing_scenes)
        self.lbl_summary.config(
            text=f"Apply: remove {rem}, add {accepted}",
            foreground="black")

    # ── Execution ───────────────────────────────────────────────────────────

    def _run(self):
        avs_content = self.txt_avs.get('1.0', tk.END)
        try:
            import locale
            enc = locale.getpreferredencoding() or 'utf-8'
            with open(self.tmp_avs, 'w', encoding=enc) as f:
                f.write(avs_content)
        except Exception as exc:
            messagebox.showerror("Save AVS error", str(exc))
            return

        for p in (self.tmp_scenes, self.tmp_scenes + '.tmp'):
            if os.path.isfile(p):
                try: os.unlink(p)
                except OSError: pass

        # Clear candidates UI
        for c in list(self.candidates):
            self.tv_cand.delete(c[0])
        self.candidates.clear()
        self.btn_apply.config(state=tk.DISABLED)
        # Clear preview thumbnails
        self.lbl_thumb_prev.config(image="", text="(running…)",
                                   width=self.PREV_THUMB_W,
                                   height=self.PREV_THUMB_H)
        self.lbl_thumb_cur.config(image="", text="",
                                  width=self.PREV_THUMB_W,
                                  height=self.PREV_THUMB_H)
        self.lbl_thumb_prev._photo = None
        self.lbl_thumb_cur._photo  = None
        self.lbl_thumb_caption.config(text="")

        self._log_clear()
        self._log(f"$ {AVS2PIPE} -benchmark {self.tmp_avs}\n")
        self.btn_run.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.lbl_status.config(text="Running…", foreground="black")
        self._stop_requested = False

        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        try:
            self.proc = subprocess.Popen(
                [AVS2PIPE, '-benchmark', self.tmp_avs],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=1, universal_newlines=False)
            buf = b''
            while True:
                ch = self.proc.stdout.read(1)
                if not ch:
                    break
                if ch in (b'\n', b'\r'):
                    line = buf.decode('utf-8', errors='replace')
                    buf = b''
                    if line.strip():
                        self.after(0, self._log, line + '\n')
                else:
                    buf += ch
            self.proc.wait()
            rc = self.proc.returncode
            self.after(0, self._on_finished, rc)
        except Exception as exc:
            self.after(0, self._log, f"\n[error] {exc}\n")
            self.after(0, self._on_finished, -1)

    def _stop(self):
        self._stop_requested = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self._log("\n[stopped by user]\n")

    def _on_finished(self, rc):
        self.btn_run.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)

        try: os.unlink(self.tmp_avs)
        except OSError: pass

        if self._stop_requested:
            self.lbl_status.config(text="Stopped", foreground="red")
            return
        if rc != 0:
            self.lbl_status.config(text=f"Failed (rc={rc})", foreground="red")
            return

        if not os.path.isfile(self.tmp_scenes):
            self.lbl_status.config(text="No scenes.txt produced",
                                   foreground="red")
            return

        offset = getattr(self, "_reset_avs_offset", 0)
        try:
            s_glob = int(self.var_start.get())
            e_glob = int(self.var_end.get())
        except ValueError:
            s_glob, e_glob = self.range_start, self.range_end

        found = []
        try:
            with open(self.tmp_scenes, 'r', encoding='utf-8-sig',
                      errors='replace') as f:
                for line in f:
                    parsed = parse_scene_line(line)
                    if not parsed:
                        continue
                    n_local, m = parsed
                    n_global = n_local + offset
                    # Filter to user range (drop the buffer area)
                    if s_glob <= n_global <= e_glob:
                        found.append((n_global, m))
        except OSError as exc:
            self.lbl_status.config(text=f"Read error: {exc}", foreground="red")
            return

        try: os.unlink(self.tmp_scenes)
        except OSError: pass

        for n, m in found:
            self._add_candidate(n, m, accepted=True)

        # Auto-select first candidate so its thumbnails appear immediately
        if self.candidates:
            first_iid = self.candidates[0][0]
            self.tv_cand.selection_set(first_iid)
            self.tv_cand.focus(first_iid)
            self._on_cand_select()

        self.lbl_status.config(
            text=f"Done — {len(found)} candidates in [{s_glob}, {e_glob}]",
            foreground="green")
        self.btn_apply.config(state=tk.NORMAL if found else tk.DISABLED)
        self._update_summary()

    # ── Apply ───────────────────────────────────────────────────────────────

    def _on_apply(self):
        accepted = [(c[1], c[2]) for c in self.candidates if c[3]]
        try:
            s_glob = int(self.var_start.get())
            e_glob = int(self.var_end.get())
        except ValueError:
            s_glob, e_glob = self.range_start, self.range_end
        self.parent.apply_refine_result(s_glob, e_glob, accepted)
        self.destroy()

    # ── log helpers ─────────────────────────────────────────────────────────

    def _log(self, text):
        self.txt_log.config(state=tk.NORMAL)
        self.txt_log.insert(tk.END, text)
        self.txt_log.see(tk.END)
        self.txt_log.config(state=tk.DISABLED)

    def _log_clear(self):
        self.txt_log.config(state=tk.NORMAL)
        self.txt_log.delete('1.0', tk.END)
        self.txt_log.config(state=tk.DISABLED)

    # ── close ───────────────────────────────────────────────────────────────

    def _on_close(self):
        if self.proc and self.proc.poll() is None:
            ans = messagebox.askyesno(
                "Analysis running",
                "Analysis is still running. Stop and close?")
            if not ans:
                return
            self._stop()
        for p in (self.tmp_avs, self.tmp_scenes, self.tmp_scenes + '.tmp'):
            try: os.unlink(p)
            except OSError: pass
        self.destroy()




# ═══════════════════════════════════════════════════════════════════════════
#  DebugDatasheet — annotation tool for diagnosing FP/FN in problem ranges
# ═══════════════════════════════════════════════════════════════════════════
#
#  Usage: open from main toolbar "Debug…" → enter frame range → window
#  shows EVERY frame in range with prev/cur preview, full metrics, and
#  ground-truth label buttons. Operator marks each frame as cut/not_cut
#  /unsure; export CSV for offline analysis of why detector behaved as
#  it did on a specific problem range.
#
#  Metrics columns: ssim, dHistY, dHistUV, dMeanY, meanY, varY, edge,
#  spatial_spread, edge_mass_cur, edge_mass_prev, plagin_cut (1 if frame
#  is in scenes.txt, 0 otherwise), gt_label (cut/not_cut/unsure/empty).

class AutoTuneResults(tk.Toplevel):
    """Shows coordinate-descent output. The 'Apply to Analyze' button
    sets the parent reviewer's tuned_params slot so the next AnalysisDialog
    (full or local) picks them up as initial values."""

    def __init__(self, parent, params, score,
                 base_score, base_tp, base_fp, base_fn,
                 best_tp, best_fp, best_fn,
                 history, rows, selected):
        super().__init__(parent)
        self.title("Auto-tune results")
        self.geometry("780x680")
        self.parent_datasheet = parent
        self.params = params

        # ── Score summary ────────────────────────────────────────────
        top = ttk.Frame(self, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Score (F-beta=0.5, precision-weighted)",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor=tk.W)
        ttk.Label(top, text=(
            f"  Baseline (defaults): F={base_score:.4f}   "
            f"TP={base_tp}  FP={base_fp}  FN={base_fn}\n"
            f"  After tuning:        F={score:.4f}   "
            f"TP={best_tp}  FP={best_fp}  FN={best_fn}")
                  ).pack(anchor=tk.W, padx=12)

        # ── Parameter diff table ──────────────────────────────────────
        ttk.Label(self, text="Parameters",
                  font=("TkDefaultFont", 10, "bold")
                  ).pack(anchor=tk.W, padx=12, pady=(8, 2))
        tbl = ttk.Frame(self)
        tbl.pack(fill=tk.X, padx=12)
        cols = ("param", "default", "tuned", "delta")
        tv = ttk.Treeview(tbl, columns=cols, show="headings",
                          height=10, takefocus=0)
        for c, w in (("param", 200), ("default", 80),
                     ("tuned", 80), ("delta", 80)):
            tv.column(c, width=w, anchor=tk.W if c == "param" else tk.E)
            tv.heading(c, text=c.capitalize())
        tv.tag_configure('changed', foreground='#0a7')
        for k in TUNE_PARAM_RANGES.keys():
            d = DEFAULT_TUNE_PARAMS[k]
            v = params[k]
            delta = v - d
            tag = ('changed',) if delta != 0 else ()
            delta_str = f"{delta:+d}" if delta != 0 else ""
            tv.insert("", "end", values=(k, d, v, delta_str), tags=tag)
        tv.pack(fill=tk.X)

        # ── AVS-ready string ─────────────────────────────────────────
        ttk.Label(self, text="AVS plugin call (copy or click Apply below):",
                  font=("TkDefaultFont", 10, "bold")
                  ).pack(anchor=tk.W, padx=12, pady=(10, 2))
        avs_parts = [
            f"th_ssim={params['th_ssim']}",
            f"th_tratio={params['th_tratio']}",
            f"th_hist_gate={params['th_hist_gate']}",
            f"min_spread={params['min_spread']}",
            f"edge_threshold={params['edge_threshold']}",
            f"strong_cut_ssim={params['strong_cut_ssim']}",
            f"alt_ssim_max={params['alt_ssim_max']}",
            f"uv_strong={params['uv_strong']}",
            f"uv_strong_block={params['uv_strong_block']}",
            f"dark_meanY_thr={params['dark_meanY_thr']}",
            "motion_recovery=700",
            "min_scene=6",
        ]
        avs_str = "SCDetectEOD(" + ", ".join(avs_parts) + ", verbose=true)"
        txt = tk.Text(self, height=4, wrap=tk.WORD,
                      font=("Consolas", 9))
        txt.insert(tk.END, avs_str)
        txt.config(state=tk.DISABLED)
        txt.pack(fill=tk.X, padx=12)

        # ── FN/FP listing ────────────────────────────────────────────
        ttk.Label(self, text="Remaining errors:",
                  font=("TkDefaultFont", 10, "bold")
                  ).pack(anchor=tk.W, padx=12, pady=(10, 2))
        err_frame = ttk.Frame(self)
        err_frame.pack(fill=tk.BOTH, expand=True, padx=12)
        err_tree = ttk.Treeview(err_frame,
            columns=("frame", "type", "metrics"),
            show="headings", height=8, takefocus=0)
        err_tree.column("frame", width=70, anchor=tk.E)
        err_tree.column("type",  width=60, anchor=tk.W)
        err_tree.column("metrics", width=560, anchor=tk.W)
        err_tree.heading("frame", text="Frame")
        err_tree.heading("type",  text="Type")
        err_tree.heading("metrics", text="Metrics")
        for r in rows:
            gt = r.get('gt_label', '')
            f = r['frame']
            in_sel = f in selected
            tag = None
            if gt == 'cut' and not in_sel:
                tag = 'FN'
            elif gt == 'not_cut' and in_sel:
                tag = 'FP'
            if tag:
                metrics_str = (f"ssim={r.get('ssim')} "
                               f"dHY+UV={(r.get('dHistY') or 0)+(r.get('dHistUV') or 0)} "
                               f"sprd={r.get('spread')} "
                               f"max_blk={r.get('max_block_uv')} "
                               f"meanY={r.get('meanY')}")
                err_tree.insert("", "end", values=(f, tag, metrics_str))
        err_tree.pack(fill=tk.BOTH, expand=True)

        # ── Bottom buttons ───────────────────────────────────────────
        btns = ttk.Frame(self, padding=8)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Apply to Analyze",
                   command=self._apply).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Copy AVS string",
                   command=lambda: self._copy_to_clipboard(avs_str)
                   ).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Close",
                   command=self.destroy).pack(side=tk.RIGHT, padx=4)

    def _copy_to_clipboard(self, s):
        self.clipboard_clear()
        self.clipboard_append(s)
        # short flash on status (no status bar here — just no-op for now)

    def _apply(self):
        """Push tuned params into the reviewer. Next AnalysisDialog
        (full or local) reads from reviewer.tuned_params."""
        # Walk up the parent chain to find SceneReviewer
        reviewer = self._find_reviewer()
        if reviewer is None:
            messagebox.showerror("Apply failed",
                "Couldn't reach the parent SceneReviewer.")
            return
        reviewer.tuned_params = dict(self.params)
        messagebox.showinfo("Applied",
            "Tuned parameters stored. Open Analyze dialog to use them.\n\n"
            "The existing scenes.txt will be archived as "
            "scenes.txt.bak<N> when you run the new analysis.")
        self.destroy()

    def _find_reviewer(self):
        w = self.parent_datasheet
        for _ in range(10):
            if isinstance(w, SceneReviewer):
                return w
            w = getattr(w, 'master', None)
            if w is None:
                return None
        return None


class DebugDatasheet(tk.Toplevel):
    """Annotation tool for diagnosing FP/FN in problem ranges. Opened
    from main toolbar 'Debug…' with a frame range; shows every frame
    with prev/cur preview, full metrics, GT label buttons, and the
    Auto-tune button for parameter calibration from labels."""

    def __init__(self, parent, start_frame, end_frame):
        super().__init__(parent)
        self.parent = parent
        self.video = parent.video
        self.scenes_set = set(parent.scenes) if parent.scenes else set()
        self.start_frame = start_frame
        self.end_frame = end_frame

        self.title(f"Debug Datasheet — frames {start_frame}-{end_frame}")
        self.geometry("1500x900")
        self.transient(parent)

        # State
        self.current_frame = start_frame
        # gt_labels[frame] = 'cut' | 'not_cut' | 'unsure'
        self.gt_labels = {}
        # Cached metrics: metrics[frame] = dict
        self.metrics = {}

        # Delayed auto-advance after CUT label.
        # When the operator labels a frame, the cursor used to jump to N+1
        # immediately. With finger on the arrow keys this loses orientation:
        # the labeled frame is gone before the eye registers the colour
        # change in the tree. We now delay auto-advance by 2 seconds and
        # cancel it the moment the operator presses any nav key — so the
        # advance only happens if the operator actually waited.
        self._auto_advance_after = None
        self._auto_advance_delay_ms = 2000

        # Suppress recursive scrollbar callbacks while we set scrollbar
        # position from _show_frame.
        self._suppress_scrollbar = False

        self._build_ui()
        self._populate_table()
        self._show_frame(self.current_frame)

        # Compute metrics in background
        self.after(100, self._compute_all_metrics_bg)

        # Bindings.
        # Arrow keys and special keys use keysym (same on any layout).
        # Letter hotkeys (c/n/u) MUST go through Windows VK keycode —
        # on Russian layout the C key produces keysym='Cyrillic_es', not
        # 'c', so a plain `<Key-c>` bind silently fails. VK keycode is
        # tied to the physical key, identical across layouts.
        # See python-tkinter-cyrillic.md for the full pattern.
        self.bind("<Left>",   lambda e: self._goto_relative(-1))
        self.bind("<Right>",  lambda e: self._goto_relative(+1))
        self.bind("<Up>",     lambda e: self._goto_relative(-10))
        self.bind("<Down>",   lambda e: self._goto_relative(+10))
        self.bind("<Delete>", lambda e: self._set_label(None))

        # Windows VK codes for the letter keys we use.
        VK_C, VK_N, VK_U = 67, 78, 85
        def _on_letter_key(e):
            # Skip if any modifier (Ctrl/Alt/Shift+letter) — labels are
            # bare-key only, modifier combos must pass through.
            if e.state & (0x4 | 0x20000):  # Control or Alt
                return
            if e.keycode == VK_C:
                self._set_label('cut');     return "break"
            if e.keycode == VK_N:
                self._set_label('not_cut'); return "break"
            if e.keycode == VK_U:
                self._set_label('unsure');  return "break"
            return None
        self.bind("<Key>", _on_letter_key)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        # Top toolbar
        tb = ttk.Frame(self, padding=4)
        tb.pack(fill=tk.X)
        ttk.Label(tb, text=f"Range: {self.start_frame}-{self.end_frame}  "
                            f"({self.end_frame - self.start_frame + 1} frames)",
                  font=("TkDefaultFont", 9, "bold")).pack(side=tk.LEFT, padx=8)
        ttk.Button(tb, text="Export CSV", command=self._export_csv).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tb, text="Import labels…",
                   command=self._import_labels_csv).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tb, text="MC2 measure",
                   command=self._measure_mc2).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tb, text="Auto-tune from labels",
                   command=self._auto_tune).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tb, text="Tune from scenes",
                   command=self._auto_tune_from_scenes).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tb, text="Tune from CSV files…",
                   command=self._auto_tune_from_csv).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tb, text="Clear all labels", command=self._clear_all_labels).pack(side=tk.RIGHT, padx=4)
        ttk.Button(tb, text="Fade-lora probe",
                   command=self._open_fade_lora).pack(side=tk.RIGHT, padx=4)
        self._lbl_progress = ttk.Label(tb, text="metrics: 0%")
        self._lbl_progress.pack(side=tk.RIGHT, padx=8)

        # Main paned: left = frame table, right = preview + metrics
        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # ── LEFT: Treeview table of all frames in range ──────────────────
        left = ttk.Frame(main)
        main.add(left, weight=2)

        cols = ("frame", "plagin", "gt", "ssim", "spread",
                "edge_diff", "dHist", "blkUV", "dLBP",
                "adaptH", "adaptL",
                "meanY", "t_ratio")
        self.tree = ttk.Treeview(left, columns=cols, show="headings",
                                 selectmode="browse", height=40,
                                 takefocus=0)   # keep hotkeys on Toplevel
        widths = {"frame": 70, "plagin": 50, "gt": 70, "ssim": 60,
                  "spread": 60, "edge_diff": 80, "dHist": 70,
                  "blkUV": 60, "dLBP": 60,
                  "adaptH": 55, "adaptL": 55,
                  "meanY": 60, "t_ratio": 70}
        labels = {"frame": "Frame", "plagin": "P-cut", "gt": "GT",
                  "ssim": "SSIM", "spread": "Spread",
                  "edge_diff": "EdgeΔ",  # absolute |edge_cur - edge_prev|
                  "dHist": "dHist",
                  "blkUV": "MaxBlkUV",   # max over 4×4 grid of UV histograms
                  "dLBP": "dLBP",         # LBP texture distance
                  "adaptH": "aHist",      # dHistY / median(prev 15) — v3.4 gate
                  "adaptL": "aLBP",       # dLBP  / median(prev 15)
                  "meanY": "meanY", "t_ratio": "t_ratio"}
        for c in cols:
            self.tree.heading(c, text=labels[c])
            self.tree.column(c, width=widths[c], anchor="center")
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ttk.Scrollbar(left, orient="vertical", command=self.tree.yview).pack(side=tk.LEFT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # ── RIGHT: prev/cur previews + label buttons + metrics ───────────
        right = ttk.Frame(main)
        main.add(right, weight=3)

        # Header
        self._lbl_frame_info = ttk.Label(right, text="", font=("TkDefaultFont", 11, "bold"))
        self._lbl_frame_info.pack(anchor="w", padx=4, pady=2)

        # Image panels
        imgs = ttk.Frame(right)
        imgs.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        prev_frm = ttk.LabelFrame(imgs, text="Previous (N-1)")
        prev_frm.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        cur_frm = ttk.LabelFrame(imgs, text="Current (N)")
        cur_frm.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        self.lbl_prev = ttk.Label(prev_frm)
        self.lbl_prev.pack(fill=tk.BOTH, expand=True)
        self.lbl_cur = ttk.Label(cur_frm)
        self.lbl_cur.pack(fill=tk.BOTH, expand=True)

        # Frame slider — fast jump to any position in the range.
        # Uses Scale with integer resolution; we suppress its callback
        # while updating from _show_frame to avoid recursion.
        slider_frm = ttk.Frame(right)
        slider_frm.pack(fill=tk.X, padx=4, pady=(4, 0))
        ttk.Label(slider_frm, text=str(self.start_frame),
                  width=8, anchor="w").pack(side=tk.LEFT)
        self.slider = ttk.Scale(
            slider_frm,
            from_=self.start_frame, to=self.end_frame,
            orient=tk.HORIZONTAL,
            command=self._on_slider_move,
            takefocus=0,   # don't steal keyboard focus on click —
                           # otherwise letter hotkeys (c/n/u) stop working
                           # after the operator drags the slider
        )
        self.slider.set(self.current_frame)
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        ttk.Label(slider_frm, text=str(self.end_frame),
                  width=8, anchor="e").pack(side=tk.LEFT)

        # Metrics panel
        met_frm = ttk.LabelFrame(right, text="Metrics")
        met_frm.pack(fill=tk.X, padx=4, pady=2)
        self.lbl_metrics = ttk.Label(met_frm, text="loading…",
                                     font=("Consolas", 9), justify=tk.LEFT)
        self.lbl_metrics.pack(anchor="w", padx=4, pady=2)

        # Label buttons
        btn_frm = ttk.Frame(right)
        btn_frm.pack(fill=tk.X, padx=4, pady=4)
        self.btn_cut = tk.Button(btn_frm, text="CUT (c)", width=14,
                                 command=lambda: self._set_label('cut'),
                                 bg="#4caf50", fg="white", font=("TkDefaultFont", 10, "bold"))
        self.btn_cut.pack(side=tk.LEFT, padx=2)
        self.btn_notcut = tk.Button(btn_frm, text="NOT CUT (n)", width=14,
                                    command=lambda: self._set_label('not_cut'),
                                    bg="#f44336", fg="white", font=("TkDefaultFont", 10, "bold"))
        self.btn_notcut.pack(side=tk.LEFT, padx=2)
        self.btn_unsure = tk.Button(btn_frm, text="UNSURE (u)", width=14,
                                    command=lambda: self._set_label('unsure'),
                                    bg="#9e9e9e", fg="white", font=("TkDefaultFont", 10, "bold"))
        self.btn_unsure.pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frm, text="Clear (Del)",
                   command=lambda: self._set_label(None)).pack(side=tk.LEFT, padx=8)

        # Nav
        nav = ttk.Frame(right)
        nav.pack(fill=tk.X, padx=4, pady=4)
        ttk.Button(nav, text="◄ ◄  -10 (↑)", command=lambda: self._goto_relative(-10)).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="◄  -1 (←)",   command=lambda: self._goto_relative(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="+1 (→) ►",    command=lambda: self._goto_relative(+1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="+10 (↓) ► ►", command=lambda: self._goto_relative(+10)).pack(side=tk.LEFT, padx=2)

    def _open_fade_lora(self):
        """Шаг 1 фейд-лоры: проба разделимости на эмбеддинге по меткам GT.
        Ничего не меняет в scenes.txt — только измеряет, разделяет ли ось
        фейды этого фильма (см. fade_lora.py)."""
        if not HAS_FADELORA:
            messagebox.showerror(
                "Fade-lora",
                "Модуль fade_lora.py не найден рядом со scenes_review.py.",
                parent=self)
            return
        if not getattr(fade_lora, "HAS_TORCH", False):
            messagebox.showerror(
                "Fade-lora",
                "Нужен PyTorch (CUDA-сборка):  pip install torch\n"
                "Первый запуск скачает веса DINOv2 ViT-S/14 (~85 МБ).",
                parent=self)
            return
        fade_lora.FadeLoraProbeDialog(self)

    def _populate_table(self):
        for n in range(self.start_frame, self.end_frame + 1):
            plagin = "■" if n in self.scenes_set else ""
            self.tree.insert("", "end", iid=str(n),
                             values=(n, plagin, "", "", "", "", "", "", "", "", ""))

    def _row_color_tag(self, n):
        gt = self.gt_labels.get(n)
        is_plagin = n in self.scenes_set
        if gt == 'cut' and is_plagin:        return "ok_cut"
        if gt == 'cut' and not is_plagin:    return "fn"
        if gt == 'not_cut' and is_plagin:    return "fp"
        if gt == 'not_cut':                  return "ok_notcut"
        if gt == 'unsure':                   return "unsure"
        return ""

    def _adapt_ratios(self, n, window=15):
        """v3.4 adaptive-gate ratios from the session metric cache:
        dHistY(n) / median(dHistY of prev `window` frames), same for
        dLBP. Backward window mirrors the plugin. Metrics fill
        sequentially start→end, so by the time frame n renders its
        background is already cached. Returns (None, None) when the
        background window is empty."""
        m = self.metrics.get(n)
        if not m or m.get('dHistY') is None:
            return None, None
        bh, bl = [], []
        for j in range(max(self.start_frame, n - window), n):
            mj = self.metrics.get(j)
            if mj and mj.get('dHistY') is not None:
                bh.append(mj.get('dHistY') or 0)
                bl.append(mj.get('dLBP') or 0)
        if not bh:
            return None, None
        bh.sort(); bl.sort()
        k = len(bh)
        med_h = bh[k // 2] if k % 2 else (bh[k//2 - 1] + bh[k//2]) / 2
        med_l = bl[k // 2] if k % 2 else (bl[k//2 - 1] + bl[k//2]) / 2
        return ((m.get('dHistY') or 0) / max(med_h, 1.0),
                (m.get('dLBP') or 0) / max(med_l, 1.0))

    def _refresh_row(self, n):
        m = self.metrics.get(n, {})
        ssim = m.get('ssim', '')
        spread = m.get('spread', '')
        # Absolute Δ edge mass — cleaner diagnostic than relative %.
        # Real cut: structural rebuild → large |Δ|.
        # Camera motion / overlay: edge mass drifts only slightly.
        ed = m.get('edge_diff', '')
        edge_diff = str(ed) if ed != '' else ''
        dHist = m.get('dHistY', 0) + m.get('dHistUV', 0) if m else ''
        blkUV = m.get('max_block_uv', '')
        dLBP = m.get('dLBP', '')
        meanY = m.get('meanY', '')
        t_ratio = m.get('t_ratio', '')
        rh, rl = self._adapt_ratios(n)
        adaptH = f"{rh:.1f}" if rh is not None else ''
        adaptL = f"{rl:.1f}" if rl is not None else ''
        plagin = "■" if n in self.scenes_set else ""
        gt = {'cut': 'CUT', 'not_cut': 'NOT', 'unsure': '?',
              None: ''}.get(self.gt_labels.get(n), '')
        self.tree.item(str(n), values=(n, plagin, gt, ssim, spread,
                                       edge_diff, dHist, blkUV, dLBP,
                                       adaptH, adaptL,
                                       meanY, t_ratio))
        # Tags for color
        tag = self._row_color_tag(n)
        if tag:
            self.tree.item(str(n), tags=(tag,))
        # Configure tag colors (idempotent)
        self.tree.tag_configure("ok_cut",     background="#c8e6c9")
        self.tree.tag_configure("ok_notcut",  background="#e0e0e0")
        self.tree.tag_configure("fp",         background="#ffcdd2")
        self.tree.tag_configure("fn",         background="#ffe082")
        self.tree.tag_configure("unsure",     background="#f0f0f0")

    def _on_tree_select(self, event):
        sel = self.tree.selection()
        if sel:
            try:
                n = int(sel[0])
                if n != self.current_frame:
                    self._show_frame(n)
            except ValueError:
                pass

    def _goto_relative(self, delta):
        # Any manual nav cancels a pending auto-advance — so finger-on-arrow
        # immediately after a label keeps you in control of the cursor.
        self._cancel_pending_auto_advance()

        new_frame = self.current_frame + delta
        # Hard clamp at both ends — no wrap-around. If we're already at
        # the boundary and the operator hits the same arrow again, nothing
        # happens (no jump to start, no audible bell).
        if new_frame < self.start_frame:
            new_frame = self.start_frame
        elif new_frame > self.end_frame:
            new_frame = self.end_frame
        if new_frame == self.current_frame:
            return
        self._show_frame(new_frame)

    def _on_slider_move(self, value):
        # ttk.Scale gives float string. Ignore programmatic updates.
        if self._suppress_scrollbar:
            return
        try:
            n = int(float(value))
        except (TypeError, ValueError):
            return
        n = max(self.start_frame, min(self.end_frame, n))
        if n != self.current_frame:
            self._cancel_pending_auto_advance()
            self._show_frame(n)

    def _cancel_pending_auto_advance(self):
        if self._auto_advance_after is not None:
            try:
                self.after_cancel(self._auto_advance_after)
            except Exception:
                pass
            self._auto_advance_after = None

    def _show_frame(self, n):
        self.current_frame = n
        # Show prev/cur images
        img_cur  = self.video.get_frame(n)
        img_prev = self.video.get_frame(max(0, n - 1))

        if img_prev:
            disp = fit_image(img_prev, 600, 400)
            self._tk_prev = ImageTk.PhotoImage(disp)
            self.lbl_prev.config(image=self._tk_prev)
        if img_cur:
            disp = fit_image(img_cur, 600, 400)
            self._tk_cur = ImageTk.PhotoImage(disp)
            self.lbl_cur.config(image=self._tk_cur)

        # Sync slider position without re-triggering its callback.
        self._suppress_scrollbar = True
        try:
            self.slider.set(n)
        finally:
            self._suppress_scrollbar = False

        # Header
        plagin = " ■ PLAGIN-CUT" if n in self.scenes_set else ""
        gt = self.gt_labels.get(n)
        gt_str = f"  GT: {gt.upper()}" if gt else "  (unlabeled)"
        self._lbl_frame_info.config(text=f"Frame {n}{plagin}{gt_str}")

        # Metrics text — посчитать по требованию, если фоновый свип ещё не
        # дошёл до этого кадра, чтобы навигация всегда давала метрики текущего
        # кадра сразу (один кадр дёшев), а не «still loading…».
        if n not in self.metrics and n > 0:
            self.metrics[n] = self._compute_metrics(n)
            self._refresh_row(n)
        m = self.metrics.get(n)
        if m:
            e_cur  = m.get('edge_cur', 0)
            e_prev = m.get('edge_prev', 0)
            e_diff = m.get('edge_diff', 0)
            e_pct  = ''
            if max(e_cur, e_prev) > 0:
                e_pct = f"{abs(e_cur - e_prev) * 100 // max(e_cur, e_prev)}%"
            txt = (
                f"SSIM={m.get('ssim','?'):>5}  t_ratio={m.get('t_ratio','?'):>5}  "
                f"spatial_spread={m.get('spread','?'):>5} (per-mil)\n"
                f"dHistY={m.get('dHistY','?'):>5}  dHistUV={m.get('dHistUV','?'):>5}  "
                f"max_blkUV={m.get('max_block_uv','?'):>5}  "
                f"mean_blkUV={m.get('mean_block_uv','?'):>5}  "
                f"dLBP={m.get('dLBP','?'):>4}\n"
                f"dMeanY={m.get('dMeanY','?'):>4}  meanY={m.get('meanY','?'):>3}  "
                f"edge_cur={e_cur:>7}  edge_prev={e_prev:>7}  "
                f"|Δ|={e_diff:>6} ({e_pct})"
            )
        else:
            txt = "Metrics still loading…"
        self.lbl_metrics.config(text=txt)

        # Highlight in tree — but DON'T let the Treeview steal keyboard
        # focus, otherwise its built-in arrow-key handling kicks in
        # (which can move the selection past the visual cursor and feel
        # like a wrap). Keep focus on the Toplevel.
        self.tree.selection_set(str(n))
        self.tree.see(str(n))
        self.focus_set()

    def _set_label(self, label):
        n = self.current_frame
        if label is None:
            self.gt_labels.pop(n, None)
        else:
            self.gt_labels[n] = label
        self._refresh_row(n)

        # Delayed auto-advance: schedule a +1 jump in 2 seconds, BUT cancel
        # the schedule the moment the operator presses any nav key (←/→/↑/↓
        # or moves the slider). This way: tap 'c' on a cut → see the green
        # row in the tree, evaluate, then either let the cursor advance on
        # its own (you waited) or steer with arrows (you didn't).
        # Always cancel any prior pending advance first — labelling a
        # second frame within 2s shouldn't double-fire.
        self._cancel_pending_auto_advance()
        if label is not None and n < self.end_frame:
            self._auto_advance_after = self.after(
                self._auto_advance_delay_ms,
                lambda anchor=n: self._fire_auto_advance(anchor)
            )

    def _fire_auto_advance(self, anchor_frame):
        """Auto-advance fires only if the operator stayed on the labelled
        frame for the whole delay. If they navigated away, the schedule
        was cancelled in _goto_relative / _on_slider_move."""
        self._auto_advance_after = None
        if not self.winfo_exists():
            return  # window destroyed while timer was pending
        if self.current_frame != anchor_frame:
            return  # operator moved — silently abort
        if self.current_frame >= self.end_frame:
            return  # at the end — no wrap-around
        self._show_frame(self.current_frame + 1)

    def _clear_all_labels(self):
        if not messagebox.askyesno("Clear labels", "Remove ALL ground-truth labels?"):
            return
        self.gt_labels.clear()
        for n in range(self.start_frame, self.end_frame + 1):
            self._refresh_row(n)

    # ──────────────────────────────────────────────────────────────────
    #  Auto-tune
    # ──────────────────────────────────────────────────────────────────

    def _auto_tune_from_scenes(self):
        """Tune straight from the scene list — NO C/N hand-labeling.

        Premise: over a range the operator has walked and corrected, the
        scene list IS the ground truth. Every frame is therefore known —
        a frame ON a boundary is a real cut (positive C), every OTHER
        frame in the range is a non-cut (negative N). C and N are DERIVED
        from the boundaries, not typed in: the operator only places
        scenes, this builds both classes and runs the same coordinate
        descent / F-beta as the hand-label path.

        Universe = every frame in [start_frame, end_frame] that has
        metrics. Positives = those that are boundaries; negatives = all
        the rest. tune_simulate replays the decision rule over this
        universe; a frame where the rule fires but no boundary exists is
        a false positive, a boundary the rule misses is a false
        negative — exactly the FP/FN the score needs, with zero
        hand-labeling. (Trivial far-from-cut frames the detector would
        never propose only sit in the negative pool harmlessly; they
        don't bias precision because the rule won't fire on them.)"""
        lo, hi = self.start_frame, self.end_frame
        # Live scene list from the reviewer — self.scenes_set is a
        # snapshot taken when the datasheet opened and does not follow
        # edits made in the main window afterwards.
        live = set(getattr(self.parent, 'scenes', None) or self.scenes_set)
        rows = []
        for n in range(lo, hi + 1):
            m = self.metrics.get(n)
            if not m or m.get('ssim') is None:
                continue
            row = dict(m)
            row['frame'] = n
            row['source'] = ''
            row['gt_label'] = 'cut' if n in live else 'not_cut'
            rows.append(row)
        pos = sum(1 for r in rows if r['gt_label'] == 'cut')
        neg = sum(1 for r in rows if r['gt_label'] == 'not_cut')
        if pos < 1:
            messagebox.showwarning(
                "Tune from scenes",
                f"No scene boundaries in range {lo}-{hi}.\n"
                f"Place the real cuts first, then tune.")
            return
        if neg < 1:
            messagebox.showwarning(
                "Tune from scenes",
                "Range contains only boundaries — no negative frames "
                "to learn the ceiling from.")
            return
        # Metrics must cover the whole range, or negatives are
        # under-counted and precision is overstated.
        no_metrics = sum(1 for n in range(lo, hi + 1)
                         if not self.metrics.get(n)
                         or self.metrics[n].get('ssim') is None)
        if no_metrics:
            if not messagebox.askyesno(
                    "Tune from scenes",
                    f"{no_metrics} frames in range have no metrics yet "
                    f"(background computation may still be running).\n\n"
                    f"Tuning now uses only the {len(rows)} frames that "
                    f"do — precision may be optimistic. Proceed anyway?"):
                return
        self._run_tuner_on_rows(
            rows,
            source_note=f"from scenes: {pos} boundaries (C) + "
                        f"{neg} non-boundary frames (N), range {lo}-{hi}")

    def _auto_tune(self):
        """Run coordinate descent on labelled rows; show results in a
        modal-ish Toplevel. User can apply tuned params to the next
        Analysis dialog with one click."""
        # Sanity: F-beta needs at least one example of EACH class —
        # one C to define recall's denominator, one N to define
        # precision's. Below that the score divides by zero. There is no
        # deeper requirement: given even a single C and a single N the
        # coordinate descent has a well-posed target (N teaches the
        # ceiling — ssim up / hist down; C teaches the floor). The old
        # ≥5-cut bar was an arbitrary round number, removed.
        cuts = sum(1 for n, lbl in self.gt_labels.items()
                   if lbl == 'cut' and self.start_frame <= n <= self.end_frame)
        not_cuts = sum(1 for n, lbl in self.gt_labels.items()
                       if lbl == 'not_cut' and self.start_frame <= n <= self.end_frame)
        if cuts < 1 or not_cuts < 1:
            messagebox.showwarning(
                "Insufficient labels",
                f"Need ≥1 'cut' AND ≥1 'not_cut' (F-beta is undefined "
                f"without an example of each class).\n"
                f"Currently: cut={cuts}, not_cut={not_cuts}.\n\n"
                f"Walk the range, label real cuts with C and false "
                f"positives with N, then try again.")
            return

        # Need metrics computed for all labelled frames at minimum.
        missing = [n for n in self.gt_labels
                   if self.start_frame <= n <= self.end_frame
                   and self.gt_labels[n] in ('cut', 'not_cut')
                   and n not in self.metrics]
        if missing:
            messagebox.showinfo(
                "Wait for metrics",
                f"{len(missing)} labelled frames don't have metrics yet. "
                f"Metric computation runs in background — wait until "
                f"'metrics: 100%' in toolbar, then retry.")
            return

        # If metrics are incomplete for the REST of the range, warn but
        # allow: best-in-window in the simulation sees fewer competing
        # candidates than the real plugin would, so the tuned params may
        # shift slightly once metrics are complete. Operator can proceed
        # for a quick estimate or wait for the full set.
        total = self.end_frame - self.start_frame + 1
        have = sum(1 for n in range(self.start_frame, self.end_frame + 1)
                   if n in self.metrics)
        if have < total:
            if not messagebox.askyesno(
                    "Metrics incomplete",
                    f"Metrics computed for {have}/{total} frames in range. "
                    f"Best-in-window simulation will be slightly off until "
                    f"all metrics are ready.\n\nRun tuning anyway?"):
                return

        # Build row dicts for the tuner. Include EVERY frame in range
        # (even unlabelled) so best-in-window selection sees the full
        # candidate set; the scorer ignores unlabelled rows.
        rows = []
        for n in range(self.start_frame, self.end_frame + 1):
            m = self.metrics.get(n, {})
            if not m:
                continue
            rows.append({
                'frame': n,
                'gt_label': self.gt_labels.get(n, ''),
                'ssim': m.get('ssim'),
                't_ratio': m.get('t_ratio'),
                'spread': m.get('spread'),
                'dHistY': m.get('dHistY'),
                'dHistUV': m.get('dHistUV'),
                'max_block_uv': m.get('max_block_uv'),
                'mean_block_uv': m.get('mean_block_uv'),
                'dLBP': m.get('dLBP'),
                'dMeanY': m.get('dMeanY'),
                'meanY': m.get('meanY'),
                'edge_cur': m.get('edge_cur'),
                'edge_prev': m.get('edge_prev'),
                # ssim_mc not available from Python-side metrics — leave
                # absent so the tuner doesn't apply motion gate.
            })

        self._run_tuner_on_rows(rows)

    def _auto_tune_from_csv(self):
        """Load one or more DebugDatasheet-exported CSV files from disk
        and run the tuner on their combined rows. Lets the operator
        calibrate from several labelled ranges at once (reduces overfit
        vs a single open range), without going through the CLI."""
        paths = filedialog.askopenfilenames(
            title="Select labelled CSV file(s) to tune from",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not paths:
            return

        rows = []
        bad = []
        for fi, p in enumerate(paths):
            try:
                with open(p, newline='', encoding='utf-8-sig',
                          errors='replace') as f:
                    rdr = csv.DictReader(f)
                    file_rows = 0
                    for r in rdr:
                        def gv(k):
                            v = r.get(k, '')
                            if v in ('', None, 'None'):
                                return None
                            try:
                                return int(v)
                            except ValueError:
                                return None
                        frame = gv('frame')
                        if frame is None:
                            continue
                        rows.append({
                            # Offset frame by file index so frames from
                            # different CSVs (possibly overlapping numbers)
                            # don't collide in best-in-window selection.
                            'frame': frame + 10_000_000 * fi,
                            'gt_label': r.get('gt_label', '') or '',
                            'ssim': gv('ssim'),
                            't_ratio': gv('t_ratio'),
                            'spread': gv('spread'),
                            'dHistY': gv('dHistY'),
                            'dHistUV': gv('dHistUV'),
                            'max_block_uv': gv('max_block_uv'),
                            'mean_block_uv': gv('mean_block_uv'),
                            'dLBP': gv('dLBP'),
                            'dMeanY': gv('dMeanY'),
                            'meanY': gv('meanY'),
                            'edge_cur': gv('edge_mass_cur'),
                            'edge_prev': gv('edge_mass_prev'),
                            'ssim_mc_b': gv('ssim_mc_b'),
                            'ssim_mc_f': gv('ssim_mc_f'),
                            'ssim_mc2': (getattr(self, '_mc2_res', None)
                                         or {}).get(n),
                        })
                        file_rows += 1
                    if file_rows == 0:
                        bad.append(os.path.basename(p))
            except Exception as exc:
                bad.append(f"{os.path.basename(p)} ({exc})")

        if bad:
            messagebox.showwarning(
                "Some files skipped",
                "Couldn't read rows from:\n" + "\n".join(bad))
        if not rows:
            messagebox.showerror("No data",
                "No usable rows found in the selected CSV file(s).")
            return

        # Sanity: one of each class (see _auto_tune — F-beta is undefined
        # otherwise; no deeper requirement).
        cuts = sum(1 for r in rows if r['gt_label'] == 'cut')
        notc = sum(1 for r in rows if r['gt_label'] == 'not_cut')
        if cuts < 1 or notc < 1:
            messagebox.showwarning(
                "Insufficient labels",
                f"Loaded {len(rows)} rows but only cut={cuts}, "
                f"not_cut={notc}.\nNeed ≥1 'cut' AND ≥1 'not_cut' "
                f"(check the gt_label column is filled).")
            return

        self._run_tuner_on_rows(
            rows,
            source_note=f"{len(paths)} CSV file(s), "
                        f"{cuts} cuts + {notc} not_cuts")

    def _run_tuner_on_rows(self, rows, source_note=None):
        """Shared tail: run coordinate descent on prepared rows and show
        the AutoTuneResults window. Used by both _auto_tune (current
        session) and _auto_tune_from_csv (disk files)."""
        prog = tk.Toplevel(self)
        prog.title("Auto-tune in progress")
        prog.geometry("440x110")
        prog.transient(self)
        msg = "Running coordinate descent…\n(F-beta=0.5, precision-weighted)"
        if source_note:
            msg += f"\n{source_note}"
        ttk.Label(prog, text=msg,
                  font=("TkDefaultFont", 10)).pack(pady=10)
        prog_label = ttk.Label(prog, text="starting…")
        prog_label.pack(pady=4)
        prog.update()

        def cb(m):
            prog_label.config(text=m)
            prog.update()

        try:
            best_params, best_score, history = tune_coordinate_descent(
                rows, beta=0.5, max_iter=5, progress_callback=cb)
            base_score, base_tp, base_fp, base_fn = tune_score(
                rows, tune_simulate(rows, DEFAULT_TUNE_PARAMS), 0.5)
            best_full = tune_simulate(rows, best_params)
            best_score2, best_tp, best_fp, best_fn = tune_score(
                rows, best_full, 0.5)
        finally:
            prog.destroy()

        AutoTuneResults(self, best_params, best_score2,
                        base_score, base_tp, base_fp, base_fn,
                        best_tp, best_fp, best_fn,
                        history, rows, best_full)

    def _compute_all_metrics_bg(self):
        """Фоновый дозаполнитель метрик. Раньше был синхронный for по всему
        диапазону: update_idletasks() перерисовывал картинку, но ВВОД не
        обрабатывал — на большом диапазоне окно висло, а прогресс тикал
        целыми процентами (1% огромного диапазона = тысячи тяжёлых кадров →
        визуально «стоит на 1%»). Теперь — чанками через after(): между
        чанками событийный цикл крутится, окно отзывчиво (навигация, метки,
        закрытие), прогресс идёт плавно. Текущий кадр считается по требованию
        в _show_frame, так что ждать свип, чтобы увидеть метрики, не нужно."""
        self._metrics_seq = list(range(self.start_frame, self.end_frame + 1))
        self._metrics_i = 0
        self._metrics_total = len(self._metrics_seq)
        self._metrics_cancel = False
        self._metrics_after = None
        self._metrics_chunk()

    def _metrics_chunk(self):
        if getattr(self, "_metrics_cancel", False) or not self.winfo_exists():
            return
        CHUNK = 24
        end = min(self._metrics_i + CHUNK, self._metrics_total)
        for k in range(self._metrics_i, end):
            n = self._metrics_seq[k]
            if n not in self.metrics:
                self.metrics[n] = self._compute_metrics(n)
                self._refresh_row(n)
                if n == self.current_frame:
                    self._show_frame(n)   # refresh metrics panel
        self._metrics_i = end
        pct = self._metrics_i * 100 // max(1, self._metrics_total)
        self._lbl_progress.config(text=f"metrics: {pct}%")
        if self._metrics_i < self._metrics_total:
            # after(1) — отдать управление событийному циклу между чанками
            self._metrics_after = self.after(1, self._metrics_chunk)
        else:
            self._metrics_after = None

    def _frame_hists(self, n):
        """(h_y, npix_y, h_uv, npix_uv) for frame n — thumb-Y histogram
        (160x120) and full-res 16x16 UV histogram, same construction as
        in _compute_metrics. Cached: lag-k metrics (dHistY2/Y3/UV2)
        request histograms of n-2/n-3, which during the sequential fill
        are already computed for the dHistY of those frames; the cache
        turns that into a lookup instead of a frame re-decode."""
        cache = getattr(self, '_hist_cache', None)
        if cache is None:
            cache = self._hist_cache = {}
        if n in cache:
            return cache[n]
        img = self.video.get_frame(n) if n >= 0 else None
        if not img:
            return None
        a = np.asarray(img.convert('L').resize((160, 120), Image.BILINEAR),
                       dtype=np.uint8)
        h_y, _ = np.histogram(a, bins=256, range=(0, 256))
        rgb = np.asarray(img.convert('RGB'), dtype=np.int32)
        u = ((-38 * rgb[:,:,0] - 74 * rgb[:,:,1] + 112 * rgb[:,:,2]) >> 8) + 128
        v = ((112 * rgb[:,:,0] - 94 * rgb[:,:,1] - 18 * rgb[:,:,2]) >> 8) + 128
        u = np.clip(u, 0, 255).astype(np.uint8)
        v = np.clip(v, 0, 255).astype(np.uint8)
        idx = (u >> 4).astype(np.int32) * 16 + (v >> 4).astype(np.int32)
        h_uv = np.bincount(idx.ravel(), minlength=256)
        out = (h_y, a.size, h_uv, idx.size)
        if len(cache) > 600:
            cache.clear()
        cache[n] = out
        return out

    def _compute_metrics(self, n):
        """Per-frame metric computation, all in Python via PIL/numpy.
        Mirrors plagin's calculation in spirit (downscale 160x120 luma,
        BT.601 expansion, 3x3 blur), but is independent — recomputed
        even for non-cut frames."""
        if n <= 0:
            return {}
        img_cur  = self.video.get_frame(n)
        img_prev = self.video.get_frame(n - 1)
        if not img_cur or not img_prev:
            return {}

        DS = (160, 120)
        small_cur  = img_cur.convert('L').resize(DS, Image.BILINEAR)
        small_prev = img_prev.convert('L').resize(DS, Image.BILINEAR)
        a_cur  = np.asarray(small_cur,  dtype=np.uint8)
        a_prev = np.asarray(small_prev, dtype=np.uint8)

        # SSIM-like: mu, var, cov, then SSIM formula
        af = a_cur.astype(np.float64)
        bf = a_prev.astype(np.float64)
        mu_a = af.mean(); mu_b = bf.mean()
        var_a = af.var(); var_b = bf.var()
        cov = ((af - mu_a) * (bf - mu_b)).mean()
        C1 = 6.5025; C2 = 58.5225
        num = (2*mu_a*mu_b + C1) * (2*cov + C2)
        den = (mu_a**2 + mu_b**2 + C1) * (var_a + var_b + C2)
        ssim = int((num / den if den > 0 else 0) * 1000)

        # dHistY / dHistUV (Y from grayscale, UV from RGB->channel split)
        h_cur_y, _  = np.histogram(a_cur,  bins=256, range=(0, 256))
        h_prev_y, _ = np.histogram(a_prev, bins=256, range=(0, 256))
        npix = a_cur.size
        dHistY = int(np.abs(h_cur_y - h_prev_y).sum() * 1000 / npix)

        # UV histogram — built on full-res RGB (PIL gives full image), so
        # MUST normalise by full-res pixel count, not by thumb size.
        # Previous version mistakenly divided by (npix//4) where npix is the
        # 160×120 thumbnail size (=4800 UV samples), but the histogram itself
        # was accumulated over millions of pixels — giving values ~60× too
        # large and mismatching the plugin's scale (plugin: 0..2000 max).
        # Now: divide by actual idx_cur.size, putting Python output on the
        # same scale as plugin's hist_L1 output.
        rgb_cur  = np.asarray(img_cur.convert('RGB'), dtype=np.int32)
        rgb_prev = np.asarray(img_prev.convert('RGB'), dtype=np.int32)
        # Approx YCbCr via simple matrix (BT.601). Note: this still differs
        # from plugin's raw YV12 U/V planes (plugin reads decoder bytes
        # directly, no RGB round-trip), but at least the magnitudes now
        # align — both produce values in the same 0..2000 range.
        u_cur = ((-38 * rgb_cur[:,:,0] - 74 * rgb_cur[:,:,1] + 112 * rgb_cur[:,:,2]) >> 8) + 128
        v_cur = ((112 * rgb_cur[:,:,0] - 94 * rgb_cur[:,:,1] - 18 * rgb_cur[:,:,2]) >> 8) + 128
        u_prev = ((-38 * rgb_prev[:,:,0] - 74 * rgb_prev[:,:,1] + 112 * rgb_prev[:,:,2]) >> 8) + 128
        v_prev = ((112 * rgb_prev[:,:,0] - 94 * rgb_prev[:,:,1] - 18 * rgb_prev[:,:,2]) >> 8) + 128
        u_cur = np.clip(u_cur, 0, 255).astype(np.uint8)
        v_cur = np.clip(v_cur, 0, 255).astype(np.uint8)
        u_prev = np.clip(u_prev, 0, 255).astype(np.uint8)
        v_prev = np.clip(v_prev, 0, 255).astype(np.uint8)
        # 16x16 2D bins
        idx_cur  = (u_cur >> 4).astype(np.int32) * 16 + (v_cur >> 4).astype(np.int32)
        idx_prev = (u_prev >> 4).astype(np.int32) * 16 + (v_prev >> 4).astype(np.int32)
        h_cur_uv  = np.bincount(idx_cur.ravel(),  minlength=256)
        h_prev_uv = np.bincount(idx_prev.ravel(), minlength=256)
        total_uv = idx_cur.size  # full-res pixel count of the source image
        dHistUV = int(np.abs(h_cur_uv - h_prev_uv).sum() * 1000 / total_uv) \
                  if total_uv > 0 else 0

        # Block-based UV — same idea as plugin's BLK_X×BLK_Y grid (4×4 by
        # default). Splits the frame into 16 regions, computes UV histogram
        # diff for each, returns max and mean. Catches local palette
        # cuts that the global histogram averages out.
        BLK = 4  # mirror plugin's BLK_X = BLK_Y = 4
        H, W = idx_cur.shape
        max_block_uv = 0
        sum_block_uv = 0
        block_count = 0
        for by in range(BLK):
            y0 = by * H // BLK
            y1 = (by + 1) * H // BLK
            for bx in range(BLK):
                x0 = bx * W // BLK
                x1 = (bx + 1) * W // BLK
                blk_cur  = idx_cur[y0:y1, x0:x1].ravel()
                blk_prev = idx_prev[y0:y1, x0:x1].ravel()
                if blk_cur.size < 64:
                    continue
                hc = np.bincount(blk_cur,  minlength=256)
                hp = np.bincount(blk_prev, minlength=256)
                d = int(np.abs(hc - hp).sum() * 1000 / blk_cur.size)
                if d > max_block_uv:
                    max_block_uv = d
                sum_block_uv += d
                block_count += 1
        mean_block_uv = sum_block_uv // block_count if block_count else 0

        # meanY, dMeanY
        meanY = int(a_cur.mean())
        meanY_prev = int(a_prev.mean())
        dMeanY = abs(meanY - meanY_prev)

        # t_ratio (current MAE / prev pair MAE)
        mae_cur = int(np.abs(af - bf).mean())
        if n >= 2:
            img_prev2 = self.video.get_frame(n - 2)
            if img_prev2:
                a_prev2 = np.asarray(img_prev2.convert('L').resize(DS, Image.BILINEAR), dtype=np.uint8)
                mae_prev = int(np.abs(a_prev.astype(np.int32) - a_prev2.astype(np.int32)).mean())
                t_ratio = int(mae_cur / mae_prev * 100) if mae_prev > 0 else mae_cur * 100
            else:
                t_ratio = mae_cur * 100
        else:
            t_ratio = mae_cur * 100

        # spatial_spread (% pixels with |diff| > 30) — same threshold as plagin
        diff = np.abs(af - bf)
        spread = int((diff > 30).sum() * 1000 / diff.size)

        # edge_mass: |gx|+|gy| Sobel-like sum
        gx_cur  = np.abs(np.diff(a_cur.astype(np.int32),  axis=1)).sum()
        gy_cur  = np.abs(np.diff(a_cur.astype(np.int32),  axis=0)).sum()
        gx_prev = np.abs(np.diff(a_prev.astype(np.int32), axis=1)).sum()
        gy_prev = np.abs(np.diff(a_prev.astype(np.int32), axis=0)).sum()
        edge_cur  = int(gx_cur + gy_cur)
        edge_prev = int(gx_prev + gy_prev)
        edge_diff = abs(edge_cur - edge_prev)  # absolute Δ — proxy for
                                                # structural rebuild on cut
                                                # (relative %% is fragile
                                                # on dark / textured scenes)

        # LBP (Local Binary Pattern) histogram — texture descriptor
        # invariant to monotonic illumination changes. Each interior pixel
        # produces an 8-bit code by comparing it to its 8 neighbours
        # (≥center → bit 1). Histogram of these codes characterises the
        # texture distribution. Mirror plugin's compute_lbp_histogram.
        def _lbp_hist(arr):
            c = arr[1:-1, 1:-1]
            code = np.zeros(c.shape, dtype=np.uint8)
            code |= (arr[ :-2,  :-2] >= c).astype(np.uint8) << 0
            code |= (arr[ :-2, 1:-1] >= c).astype(np.uint8) << 1
            code |= (arr[ :-2, 2:  ] >= c).astype(np.uint8) << 2
            code |= (arr[1:-1,  :-2] >= c).astype(np.uint8) << 3
            code |= (arr[1:-1, 2:  ] >= c).astype(np.uint8) << 4
            code |= (arr[2:  ,  :-2] >= c).astype(np.uint8) << 5
            code |= (arr[2:  , 1:-1] >= c).astype(np.uint8) << 6
            code |= (arr[2:  , 2:  ] >= c).astype(np.uint8) << 7
            return np.bincount(code.ravel(), minlength=256), code.size

        h_cur_lbp,  npix_lbp_cur  = _lbp_hist(a_cur)
        h_prev_lbp, npix_lbp_prev = _lbp_hist(a_prev)
        if npix_lbp_cur > 0:
            dLBP = int(np.abs(h_cur_lbp - h_prev_lbp).sum() * 1000 / npix_lbp_cur)
        else:
            dLBP = 0

        # Lag-k palette-return metrics. NEGATIVE RESULT (validated on
        # relabeled 7642-8596): flicker FP do NOT return to the n-2
        # palette — sparks/motion ride on top of the oscillation, global
        # histograms differ every frame. ret2 TP 0.81-1.01 vs FP
        # 0.79-1.11, full overlap. Kept for export/recheck on other
        # material, NOT a gate axis.
        dHistY2 = dHistY3 = dHistUV2 = ''
        cur_h = self._frame_hists(n)
        if cur_h is not None:
            h_y_c, np_y, h_uv_c, np_uv = cur_h
            p2 = self._frame_hists(n - 2) if n >= 2 else None
            if p2 is not None:
                dHistY2 = int(np.abs(h_y_c - p2[0]).sum() * 1000 / np_y)
                dHistUV2 = int(np.abs(h_uv_c - p2[2]).sum() * 1000
                               / max(np_uv, 1))
            p3 = self._frame_hists(n - 3) if n >= 3 else None
            if p3 is not None:
                dHistY3 = int(np.abs(h_y_c - p3[0]).sum() * 1000 / np_y)

        # Lag-k structural similarity (validation axis #2 for the
        # flicker residue). Global histograms are wrecked by sparks, but
        # the STRUCTURE of the underlying scene persists: at a flicker
        # FP, frame n-2 is the same scene in the same lighting state →
        # ssim2 should stay high; at a real cut n-2 is the old scene →
        # ssim2 as low as ssim. ssim3 covers period-3 strobing.
        def _ssim_thumb(x, y):
            xf = x.astype(np.float64); yf = y.astype(np.float64)
            mx, my = xf.mean(), yf.mean()
            vx, vy = xf.var(), yf.var()
            cxy = ((xf - mx) * (yf - my)).mean()
            num_ = (2*mx*my + 6.5025) * (2*cxy + 58.5225)
            den_ = (mx**2 + my**2 + 6.5025) * (vx + vy + 58.5225)
            return int((num_ / den_ if den_ > 0 else 0) * 1000)

        ssim2 = ssim3 = ''
        img_p2 = self.video.get_frame(n - 2) if n >= 2 else None
        if img_p2:
            a_p2 = np.asarray(img_p2.convert('L').resize(DS, Image.BILINEAR),
                              dtype=np.uint8)
            ssim2 = _ssim_thumb(a_cur, a_p2)
        img_p3 = self.video.get_frame(n - 3) if n >= 3 else None
        if img_p3:
            a_p3 = np.asarray(img_p3.convert('L').resize(DS, Image.BILINEAR),
                              dtype=np.uint8)
            ssim3 = _ssim_thumb(a_cur, a_p3)

        # Window-signature divergence (validation axis #3). Frame-level
        # probes (lag-hist, lag-ssim) are dead: flicker FP are genuine
        # single-frame discontinuities. A CUT separates two different
        # CONTENT DISTRIBUTIONS; an intra-scene anomaly sits inside one.
        # Compare mean Y/UV histograms of [n-W, n-1] vs [n, n+W-1]:
        # oscillation states and sparks AVERAGE OUT into the scene
        # signature — same scene on both sides → divergence ≈ 0; a real
        # cut → two different mixtures → high. Several W exported so one
        # labeled round answers all variants.
        def _win_mean_hists(lo, hi):
            hy = None; huv = None; cnt = 0
            for k in range(lo, hi + 1):
                fh = self._frame_hists(k)
                if fh is None:
                    continue
                if hy is None:
                    hy = fh[0].astype(np.float64).copy()
                    huv = fh[2].astype(np.float64).copy()
                    np_y, np_uv = fh[1], fh[3]
                else:
                    hy += fh[0]; huv += fh[2]
                cnt += 1
            if cnt == 0:
                return None
            return hy / cnt, huv / cnt, np_y, np_uv

        win_vals = {}
        for W in (4, 6, 8):
            key = f'dWinY{W}'
            win_vals[key] = ''
            if W == 6:
                win_vals['dWinUV6'] = ''
            prev_w = _win_mean_hists(n - W, n - 1) if n >= W else None
            next_w = _win_mean_hists(n, n + W - 1)
            if prev_w is not None and next_w is not None:
                dy = int(np.abs(prev_w[0] - next_w[0]).sum() * 1000
                         / max(prev_w[2], 1))
                win_vals[key] = dy
                if W == 6:
                    duv = int(np.abs(prev_w[1] - next_w[1]).sum() * 1000
                              / max(prev_w[3], 1))
                    win_vals['dWinUV6'] = duv

        return {
            'ssim': ssim,
            'ssim2': ssim2,
            'ssim3': ssim3,
            'dWinY4': win_vals.get('dWinY4', ''),
            'dWinY6': win_vals.get('dWinY6', ''),
            'dWinY8': win_vals.get('dWinY8', ''),
            'dWinUV6': win_vals.get('dWinUV6', ''),
            'dHistY': dHistY,
            'dHistUV': dHistUV,
            'dHistY2': dHistY2,
            'dHistY3': dHistY3,
            'dHistUV2': dHistUV2,
            'max_block_uv': max_block_uv,
            'mean_block_uv': mean_block_uv,
            'dLBP': dLBP,
            'dMeanY': dMeanY,
            'meanY': meanY,
            't_ratio': t_ratio,
            'spread': spread,
            'edge_cur': edge_cur,
            'edge_prev': edge_prev,
            'edge_diff': edge_diff,
        }

    def _measure_mc2(self):
        """Motion lag-2 measure over this datasheet's range. Everything
        is taken from the session: video path, range, labels — no paths
        typed by hand. Generates a temp AVS next to the video (cp1251),
        streams y4m through avs2pipemod in a worker thread, computes
        thumb-SSIM(src, mc1) and (src, mc2), shows TP/FP/FN table and
        writes measure_mc2_out.csv next to the video."""
        a2p = _find_avs2pipemod()
        if not a2p:
            messagebox.showerror("MC2 measure",
                                 "avs2pipemod не найден (см. пути в "
                                 "_find_avs2pipemod / PATH).")
            return
        video_path = getattr(self.parent, '_video_path', '')
        if not video_path or not os.path.exists(video_path):
            messagebox.showerror("MC2 measure",
                                 "Не определён путь к видео сеанса.")
            return
        d = os.path.dirname(os.path.abspath(video_path))
        avs_path = os.path.join(d, "measure_mc2.avs")
        try:
            with open(avs_path, "w", encoding="cp1251",
                      errors="replace") as f:
                lead = min(2, self.start_frame)  # пре-ролл: у кадра n
                # должны существовать n-1/n-2 внутри Trim, иначе
                # MCompensate клампится в сам кадр (ssim=1000) — а первый
                # кадр диапазона может быть размеченной склейкой.
                f.write(MC2_AVS_TEMPLATE.format(
                    video=video_path.replace('\\', '/'),
                    start=self.start_frame - lead, end=self.end_frame))
        except OSError as e:
            messagebox.showerror("MC2 measure", f"AVS не записан:\n{e}")
            return

        win = tk.Toplevel(self)
        win.title(f"MC2 measure — {self.start_frame}-{self.end_frame}")
        txt = scrolledtext.ScrolledText(win, width=72, height=34,
                                        font=("Consolas", 9))
        txt.pack(fill=tk.BOTH, expand=True)
        bind_clipboard_keycode(txt)

        def log(msg):
            txt.after(0, lambda: (txt.insert(tk.END, msg + "\n"),
                                  txt.see(tk.END)))

        def worker():
            log(f"AVS: {avs_path}")
            try:
                # stdout — БАЙТЫ (y4m), text-режим нельзя; stderr — cp1251
                proc = subprocess.Popen(
                    [a2p, "-y4mp", avs_path],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except OSError as e:
                log(f"запуск avs2pipemod не удался: {e}")
                return
            res = {}
            try:
                for i, yp in enumerate(read_y4m_y_planes(proc.stdout)):
                    h, w5 = yp.shape
                    w = w5 // 5
                    def th(a):
                        return np.asarray(
                            Image.fromarray(a, mode='L')
                                 .resize((160, 120), Image.BILINEAR),
                            dtype=np.uint8)
                    parts = [th(yp[:, k * w:(k + 1) * w])
                             for k in range(5)]
                    def sm(x, y):
                        xf = x.astype(np.float64)
                        yf = y.astype(np.float64)
                        mx, my = xf.mean(), yf.mean()
                        cxy = ((xf - mx) * (yf - my)).mean()
                        num_ = (2*mx*my + 6.5025) * (2*cxy + 58.5225)
                        den_ = ((mx*mx + my*my + 6.5025)
                                * (xf.var() + yf.var() + 58.5225))
                        return int((num_/den_ if den_ > 0 else 0) * 1000)
                    fr = self.start_frame - lead + i
                    if fr >= self.start_frame:
                        res[fr] = tuple(sm(parts[0], parts[k])
                                        for k in range(1, 5))
                    if (i + 1) % 200 == 0:
                        log(f"  {i + 1} кадров...")
            except RuntimeError as e:
                log(f"y4m: {e}")
            err = proc.stderr.read().decode("cp1251", "replace")
            proc.wait()
            if not res:
                log("ноль кадров; stderr avs2pipemod:")
                log(err[-1500:])
                return
            log(f"измерено {len(res)} кадров\n")
            # mc2_b16 — в сеанс: Export CSV и Auto-tune подхватят
            self._mc2_res = {n: v[3] for n, v in res.items()}

            out_path = os.path.join(d, "measure_mc2_out.csv")
            try:
                with open(out_path, "w", encoding="utf-8",
                          newline='') as f:
                    wr = csv.writer(f)
                    wr.writerow(["frame", "plagin_cut", "gt_label",
                                 "mc1_b4", "mc2_b4",
                                 "mc1_b16", "mc2_b16"])
                    for n in sorted(res):
                        wr.writerow([
                            n, 1 if n in self.scenes_set else 0,
                            self.gt_labels.get(n, '')]
                            + list(res[n]))
                log(f"пер-кадровый CSV: {out_path}\n")
            except OSError as e:
                log(f"CSV не записан: {e}")

            groups = {"TP": [], "FP": [], "FN": []}
            for n, vals in sorted(res.items()):
                lab = self.gt_labels.get(n)
                in_cut = n in self.scenes_set
                if in_cut and lab == 'cut':
                    groups["TP"].append((n, vals))
                elif in_cut and lab == 'not_cut':
                    groups["FP"].append((n, vals))
                elif (not in_cut) and lab == 'cut':
                    groups["FN"].append((n, vals))
            for name in ("TP", "FP", "FN"):
                g = groups[name]
                log(f"=== {name} ({len(g)})")
                for row in g:
                    n = row[0]
                    v = row[1]
                    log(f"f={n} b4: {v[0]}/{v[1]}  b16: {v[2]}/{v[3]}")
                if g:
                    for k, lbl in ((0, 'mc1_b4'), (1, 'mc2_b4'),
                                   (2, 'mc1_b16'), (3, 'mc2_b16')):
                        vv = sorted(x[1][k] for x in g)
                        log(f"  медиана {lbl}={vv[len(vv)//2]}")
                log("")
            if groups["TP"] and groups["FP"]:
                for k, lbl in ((1, 'mc2_b4'), (3, 'mc2_b16')):
                    tpmax = max(x[1][k] for x in groups["TP"])
                    fpmin = min(x[1][k] for x in groups["FP"])
                    log(f"разрез {lbl}: TP max={tpmax}, FP min={fpmin}")

        threading.Thread(target=worker, daemon=True).start()

    def _import_labels_csv(self):
        """Import gt labels from a previously exported debug CSV, so a
        chunk never has to be re-labeled by hand. Reads frame + gt_label
        pairs; applies only frames inside this datasheet's range; rows
        without a label in the CSV are left untouched (no clearing).
        Metric columns in the CSV are ignored — metrics are always
        recomputed by the datasheet itself, so a CSV from an older
        metric set imports cleanly into a newer one."""
        path = filedialog.askopenfilename(
            title="Import labels from debug CSV",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        applied = skipped = bad = 0
        try:
            with open(path, "r", encoding="utf-8-sig", newline='') as f:
                rdr = csv.DictReader(f)
                if not rdr.fieldnames or 'frame' not in rdr.fieldnames \
                        or 'gt_label' not in rdr.fieldnames:
                    messagebox.showerror(
                        "Import labels",
                        "CSV has no frame/gt_label columns — "
                        "not a debug datasheet export.")
                    return
                for row in rdr:
                    lab = (row.get('gt_label') or '').strip()
                    if lab not in ('cut', 'not_cut', 'unsure'):
                        continue
                    try:
                        n = int(row['frame'])
                    except (TypeError, ValueError):
                        bad += 1
                        continue
                    if not (self.start_frame <= n <= self.end_frame):
                        skipped += 1
                        continue
                    self.gt_labels[n] = lab
                    applied += 1
        except OSError as e:
            messagebox.showerror("Import labels", f"Cannot read CSV:\n{e}")
            return
        for n in list(self.gt_labels):
            if self.start_frame <= n <= self.end_frame:
                self._refresh_row(n)
        msg = f"Applied {applied} labels."
        if skipped:
            msg += f"\nSkipped {skipped} outside range " \
                   f"{self.start_frame}-{self.end_frame}."
        if bad:
            msg += f"\nIgnored {bad} rows with unparsable frame numbers."
        messagebox.showinfo("Import labels", msg)

    def _export_csv(self):
        path = filedialog.asksaveasfilename(
            title="Save debug datasheet CSV",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile=f"debug_{self.start_frame}-{self.end_frame}.csv",
        )
        if not path:
            return
        mc2_res = getattr(self, '_mc2_res', None) or {}
        cols = ['frame', 'plagin_cut', 'gt_label',
                'ssim', 'ssim2', 'ssim3', 'ssim_mc2',
                'dWinY4', 'dWinY6', 'dWinY8', 'dWinUV6',
                't_ratio', 'spread', 'dHistY', 'dHistUV',
                'dHistY2', 'dHistY3', 'dHistUV2',
                'max_block_uv', 'mean_block_uv', 'dLBP',
                'dMeanY', 'meanY', 'edge_mass_cur', 'edge_mass_prev',
                'edge_diff']
        with open(path, "w", encoding="utf-8", newline='') as f:
            f.write(",".join(cols) + "\n")
            for n in range(self.start_frame, self.end_frame + 1):
                m = self.metrics.get(n, {})
                row = [
                    str(n),
                    "1" if n in self.scenes_set else "0",
                    self.gt_labels.get(n, ""),
                    str(m.get('ssim', '')),
                    str(m.get('ssim2', '')),
                    str(m.get('ssim3', '')),
                    str(mc2_res.get(n, '')),
                    str(m.get('dWinY4', '')),
                    str(m.get('dWinY6', '')),
                    str(m.get('dWinY8', '')),
                    str(m.get('dWinUV6', '')),
                    str(m.get('t_ratio', '')),
                    str(m.get('spread', '')),
                    str(m.get('dHistY', '')),
                    str(m.get('dHistUV', '')),
                    str(m.get('dHistY2', '')),
                    str(m.get('dHistY3', '')),
                    str(m.get('dHistUV2', '')),
                    str(m.get('max_block_uv', '')),
                    str(m.get('mean_block_uv', '')),
                    str(m.get('dLBP', '')),
                    str(m.get('dMeanY', '')),
                    str(m.get('meanY', '')),
                    str(m.get('edge_cur', '')),
                    str(m.get('edge_prev', '')),
                    str(m.get('edge_diff', '')),
                ]
                f.write(",".join(row) + "\n")
        messagebox.showinfo("Exported",
                            f"Saved {self.end_frame - self.start_frame + 1} frames to:\n{path}")

    def _on_close(self):
        # Cancel any pending after() callback so it doesn't fire on a
        # destroyed widget after the window is gone.
        self._cancel_pending_auto_advance()
        # Остановить фоновый свип метрик и снять его отложенный after().
        self._metrics_cancel = True
        if getattr(self, "_metrics_after", None) is not None:
            try:
                self.after_cancel(self._metrics_after)
            except Exception:
                pass
            self._metrics_after = None
        if self.gt_labels:
            ans = messagebox.askyesnocancel(
                "Save labels?",
                f"You labeled {len(self.gt_labels)} frames. "
                f"Export to CSV before closing?")
            if ans is None:   # cancel
                return
            if ans:
                self._export_csv()
        self.destroy()




# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = SceneReviewer()
    app.mainloop()
