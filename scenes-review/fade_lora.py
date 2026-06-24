#!/usr/bin/env python3
"""
fade_lora.py — Шаг 1 «фейд-лоры» для монтажного стола (scenes_review.py).

Идея. База SCDetectEOD на дефолтах = «чекпоинт», универсальна. Поверх — узкая
надстройка под КОНКРЕТНЫЙ фильм, настроенная на метках Debug Datasheet, на
ДРУГОЙ оси: смена СОДЕРЖАНИЯ через окно кадров, замороженный DINOv2. Это дыра
гистограммно-SSIM семейства (flicker-residue.md: освещение vs семантика).
Надстройка только ДОБАВЛЯЕТ кандидатов (OR с базой на уровне scenes.txt); базу
не трогает → нормальные сцены детектятся как раньше.

ЭТОТ модуль — измерение (шаг 1). Ничего не пишет в scenes.txt. Берёт метки GT,
считает оконную дивергенцию и показывает: разделяет ли ось ЦЕЛЕВОЙ класс — то,
что база ПРОМАХИВАЕТ (cut/FN) — от спутываемых not_cut.

Правки по итогам первого прогона (Али-Баба, кадры ~116k–124k):
  * зазор и порог считаются по cut/FN vs not_cut. Уже пойманные базой cut
    (pos_hard) в позитивы НЕ кладутся — база их и так держит; они показаны в
    таблице справочно (kind='ref'), но решение на них не опирается. Это и
    обвалило вердикт в прошлый раз: pos_hard 116830/119577 (тёмное-в-тёмное)
    лежат низко и тянули зазор min/max в минус, хотя 24/24 промахов разделялись.
  * зазор РОБАСТНЫЙ: P10(цель) − P90(not_cut), а не min/max — один оконный
    выброс не роняет вердикт. Строгий min/max показан рядом справочно.
  * окна ОБРЕЗАЮТСЯ по границам сцен из scenes.txt (скорректированным метками:
    + cut/FN, − not_cut). Лечит артефакт «not_cut в пределах W от настоящей
    склейки ловит её окном» (123858/124105). Это же — кусок логики скана.

torch грузится лениво и опционально. Первый запуск качает веса ViT-S/14 (~85 МБ).
"""

import bisect
import os
import threading
import numpy as np

HAS_TORCH = False
try:
    import torch
    HAS_TORCH = True
except Exception:
    torch = None

import tkinter as tk
from tkinter import ttk, messagebox


# ── DINOv2 эмбеддер (замороженный, ViT-S/14, CLS 384-d) ─────────────────────
class FadeEmbedder:
    IMG = 224

    def __init__(self, device="cuda:0"):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch не установлен")
        self.requested = device
        self.device_note = ""
        self.device = self._resolve(device)
        self.model = None
        self.avs_path = None
        self.emb = {}
        self._mean = None
        self._std = None
        self.nframes_fp = None      # num_frames для отпечатка дискового кэша
        self.cache_path = None      # <avs>.dinov2_vits14.emb.npz
        self.fp = None              # отпечаток источника
        self._since_save = 0        # новых векторов с последнего сохранения

    def _resolve(self, device):
        if not device.startswith("cuda"):
            return device
        if not torch.cuda.is_available():
            self.device_note = "CUDA недоступна — считаю на CPU."
            return "cpu"
        try:
            idx = int(device.split(":")[1]) if ":" in device else 0
            cap = torch.cuda.get_device_capability(idx)
            tag = f"sm_{cap[0]}{cap[1]}"
            archs = list(torch.cuda.get_arch_list())
            if tag not in archs:
                name = torch.cuda.get_device_name(idx)
                self.device_note = (
                    f"{name} ({tag}) не поддержан текущим torch "
                    f"(есть: {', '.join(archs)}). Считаю на CPU. "
                    f"Для GPU поставь torch cu128 (Blackwell).")
                return "cpu"
        except Exception as e:
            self.device_note = f"проверка GPU не удалась ({e}) — CPU."
            return "cpu"
        return device

    def load(self):
        if self.model is not None:
            return
        try:
            m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                               trust_repo=True)
        except TypeError:
            m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.model = m.eval().to(self.device)
        self._mean = torch.tensor([0.485, 0.456, 0.406],
                                  device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225],
                                 device=self.device).view(1, 3, 1, 1)

    def reset_for(self, avs_path, nframes=None):
        """Привязать к фильму. Тот же фильм — кэш в памяти сохраняется. Другой —
        несохранённое пишется на диск, память чистится, и делается попытка
        подхватить дисковый кэш нового фильма (<avs>.dinov2_vits14.emb.npz) по
        отпечатку источника (путь+mtime+size+num_frames+модель+224)."""
        if avs_path == self.avs_path and nframes == self.nframes_fp:
            return
        if self._since_save > 0 and self.cache_path:   # уходим с фильма — досохранить
            self.save(force=True)
        self.emb = {}
        self._since_save = 0
        self.avs_path = avs_path
        self.nframes_fp = nframes
        self.cache_path = None
        self.fp = None
        if avs_path and os.path.isfile(avs_path):
            self.cache_path = avs_path + ".dinov2_vits14.emb.npz"
            self.fp = self._fingerprint(avs_path, nframes)
            self._try_load()

    def embed_pils(self, pils):
        from PIL import Image
        arr = np.stack([
            np.asarray(p.convert("RGB").resize((self.IMG, self.IMG),
                                               Image.BILINEAR))
            for p in pils
        ])
        with torch.inference_mode():
            x = torch.from_numpy(arr).to(self.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = (x - self._mean) / self._std
            feat = self.model(x)
            feat = torch.nn.functional.normalize(feat, dim=1)
        return feat.cpu().numpy().astype(np.float32)

    def store(self, frames, pils):
        for f, e in zip(frames, self.embed_pils(pils)):
            self.emb[f] = e
        self._since_save += len(frames)
        self.maybe_autosave()

    # ── дисковый кэш эмбеддингов (float16, рядом с avs) ──────────────────────
    def _fingerprint(self, avs_path, nframes):
        st = os.stat(avs_path)
        return dict(model="dinov2_vits14", img=int(self.IMG),
                    mtime=int(st.st_mtime), size=int(st.st_size),
                    nframes=int(nframes) if nframes else -1)

    def _try_load(self):
        if not (self.cache_path and os.path.isfile(self.cache_path) and self.fp):
            return
        try:
            z = np.load(self.cache_path, allow_pickle=False)
            if (str(z["meta_model"]) != self.fp["model"] or
                    int(z["meta_img"]) != self.fp["img"] or
                    int(z["meta_mtime"]) != self.fp["mtime"] or
                    int(z["meta_size"]) != self.fp["size"] or
                    int(z["meta_nframes"]) != self.fp["nframes"]):
                return                       # отпечаток не совпал — кэш невалиден
            frames = z["frames"]
            vecs = z["vecs"].astype(np.float32)  # на диске float16, в памяти float32
            self.emb = {int(f): vecs[i] for i, f in enumerate(frames)}
            self._since_save = 0
        except Exception:
            self.emb = {}

    def maybe_autosave(self, every=20000):
        if self._since_save >= every:           # страховка от краша на длинном фильме
            self.save(force=True)

    def save(self, force=False):
        if not (self.cache_path and self.fp) or not self.emb:
            return
        if not force and self._since_save == 0:
            return                              # ничего нового — не писать
        frames = np.array(sorted(self.emb.keys()), dtype=np.int32)
        vecs = np.stack([self.emb[int(f)] for f in frames]).astype(np.float16)
        tmp = self.cache_path + ".tmp"
        try:
            with open(tmp, "wb") as fh:          # файл-объект → без .npz суффикса
                np.savez(fh, frames=frames, vecs=vecs,
                         meta_model=np.array(self.fp["model"]),
                         meta_img=np.array(self.fp["img"]),
                         meta_mtime=np.array(self.fp["mtime"]),
                         meta_size=np.array(self.fp["size"]),
                         meta_nframes=np.array(self.fp["nframes"]))
            os.replace(tmp, self.cache_path)     # атомарно
            self._since_save = 0
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass


_EMBEDDER = None


def get_embedder(device="cuda:0"):
    global _EMBEDDER
    if _EMBEDDER is None or _EMBEDDER.requested != device:
        _EMBEDDER = FadeEmbedder(device)
    return _EMBEDDER


# ── оконная дивергенция с обрезкой по границам сцен ──────────────────────────
def _winmean(emb, a, b, nframes):
    vs = [emb[i] for i in range(max(0, a), min(nframes, b)) if i in emb]
    if not vs:
        return None
    v = np.mean(vs, axis=0)
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


def _seg_bounds(B, n, nframes):
    """B — отсортированный список истинных границ. Вернуть (lb, nb):
    lb = начало сегмента, содержащего n−1 (наибольшая граница ≤ n−1, или 0);
    nb = конец сегмента, содержащего n (наименьшая граница > n, или nframes).
    Окно «до» обрезается слева до lb, окно «после» — справа до nb, чтобы ни
    одно не перешагнуло чужую сцену."""
    if not B:
        return 0, nframes
    i = bisect.bisect_right(B, n - 1) - 1
    lb = B[i] if i >= 0 else 0
    j = bisect.bisect_right(B, n)
    nb = B[j] if j < len(B) else nframes
    return lb, nb


def divergence(emb, n, W, nframes, B=None):
    """D(n) = 1 − cos( среднее окна [n−W,n) , среднее окна [n,n+W) ),
    окна обрезаны по ближайшим границам сцен (если B задан)."""
    if B:
        lb, nb = _seg_bounds(B, n, nframes)
        a0 = max(n - W, lb)
        b1 = min(n + W, nb)
    else:
        a0, b1 = n - W, n + W
    a = _winmean(emb, a0, n, nframes)
    b = _winmean(emb, n, b1, nframes)
    if a is None or b is None:
        return 0.0
    return 1.0 - float(np.dot(a, b))


def _fbeta_threshold(pos_d, neg_d, beta=0.5):
    if not pos_d or not neg_d:
        return None
    cand = sorted(set(list(pos_d) + list(neg_d)))
    mids = [(cand[i] + cand[i + 1]) / 2 for i in range(len(cand) - 1)] or [cand[0]]
    b2 = beta * beta
    best = None
    for t in mids:
        tp = sum(1 for d in pos_d if d >= t)
        fp = sum(1 for d in neg_d if d >= t)
        fn = len(pos_d) - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f = ((1 + b2) * prec * rec / (b2 * prec + rec)) if (b2 * prec + rec) else 0.0
        if best is None or f > best[0]:
            best = (f, t)
    return best[1]


def _pct(xs, q):
    return float(np.percentile(xs, q)) if xs else None


def calibrate(emb, pos_fn, pos_hard, neg, nframes, B,
              W_list=(4, 6, 8, 10, 14, 20)):
    """Целевой класс = pos_fn (промахи базы). pos_hard — только для таблицы.
    Выбор W по робастному зазору P10(цель) − P90(not_cut). Порог — F0.5 по
    цели vs not_cut."""
    target_src = pos_fn if pos_fn else (list(pos_fn) + list(pos_hard))
    target_is_fn = bool(pos_fn)

    perW = {}
    for W in W_list:
        d_t = [divergence(emb, f, W, nframes, B) for f in target_src]
        d_neg = [divergence(emb, f, W, nframes, B) for f in neg]
        both = d_t + d_neg
        rng = (max(both) - min(both)) if both else 0.0
        rgap = ((_pct(d_t, 10) - _pct(d_neg, 90))
                if (d_t and d_neg) else None)
        rgap_frac = (rgap / rng) if (rgap is not None and rng > 0) else None
        sgap = ((min(d_t) - max(d_neg)) if (d_t and d_neg) else None)
        perW[W] = dict(rgap=rgap, rgap_frac=rgap_frac, sgap=sgap, rng=rng)

    def key(W):
        v = perW[W]["rgap_frac"]
        return v if v is not None else -1e9
    best_W = max(W_list, key=key)

    d_t = [divergence(emb, f, best_W, nframes, B) for f in target_src]
    d_neg = [divergence(emb, f, best_W, nframes, B) for f in neg]
    thr = _fbeta_threshold(d_t, d_neg)

    tp = fn = fp = tn = 0
    if thr is not None:
        tp = sum(1 for d in d_t if d >= thr)
        fn = len(d_t) - tp
        fp = sum(1 for d in d_neg if d >= thr)
        tn = len(d_neg) - fp

    per = {}
    for f in pos_fn:
        per[f] = ("cut/FN", divergence(emb, f, best_W, nframes, B), "target")
    for f in pos_hard:
        per[f] = ("cut(база)", divergence(emb, f, best_W, nframes, B), "ref")
    for f in neg:
        per[f] = ("not_cut", divergence(emb, f, best_W, nframes, B), "neg")
    if not target_is_fn:                 # FN-меток нет — цель = все cut
        for f in pos_hard:
            per[f] = ("cut", divergence(emb, f, best_W, nframes, B), "target")

    r = perW[best_W]
    return dict(best_W=best_W, threshold=thr, target_is_fn=target_is_fn,
                tp=tp, fn=fn, fp=fp, tn=tn,
                n_target=len(target_src), n_neg=len(neg),
                rgap=r["rgap"], rgap_frac=r["rgap_frac"], sgap=r["sgap"],
                rng=r["rng"], perW=perW, per=per)


# ── диалог пробы ────────────────────────────────────────────────────────────
class FadeLoraProbeDialog(tk.Toplevel):
    BATCH = 16

    def __init__(self, datasheet):
        super().__init__(datasheet)
        self.ds = datasheet
        self.video = datasheet.video
        self.nframes = self.video.num_frames
        self.gt = dict(datasheet.gt_labels)
        self.scenes_set = set(datasheet.scenes_set)

        self.title("Fade-lora probe — разделимость на эмбеддинге")
        self.geometry("980x700")
        self.transient(datasheet)

        cuts = [f for f, l in self.gt.items() if l == "cut"]
        self.pos_fn = sorted(f for f in cuts if f not in self.scenes_set)   # промахи базы (ЦЕЛЬ)
        self.pos_hard = sorted(f for f in cuts if f in self.scenes_set)     # уже пойманные (справка)
        self.neg = sorted(f for f, l in self.gt.items() if l == "not_cut")

        # истинные границы для обрезки окон: сцены базы, скорректированные
        # метками (+ cut/FN как настоящие, − not_cut как ложные базы)
        self.clip_B = sorted((self.scenes_set | set(self.pos_fn)) - set(self.neg))

        self._Wmax = 20
        self._build_ui()

    def _build_ui(self):
        cfg = ttk.Frame(self, padding=6)
        cfg.pack(fill=tk.X)
        ttk.Label(cfg, text="device:").pack(side=tk.LEFT)
        self.var_dev = tk.StringVar(value="cuda:0")
        ttk.Entry(cfg, textvariable=self.var_dev, width=10).pack(side=tk.LEFT, padx=(2, 12))
        ttk.Label(cfg, text="W max:").pack(side=tk.LEFT)
        self.var_wmax = tk.IntVar(value=self._Wmax)
        ttk.Spinbox(cfg, from_=4, to=40, increment=2, width=5,
                    textvariable=self.var_wmax).pack(side=tk.LEFT, padx=(2, 12))
        self.btn_run = ttk.Button(cfg, text="Запустить пробу", command=self._run)
        self.btn_run.pack(side=tk.LEFT, padx=4)
        self.lbl_prog = ttk.Label(cfg, text="")
        self.lbl_prog.pack(side=tk.LEFT, padx=12)

        cnt = (f"ЦЕЛЬ (промахи базы): {len(self.pos_fn)}    "
               f"not_cut: {len(self.neg)}    "
               f"справочно cut(база): {len(self.pos_hard)}")
        ttk.Label(self, text=cnt, font=("Consolas", 9)).pack(anchor="w", padx=8)

        warn = []
        if len(self.pos_fn) < 5:
            warn.append("промахов базы < 5 — пометь пропущенные склейки как cut "
                        "на кадрах БЕЗ ■: это целевой класс.")
        if len(self.neg) < 8:
            warn.append("not_cut < 8 — негативы тонкие. Для тёмного материала "
                        "включи спутываемые тёмные НЕ-границы.")
        if warn:
            ttk.Label(self, text="⚠ " + "  ".join(warn), foreground="#b26a00",
                      wraplength=940, justify=tk.LEFT).pack(anchor="w", padx=8, pady=2)

        self.lbl_verdict = tk.Label(self, text="", font=("TkDefaultFont", 12, "bold"),
                                    justify=tk.LEFT, anchor="w", wraplength=940)
        self.lbl_verdict.pack(fill=tk.X, padx=8, pady=(6, 2))

        self.txt_stats = tk.Text(self, height=8, font=("Consolas", 9), wrap="word")
        self.txt_stats.pack(fill=tk.X, padx=8, pady=2)
        self.txt_stats.configure(state="disabled")

        cols = ("frame", "label", "scenes", "D", "side")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=18)
        for c, w, t in (("frame", 80, "Frame"), ("label", 100, "GT"),
                        ("scenes", 70, "База ■"), ("D", 90, "D (обрез.)"),
                        ("side", 160, "при пороге")):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))
        self.tree.tag_configure("good", background="#e7f5e7")   # цель верно / not_cut верно
        self.tree.tag_configure("bad", background="#fff3bf")    # решающий ряд не на той стороне
        self.tree.tag_configure("ref", background="#ececec")    # pos_hard, вне решения

    def _run(self):
        self.btn_run.configure(state="disabled")
        self._Wmax = max(4, int(self.var_wmax.get()))
        dev = self.var_dev.get().strip() or "cuda:0"
        if not (self.pos_fn or self.pos_hard) or not self.neg:
            self.btn_run.configure(state="normal")
            self._set_verdict("Недостаточно меток: нужны cut и not_cut.", "#b00020")
            return
        threading.Thread(target=self._worker, args=(dev,), daemon=True).start()

    def _prog(self, text):
        self.after(0, lambda: self.lbl_prog.configure(text=text))

    def _worker(self, dev):
        reader = None
        try:
            emb = get_embedder(dev)
            emb.reset_for(getattr(self.video, "avs_path", None), self.nframes)
            self._prog("загрузка модели DINOv2…")
            emb.load()
            if emb.device_note:
                self._prog(emb.device_note)

            ReaderClass = type(self.video)
            reader = ReaderClass(self.video.avs_path)

            labeled = self.pos_fn + self.pos_hard + self.neg
            need = sorted({n for f in labeled
                           for n in range(max(0, f - self._Wmax),
                                          min(self.nframes, f + self._Wmax))
                           if n not in emb.emb})
            for i in range(0, len(need), self.BATCH):
                batch = need[i:i + self.BATCH]
                pils, frames = [], []
                for n in batch:
                    im = reader.get_frame(n)
                    if im is not None:
                        frames.append(n)
                        pils.append(im)
                if pils:
                    emb.store(frames, pils)
                note = (emb.device_note + "  ") if emb.device_note else ""
                self._prog(f"{note}эмбеддинг… {min(i + self.BATCH, len(need))}/{len(need)}")

            emb.save()   # сохранить кэш эмбеддингов на диск (если добавились новые)
            W_list = tuple(w for w in (4, 6, 8, 10, 14, 20) if w <= self._Wmax) \
                or (self._Wmax,)
            res = calibrate(emb.emb, self.pos_fn, self.pos_hard, self.neg,
                            self.nframes, self.clip_B, W_list)
            note = emb.device_note
            self.after(0, lambda: self._show(res, note))
        except Exception as e:
            msg = str(e)
            self.after(0, lambda: self._fail(msg))
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass

    def _fail(self, msg):
        self.lbl_prog.configure(text="")
        self.btn_run.configure(state="normal")
        messagebox.showerror("Fade-lora probe", msg, parent=self)

    def _show(self, res, device_note):
        self.lbl_prog.configure(text=("CPU — " + device_note) if device_note else "готово")
        self.btn_run.configure(state="normal")

        nt, nn = res["n_target"], res["n_neg"]
        fn, fp = res["fn"], res["fp"]
        rgf = res["rgap_frac"]
        import math
        fp_tol = max(1, math.ceil(0.15 * nn))
        fn_tol = max(1, math.ceil(0.10 * nt))

        if fn == 0 and fp <= fp_tol and (rgf is None or rgf > 0):
            extra = f"  ({fp} спорных not_cut — вероятно оконный артефакт)" if fp else ""
            self._set_verdict(
                f"РАЗДЕЛЯЕТ. Цель (промахи базы) {res['tp']}/{nt} выше порога, "
                f"not_cut {res['tn']}/{nn} ниже.{extra} Ось рабочая — пишем "
                f"прогон по фильму.", "#1b7a1b")
        elif fn <= fn_tol and (rgf is not None and rgf > 0):
            self._set_verdict(
                f"Почти разделяет: {fn} промах(ов) под порогом, {fp} спорных "
                f"not_cut. Глянь их в таблице (жёлтые) — возможно тёмное-в-тёмное.",
                "#b26a00")
        else:
            self._set_verdict(
                f"НЕ разделяет: {fn}/{nt} промахов под порогом. Порог по этой "
                f"оси цель не отделяет — нужна обучаемая голова.", "#b00020")

        sgap = res["sgap"]
        rgap = res["rgap"]
        thr = res["threshold"]
        perW = res["perW"]
        wline = "  ".join(
            f"{W}:{(perW[W]['rgap_frac']*100):+.0f}%" if perW[W]['rgap_frac'] is not None else f"{W}:—"
            for W in sorted(perW))
        lines = [
            f"W (окно):            {res['best_W']}   "
            f"[робастный зазор по W:  {wline}]",
            f"порог:               {thr:.4f}  (F0.5 по цели vs not_cut)"
            if thr is not None else "порог:               —",
            f"робастный зазор:     {('—' if rgap is None else f'{rgap:+.4f}')}   "
            f"({'—' if rgf is None else f'{rgf*100:+.1f}%'} диапазона)   "
            f"[P10 цель − P90 not_cut]",
            f"строгий зазор:       {('—' if sgap is None else f'{sgap:+.4f}')}   "
            f"[min цель − max not_cut, чувствителен к выбросам]",
            f"на пороге:  цель TP={res['tp']} FN={fn}   not_cut TN={res['tn']} FP={fp}",
            "",
            "Окна обрезаны по границам сцен (scenes.txt + cut/FN − not_cut). "
            "pos_hard (cut, уже пойманные базой) — серым, в решении не участвуют.",
        ]
        self._set_stats("\n".join(lines))

        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for f, (label, d, kind) in sorted(res["per"].items(), key=lambda kv: -kv[1][1]):
            above = (thr is not None and d >= thr)
            side = ("≥порог (→cut)" if above else "<порог (→not)") if thr is not None else "—"
            if kind == "ref":
                tag = "ref"
            elif kind == "target":
                tag = "good" if above else "bad"      # цель должна быть выше
            else:                                      # neg
                tag = "good" if not above else "bad"  # not_cut должен быть ниже
            mark = "■" if f in self.scenes_set else ""
            self.tree.insert("", "end", values=(f, label, mark, f"{d:.4f}", side),
                             tags=(tag,))

    def _set_verdict(self, text, color):
        self.lbl_verdict.configure(text=text, fg=color)

    def _set_stats(self, text):
        self.txt_stats.configure(state="normal")
        self.txt_stats.delete("1.0", "end")
        self.txt_stats.insert("1.0", text)
        self.txt_stats.configure(state="disabled")


# ── прогон по фильму: кандидаты-пропуски + диалог ревью с подвижным порогом ──
def find_candidates(Dmap, s, e, threshold, scenes_sorted, min_dist):
    """Кандидаты = локальные максимумы D ≥ threshold, не в scenes.txt и не
    ближе min_dist к существующей границе, с non-max suppression по min_dist
    (из близких пиков оставляем наибольший). Возврат: [(frame, D)] по frame."""
    def near_scene(n):
        i = bisect.bisect_left(scenes_sorted, n)
        for j in (i - 1, i):
            if 0 <= j < len(scenes_sorted) and abs(scenes_sorted[j] - n) < min_dist:
                return True
        return False
    peaks = []
    for n in range(s, e + 1):
        d = Dmap.get(n)
        if d is None or d < threshold:
            continue
        if d < Dmap.get(n - 1, -1.0) or d < Dmap.get(n + 1, -1.0):
            continue                       # не локальный максимум
        if near_scene(n):
            continue
        peaks.append((n, d))
    peaks.sort(key=lambda x: -x[1])        # NMS: жадно по убыванию D
    kept = []
    for n, d in peaks:
        if all(abs(n - k) >= min_dist for k, _ in kept):
            kept.append((n, d))
    kept.sort(key=lambda x: x[0])
    return kept


class FadeLoraScanDialog(tk.Toplevel):
    """Прогон фейд-лоры по фильму (или диапазону). Эмбеддит кадры, считает
    оконную дивергенцию (обрезка окон по scenes.txt), выдаёт кандидатов-
    пропуски с ПОДВИЖНЫМ порогом. Принятые добавляются в scenes.txt аддитивно
    через reviewer.fadelora_add_scenes — база и существующие границы нетронуты.
    Тяжёлое (модель + выборка через второй AvsCApiReader-env) идёт в фоне."""
    BATCH = 16

    def __init__(self, reviewer):
        super().__init__(reviewer)
        self.rv = reviewer
        self.video = reviewer.video
        self.nframes = self.video.num_frames
        self.title("Fade-lora scan — прогон по фильму")
        self.geometry("1040x720")
        self.transient(reviewer)
        self.Dmap = {}
        self.scan_s = self.scan_e = self.scan_W = None
        self.accept = {}                   # frame -> bool
        self._tk_prev = self._tk_cur = None
        self._refilter_after = None
        s0 = reviewer._range_start if reviewer._range_start is not None else 0
        e0 = reviewer._range_end if reviewer._range_end is not None else self.nframes - 1
        self._build_ui(s0, e0)

    def _build_ui(self, s0, e0):
        top = ttk.Frame(self, padding=6); top.pack(fill=tk.X)
        ttk.Label(top, text="device:").pack(side=tk.LEFT)
        self.var_dev = tk.StringVar(value="cuda:0")
        ttk.Entry(top, textvariable=self.var_dev, width=9).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(top, text="диапазон:").pack(side=tk.LEFT)
        self.var_s = tk.IntVar(value=s0); self.var_e = tk.IntVar(value=e0)
        ttk.Entry(top, textvariable=self.var_s, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="–").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.var_e, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="W:").pack(side=tk.LEFT, padx=(10, 0))
        self.var_w = tk.IntVar(value=4)
        ttk.Spinbox(top, from_=2, to=40, width=4, textvariable=self.var_w).pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="min_dist:").pack(side=tk.LEFT, padx=(10, 0))
        self.var_md = tk.IntVar(value=8)
        ttk.Spinbox(top, from_=1, to=50, width=4, textvariable=self.var_md).pack(side=tk.LEFT, padx=2)
        self.btn_scan = ttk.Button(top, text="Сканировать", command=self._scan)
        self.btn_scan.pack(side=tk.LEFT, padx=8)
        self.lbl_prog = ttk.Label(top, text=""); self.lbl_prog.pack(side=tk.LEFT, padx=8)

        ttk.Label(self, foreground="#b26a00", wraplength=1000, justify=tk.LEFT,
            text="Скан эмбеддит каждый кадр диапазона. На CPU весь фильм — часы; "
                 "поставь torch cu128 для GPU или сканируй куском. Кадры рядом с "
                 "существующими границами и уже размеченные не предлагаются."
            ).pack(anchor="w", padx=8, pady=2)

        thr_fr = ttk.Frame(self, padding=(6, 2)); thr_fr.pack(fill=tk.X)
        ttk.Label(thr_fr, text="порог D:").pack(side=tk.LEFT)
        self.var_thr = tk.DoubleVar(value=0.40)
        self.sld = ttk.Scale(thr_fr, from_=0.05, to=0.95, orient=tk.HORIZONTAL,
                             variable=self.var_thr, command=self._on_thr, state=tk.DISABLED)
        self.sld.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.lbl_thr = ttk.Label(thr_fr, text="0.400", width=7); self.lbl_thr.pack(side=tk.LEFT)
        self.lbl_cnt = ttk.Label(thr_fr, text="кандидатов: —", width=20); self.lbl_cnt.pack(side=tk.LEFT, padx=8)

        body = ttk.Frame(self); body.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        left = ttk.Frame(body); left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        cols = ("acc", "frame", "D")
        self.tree = ttk.Treeview(left, columns=cols, show="headings",
                                 selectmode="browse", height=22)
        for c, w, t in (("acc", 50, "✔"), ("frame", 90, "Frame"), ("D", 90, "D")):
            self.tree.heading(c, text=t); self.tree.column(c, width=w, anchor="center")
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ttk.Scrollbar(left, orient="vertical", command=self.tree.yview).pack(side=tk.LEFT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_sel)
        self.tree.bind("<space>", self._toggle_sel)
        self.tree.bind("<Button-1>", self._on_click)

        right = ttk.Frame(body); right.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 0))
        self.lbl_info = ttk.Label(right, text="", font=("TkDefaultFont", 10, "bold"))
        self.lbl_info.pack(anchor="w")
        imf = ttk.Frame(right); imf.pack()
        self.lbl_prev = ttk.Label(imf); self.lbl_prev.pack(side=tk.LEFT, padx=2)
        self.lbl_cur = ttk.Label(imf); self.lbl_cur.pack(side=tk.LEFT, padx=2)
        nav = ttk.Frame(right); nav.pack(pady=4)
        ttk.Button(nav, text="◄ -1", width=6, command=lambda: self._nudge(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="+1 ►", width=6, command=lambda: self._nudge(+1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="вкл/выкл (Space)", command=lambda: self._toggle_sel(None)).pack(side=tk.LEFT, padx=2)
        accf = ttk.Frame(right); accf.pack(pady=2)
        ttk.Button(accf, text="принять все", command=lambda: self._set_all(True)).pack(side=tk.LEFT, padx=2)
        ttk.Button(accf, text="снять все", command=lambda: self._set_all(False)).pack(side=tk.LEFT, padx=2)
        self.btn_apply = ttk.Button(right, text="Добавить принятые в scenes.txt",
                                    command=self._apply, state=tk.DISABLED)
        self.btn_apply.pack(pady=8, fill=tk.X)

    # ---- scan (фон) ----
    def _scan(self):
        try:
            s = max(0, int(self.var_s.get()))
            e = min(self.nframes - 1, int(self.var_e.get()))
            W = max(2, int(self.var_w.get()))
        except Exception:
            messagebox.showerror("Scan", "диапазон/параметры некорректны", parent=self); return
        if s >= e:
            messagebox.showerror("Scan", f"пустой диапазон {s}–{e}", parent=self); return
        self.scan_s, self.scan_e, self.scan_W = s, e, W
        self.btn_scan.configure(state="disabled")
        dev = self.var_dev.get().strip() or "cuda:0"
        threading.Thread(target=self._worker, args=(dev, s, e, W), daemon=True).start()

    def _prog(self, t):
        self.after(0, lambda: self.lbl_prog.configure(text=t))

    def _worker(self, dev, s, e, W):
        reader = None
        try:
            emb = get_embedder(dev)
            emb.reset_for(getattr(self.video, "avs_path", None), self.nframes)
            self._prog("загрузка модели…"); emb.load()
            if emb.device_note:
                self._prog(emb.device_note)
            reader = type(self.video)(self.video.avs_path)
            lo = max(0, s - W); hi = min(self.nframes, e + W)
            need = [n for n in range(lo, hi) if n not in emb.emb]
            for i in range(0, len(need), self.BATCH):
                batch = need[i:i + self.BATCH]
                pl, fr = [], []
                for n in batch:
                    im = reader.get_frame(n)
                    if im is not None:
                        fr.append(n); pl.append(im)
                if pl:
                    emb.store(fr, pl)
                note = (emb.device_note + "  ") if emb.device_note else ""
                self._prog(f"{note}эмбеддинг… {min(i + self.BATCH, len(need))}/{len(need)}")
            emb.save()   # сохранить кэш эмбеддингов на диск
            B = sorted(set(self.rv.scenes))
            self._prog("дивергенция…")
            Dmap = {n: divergence(emb.emb, n, W, self.nframes, B) for n in range(s, e + 1)}
            note = emb.device_note
            self.after(0, lambda: self._on_done(Dmap, note))
        except Exception as ex:
            m = str(ex)
            self.after(0, lambda: self._fail(m))
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass

    def _fail(self, m):
        self.lbl_prog.configure(text=""); self.btn_scan.configure(state="normal")
        messagebox.showerror("Fade-lora scan", m, parent=self)

    def _on_done(self, Dmap, note):
        self.Dmap = Dmap
        self.btn_scan.configure(state="normal")
        self.sld.configure(state="normal")
        self.btn_apply.configure(state="normal")
        self.lbl_prog.configure(text=("CPU — " + note) if note else f"готово ({len(Dmap)} кадров)")
        self._refilter()

    # ---- подвижный порог (debounce) ----
    def _on_thr(self, _v):
        self.lbl_thr.configure(text=f"{float(self.var_thr.get()):.3f}")
        if self._refilter_after is not None:
            try:
                self.after_cancel(self._refilter_after)
            except Exception:
                pass
        self._refilter_after = self.after(120, self._refilter)

    def _refilter(self):
        self._refilter_after = None
        if not self.Dmap:
            return
        thr = float(self.var_thr.get())
        md = max(1, int(self.var_md.get()))
        scenes_sorted = sorted(set(self.rv.scenes))   # живой scenes.txt
        cands = find_candidates(self.Dmap, self.scan_s, self.scan_e, thr, scenes_sorted, md)
        self.accept = {n: self.accept.get(n, True) for n, _d in cands}
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for n, d in cands:
            self.tree.insert("", "end", iid=str(n),
                             values=("✔" if self.accept[n] else "", n, f"{d:.4f}"))
        self._update_count()

    def _update_count(self):
        na = sum(1 for v in self.accept.values() if v)
        self.lbl_cnt.configure(text=f"кандидатов: {len(self.accept)} (✔{na})")

    # ---- выбор/тоггл/нудж/превью ----
    def _sel_frame(self):
        sel = self.tree.selection()
        if not sel:
            return None
        try:
            return int(sel[0])
        except ValueError:
            return None

    def _toggle_sel(self, _e=None):
        n = self._sel_frame()
        if n is None or n not in self.accept:
            return "break"
        self.accept[n] = not self.accept[n]
        self.tree.set(str(n), "acc", "✔" if self.accept[n] else "")
        self._update_count()
        return "break"

    def _on_click(self, e):
        if self.tree.identify_region(e.x, e.y) == "cell" and \
           self.tree.identify_column(e.x) == "#1":
            row = self.tree.identify_row(e.y)
            if row:
                try:
                    n = int(row)
                except ValueError:
                    return
                if n in self.accept:
                    self.accept[n] = not self.accept[n]
                    self.tree.set(row, "acc", "✔" if self.accept[n] else "")
                    self._update_count()

    def _set_all(self, val):
        for n in list(self.accept):
            self.accept[n] = val
            self.tree.set(str(n), "acc", "✔" if val else "")
        self._update_count()

    def _nudge(self, delta):
        n = self._sel_frame()
        if n is None or n not in self.accept:
            return
        m = n + delta
        if m < self.scan_s or m > self.scan_e or m in self.accept:
            return
        acc = self.accept.pop(n)
        self.accept[m] = acc
        d = self.Dmap.get(m, 0.0)
        self.tree.delete(str(n))
        idx = 0
        for iid in self.tree.get_children():
            if int(iid) > m:
                break
            idx += 1
        self.tree.insert("", idx, iid=str(m),
                         values=("✔" if acc else "", m, f"{d:.4f}"))
        self.tree.selection_set(str(m)); self.tree.see(str(m))
        self._on_sel(None)

    def _on_sel(self, _e):
        n = self._sel_frame()
        if n is None:
            return
        self.lbl_info.configure(text=f"Frame {n}   D={self.Dmap.get(n, 0.0):.4f}")
        from PIL import Image, ImageTk
        def thumb(fr):
            im = self.video.get_frame(fr)
            if im is None:
                return None
            im = im.copy(); im.thumbnail((360, 260), Image.BILINEAR)
            return ImageTk.PhotoImage(im)
        self._tk_prev = thumb(max(0, n - 1)); self._tk_cur = thumb(n)
        if self._tk_prev:
            self.lbl_prev.configure(image=self._tk_prev)
        if self._tk_cur:
            self.lbl_cur.configure(image=self._tk_cur)

    def _apply(self):
        frames = sorted(n for n, v in self.accept.items() if v)
        if not frames:
            messagebox.showinfo("Fade-lora", "Нет принятых кандидатов.", parent=self); return
        if not messagebox.askyesno(
                "Fade-lora",
                f"Добавить {len(frames)} границ в scenes.txt? "
                f"База и существующие границы не меняются.", parent=self):
            return
        added = self.rv.fadelora_add_scenes(frames)
        messagebox.showinfo("Fade-lora",
                            f"Добавлено {added}. Не забудь Ctrl+S в главном окне.",
                            parent=self)
        self._refilter()   # добавленные теперь исключены


# ── аудит существующих границ: смещение / законна / возможно ложная ─────────
def audit_boundaries(emb, scenes_sorted, nframes, s, e, B,
                     W_narrow=4, W_wide=24, shift=3,
                     thr_legit=0.30, thr_move=0.40, move_margin=0.15):
    """Для каждой границы базы в [s,e] — профиль D на узком и широком окне +
    ближайший узкий пик в ±shift. Категории:
      'move'    — узкий пик clearly на m≠b (резкая склейка рядом, граница на
                  1–shift кадров мимо) → разрыв на m;
      'legit'   — широкое D ≥ thr_legit: содержание меняется на каком-то
                  масштабе (резкая / фейд-ин / тёмный стык) → граница верна;
      'suspect' — плоско и на узком, и на широком (нигде разрыва нет) →
                  возможно ложная база, на просмотр.
    Окна обрезаются по B (scenes.txt). Возврат:
      [(frame, cat, {narrow, wide, peak, peak_d})] по frame.
    Решение НИЧЕГО не меняет — только классифицирует; снятие/сдвиг делает
    человек кнопкой после просмотра кадров."""
    out = []
    for b in scenes_sorted:
        if b < s or b > e:
            continue
        dnar = {m: divergence(emb, m, W_narrow, nframes, B)
                for m in range(b - shift, b + shift + 1)}
        db = dnar.get(b, 0.0)
        m = max(dnar, key=lambda k: dnar[k])
        dm = dnar[m]
        dw = divergence(emb, b, W_wide, nframes, B)
        if m != b and dm >= thr_move and (dm - db) >= move_margin:
            cat, peak, peak_d = "move", m, dm
        elif dw >= thr_legit:
            cat, peak, peak_d = "legit", b, dw
        else:
            cat, peak, peak_d = "suspect", b, dw
        out.append((b, cat, dict(narrow=db, wide=dw, peak=peak, peak_d=peak_d)))
    return out


class FadeLoraAuditDialog(tk.Toplevel):
    """Аудит уже расставленных границ базы. Эмбеддит окрестности границ,
    считает узкое (W=4) и широкое (W=24) D, делит границы на законные /
    смещённые / возможно ложные. НИЧЕГО не удаляет молча: смещение чинится
    кнопкой «подвинуть», подозрительная снимается кнопкой «снять» — после
    того как ты глянул кадры до/после. Тёмное-в-тёмное и выходы из фейдов
    остаются законными (широкое окно видит смену содержания)."""
    BATCH = 16

    def __init__(self, reviewer):
        super().__init__(reviewer)
        self.rv = reviewer
        self.video = reviewer.video
        self.nframes = self.video.num_frames
        self.title("Fade-lora audit — проверка границ базы")
        self.geometry("1080x740")
        self.transient(reviewer)
        self._emb = None
        self.results = []
        self._tk_prev = self._tk_cur = None
        self._reclass_after = None
        s0 = reviewer._range_start if reviewer._range_start is not None else 0
        e0 = reviewer._range_end if reviewer._range_end is not None else self.nframes - 1
        self._build_ui(s0, e0)

    def _build_ui(self, s0, e0):
        top = ttk.Frame(self, padding=6); top.pack(fill=tk.X)
        ttk.Label(top, text="device:").pack(side=tk.LEFT)
        self.var_dev = tk.StringVar(value="cuda:0")
        ttk.Entry(top, textvariable=self.var_dev, width=9).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(top, text="диапазон:").pack(side=tk.LEFT)
        self.var_s = tk.IntVar(value=s0); self.var_e = tk.IntVar(value=e0)
        ttk.Entry(top, textvariable=self.var_s, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="–").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.var_e, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="Wузк:").pack(side=tk.LEFT, padx=(10, 0))
        self.var_wn = tk.IntVar(value=4)
        ttk.Spinbox(top, from_=2, to=12, width=4, textvariable=self.var_wn).pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="Wшир:").pack(side=tk.LEFT, padx=(8, 0))
        self.var_ww = tk.IntVar(value=24)
        ttk.Spinbox(top, from_=8, to=48, width=4, textvariable=self.var_ww).pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="±сдвиг:").pack(side=tk.LEFT, padx=(8, 0))
        self.var_sh = tk.IntVar(value=3)
        ttk.Spinbox(top, from_=1, to=8, width=4, textvariable=self.var_sh,
                    command=self._reclass).pack(side=tk.LEFT, padx=2)
        self.btn_run = ttk.Button(top, text="Аудит", command=self._run)
        self.btn_run.pack(side=tk.LEFT, padx=8)
        self.lbl_prog = ttk.Label(top, text=""); self.lbl_prog.pack(side=tk.LEFT, padx=8)

        ttk.Label(self, foreground="#b26a00", wraplength=1040, justify=tk.LEFT,
            text="Эмбеддит окрестности каждой границы (±Wшир). На CPU долго — "
                 "ставь torch cu128. Законные границы (резкие / фейд-ин / тёмные "
                 "стыки) не трогаются; решают пороги ниже. Снятие/сдвиг — кнопкой "
                 "после просмотра кадров, не автоматом."
            ).pack(anchor="w", padx=8, pady=2)

        thr = ttk.Frame(self, padding=(6, 2)); thr.pack(fill=tk.X)
        ttk.Label(thr, text="порог Dшир (законна, если ≥):").pack(side=tk.LEFT)
        self.var_legit = tk.DoubleVar(value=0.30)
        ttk.Scale(thr, from_=0.05, to=0.80, orient=tk.HORIZONTAL, variable=self.var_legit,
                  command=lambda _v: self._reclass_deb()).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.lbl_legit = ttk.Label(thr, text="0.30", width=6); self.lbl_legit.pack(side=tk.LEFT)
        ttk.Label(thr, text="   порог Dузк (смещение):").pack(side=tk.LEFT)
        self.var_move = tk.DoubleVar(value=0.40)
        ttk.Scale(thr, from_=0.10, to=0.90, orient=tk.HORIZONTAL, variable=self.var_move,
                  command=lambda _v: self._reclass_deb()).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.lbl_move = ttk.Label(thr, text="0.40", width=6); self.lbl_move.pack(side=tk.LEFT)

        filt = ttk.Frame(self, padding=(6, 0)); filt.pack(fill=tk.X)
        self.var_only = tk.BooleanVar(value=True)
        ttk.Checkbutton(filt, text="показывать только проблемные (move + suspect)",
                        variable=self.var_only, command=self._populate).pack(side=tk.LEFT)
        self.lbl_sum = ttk.Label(filt, text="", font=("Consolas", 9)); self.lbl_sum.pack(side=tk.LEFT, padx=16)

        body = ttk.Frame(self); body.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        left = ttk.Frame(body); left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        cols = ("cat", "frame", "dn", "dw", "peak")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse", height=22)
        for c, w, t in (("cat", 90, "Категория"), ("frame", 80, "Граница"),
                        ("dn", 80, "Dузк"), ("dw", 80, "Dшир"), ("peak", 110, "пик→")):
            self.tree.heading(c, text=t); self.tree.column(c, width=w, anchor="center")
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ttk.Scrollbar(left, orient="vertical", command=self.tree.yview).pack(side=tk.LEFT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_sel)
        # хоткеи на строке (как в сканере): Space — подвинуть (для СМЕЩЕНА),
        # Del/Backspace — снять границу (откат Ctrl+Z в главном окне)
        self.tree.bind("<space>", self._key_move)
        self.tree.bind("<Delete>", self._key_drop)
        self.tree.bind("<BackSpace>", self._key_drop)
        self.tree.tag_configure("legit", background="#e7f5e7")
        self.tree.tag_configure("move", background="#fff3bf")
        self.tree.tag_configure("suspect", background="#fdeaea")

        right = ttk.Frame(body); right.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 0))
        self.lbl_info = ttk.Label(right, text="", font=("TkDefaultFont", 10, "bold"),
                                  wraplength=380, justify=tk.LEFT)
        self.lbl_info.pack(anchor="w")
        imf = ttk.Frame(right); imf.pack()
        self.lbl_prev = ttk.Label(imf); self.lbl_prev.pack(side=tk.LEFT, padx=2)
        self.lbl_cur = ttk.Label(imf); self.lbl_cur.pack(side=tk.LEFT, padx=2)
        self.lbl_capt = ttk.Label(right, text="", font=("Consolas", 8)); self.lbl_capt.pack(anchor="w")
        act = ttk.Frame(right); act.pack(pady=8, fill=tk.X)
        self.btn_move = ttk.Button(act, text="Подвинуть границу → пик",
                                   command=self._do_move, state=tk.DISABLED)
        self.btn_move.pack(fill=tk.X, pady=2)
        self.btn_drop = ttk.Button(act, text="Снять границу",
                                   command=self._do_drop, state=tk.DISABLED)
        self.btn_drop.pack(fill=tk.X, pady=2)
        ttk.Label(right, foreground="gray", wraplength=380, justify=tk.LEFT,
            text="«Подвинуть» = Del старой + A на пике (разрыв там). «Снять» = "
                 "Del. Откат — Ctrl+Z в главном окне, сохранить — Ctrl+S."
            ).pack(anchor="w", pady=4)

        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)
        ttk.Label(right, text="Массовые действия:",
                  font=("TkDefaultFont", 9, "bold")).pack(anchor="w")
        self.btn_move_all = ttk.Button(right, text="Подвинуть все смещённые",
                                       command=self._move_all, state=tk.DISABLED)
        self.btn_move_all.pack(fill=tk.X, pady=2)
        self.btn_drop_all = ttk.Button(right, text="Снять все подозрительные",
                                       command=self._drop_all, state=tk.DISABLED)
        self.btn_drop_all.pack(fill=tk.X, pady=2)
        ttk.Label(right, foreground="#b00020", wraplength=380, justify=tk.LEFT,
            text="«Подвинуть все» безопасно (граница остаётся, меняется только "
                 "кадр), откат одним Ctrl+Z. «Снять все подозрительные» — НОЖ: "
                 "снесёт и ВЕРНЫЕ границы (тёмное-в-тёмное и слабые смены сидят в "
                 "этой категории). Жми только если уверен по этому фильму."
            ).pack(anchor="w", pady=4)

    # ---- запуск (фон) ----
    def _run(self):
        try:
            s = max(0, int(self.var_s.get())); e = min(self.nframes - 1, int(self.var_e.get()))
            ww = max(8, int(self.var_ww.get()))
        except Exception:
            messagebox.showerror("Audit", "параметры некорректны", parent=self); return
        if s >= e:
            messagebox.showerror("Audit", f"пустой диапазон {s}–{e}", parent=self); return
        self.scan_s, self.scan_e = s, e
        self.btn_run.configure(state="disabled")
        dev = self.var_dev.get().strip() or "cuda:0"
        threading.Thread(target=self._worker, args=(dev, s, e, ww), daemon=True).start()

    def _prog(self, t):
        self.after(0, lambda: self.lbl_prog.configure(text=t))

    def _worker(self, dev, s, e, ww):
        reader = None
        try:
            scenes = [b for b in sorted(set(self.rv.scenes)) if s <= b <= e]
            if not scenes:
                self.after(0, lambda: self._fail("в диапазоне нет границ")); return
            emb = get_embedder(dev)
            emb.reset_for(getattr(self.video, "avs_path", None), self.nframes)
            self._prog("загрузка модели…"); emb.load()
            if emb.device_note:
                self._prog(emb.device_note)
            reader = type(self.video)(self.video.avs_path)
            need = sorted({n for b in scenes
                           for n in range(max(0, b - ww), min(self.nframes, b + ww + 1))
                           if n not in emb.emb})
            for i in range(0, len(need), self.BATCH):
                batch = need[i:i + self.BATCH]
                pl, fr = [], []
                for n in batch:
                    im = reader.get_frame(n)
                    if im is not None:
                        fr.append(n); pl.append(im)
                if pl:
                    emb.store(fr, pl)
                note = (emb.device_note + "  ") if emb.device_note else ""
                self._prog(f"{note}эмбеддинг… {min(i + self.BATCH, len(need))}/{len(need)}")
            emb.save()   # сохранить кэш эмбеддингов на диск
            note = emb.device_note
            self.after(0, lambda: self._on_done(emb.emb, note))
        except Exception as ex:
            m = str(ex)
            self.after(0, lambda: self._fail(m))
        finally:
            if reader is not None:
                try:
                    reader.close()
                except Exception:
                    pass

    def _fail(self, m):
        self.lbl_prog.configure(text=""); self.btn_run.configure(state="normal")
        messagebox.showerror("Fade-lora audit", m, parent=self)

    def _on_done(self, emb, note):
        self._emb = emb
        self.btn_run.configure(state="normal")
        self.lbl_prog.configure(text=("CPU — " + note) if note else "готово")
        self._reclass()

    # ---- классификация (живая, пороги/сдвиг без переэмбеддинга) ----
    def _reclass_deb(self):
        self.lbl_legit.configure(text=f"{float(self.var_legit.get()):.2f}")
        self.lbl_move.configure(text=f"{float(self.var_move.get()):.2f}")
        if self._reclass_after is not None:
            try:
                self.after_cancel(self._reclass_after)
            except Exception:
                pass
        self._reclass_after = self.after(150, self._reclass)

    def _reclass(self):
        self._reclass_after = None
        if self._emb is None:
            return
        B = sorted(set(self.rv.scenes))
        self.results = audit_boundaries(
            self._emb, B, self.nframes, self.scan_s, self.scan_e, B,
            W_narrow=max(2, int(self.var_wn.get())),
            W_wide=max(8, int(self.var_ww.get())),
            shift=max(1, int(self.var_sh.get())),
            thr_legit=float(self.var_legit.get()),
            thr_move=float(self.var_move.get()))
        self._populate()

    def _populate(self):
        only = self.var_only.get()
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        nleg = nmov = nsus = 0
        for b, cat, d in self.results:
            if cat == "legit": nleg += 1
            elif cat == "move": nmov += 1
            else: nsus += 1
            if only and cat == "legit":
                continue
            peak = (f"→ {d['peak']} ({d['peak_d']:.2f})" if cat == "move" else "")
            label = {"legit": "законна", "move": "СМЕЩЕНА", "suspect": "ПОДОЗР."}[cat]
            self.tree.insert("", "end", iid=str(b),
                             values=(label, b, f"{d['narrow']:.3f}", f"{d['wide']:.3f}", peak),
                             tags=(cat,))
        self.lbl_sum.configure(
            text=f"границ: {nleg+nmov+nsus}   законных {nleg}   смещённых {nmov}   подозрительных {nsus}")
        self.btn_move_all.configure(
            text=f"Подвинуть все смещённые ({nmov})",
            state=("normal" if nmov else "disabled"))
        self.btn_drop_all.configure(
            text=f"Снять все подозрительные ({nsus})",
            state=("normal" if nsus else "disabled"))

    # ---- выбор / превью / действия ----
    def _sel(self):
        sel = self.tree.selection()
        if not sel:
            return None
        try:
            b = int(sel[0])
        except ValueError:
            return None
        for fb, cat, d in self.results:
            if fb == b:
                return (b, cat, d)
        return None

    def _on_sel(self, _e):
        r = self._sel()
        self.btn_move.configure(state="disabled")
        self.btn_drop.configure(state="disabled")
        if not r:
            return
        b, cat, d = r
        if cat == "move":
            self.lbl_info.configure(text=f"Граница {b}: СМЕЩЕНА. Резкий разрыв "
                                         f"на {d['peak']} (Dузк {d['peak_d']:.3f}). "
                                         f"На границе Dузк {d['narrow']:.3f}.")
            self.btn_move.configure(state="normal")
            self.btn_drop.configure(state="normal")
            self._show_pair(d['peak'])
            self.lbl_capt.configure(text=f"кадры {d['peak']-1} / {d['peak']} (предполагаемый разрыв)")
        elif cat == "suspect":
            self.lbl_info.configure(text=f"Граница {b}: ПОДОЗРИТЕЛЬНА. Содержания "
                                         f"не меняется ни узко (Dузк {d['narrow']:.3f}), "
                                         f"ни широко (Dшир {d['wide']:.3f}). Глянь кадры — "
                                         f"если разрыва нет, сними.")
            self.btn_drop.configure(state="normal")
            self._show_pair(b)
            self.lbl_capt.configure(text=f"кадры {b-1} / {b} (на границе)")
        else:
            self.lbl_info.configure(text=f"Граница {b}: законна (Dшир {d['wide']:.3f}). "
                                         f"Содержание меняется — резкая, фейд или тёмный стык.")
            self._show_pair(b)
            self.lbl_capt.configure(text=f"кадры {b-1} / {b}")

    def _show_pair(self, n):
        from PIL import Image, ImageTk
        def thumb(fr):
            im = self.video.get_frame(fr)
            if im is None:
                return None
            im = im.copy(); im.thumbnail((360, 260), Image.BILINEAR)
            return ImageTk.PhotoImage(im)
        self._tk_prev = thumb(max(0, n - 1)); self._tk_cur = thumb(n)
        if self._tk_prev:
            self.lbl_prev.configure(image=self._tk_prev)
        if self._tk_cur:
            self.lbl_cur.configure(image=self._tk_cur)

    def _do_move(self):
        r = self._sel()
        if not r or r[1] != "move":
            return
        b, _cat, d = r
        if self.rv.fadelora_move_scene(b, d['peak']):
            self.tree.delete(str(b))
            self.results = [x for x in self.results if x[0] != b]

    def _do_drop(self):
        r = self._sel()
        if not r:
            return
        b = r[0]
        from tkinter import messagebox as mb
        if not mb.askyesno("Снять границу",
                           f"Снять границу {b}? Откат — Ctrl+Z.", parent=self):
            return
        if self.rv.fadelora_remove_scene(b):
            self.tree.delete(str(b))
            self.results = [x for x in self.results if x[0] != b]

    def _next_after(self, iid):
        """iid следующей строки (или предыдущей, если была последней) — чтобы
        курсор оставался в списке и можно было жать подряд."""
        kids = self.tree.get_children()
        if iid not in kids:
            return None
        i = kids.index(iid)
        if i + 1 < len(kids):
            return kids[i + 1]
        if i - 1 >= 0:
            return kids[i - 1]
        return None

    def _advance(self, nxt):
        if nxt and nxt in self.tree.get_children():
            self.tree.selection_set(nxt)
            self.tree.see(nxt)
            self._on_sel(None)

    def _key_move(self, _e=None):
        """Space на строке: подвинуть границу на пик (только для СМЕЩЕНА)."""
        r = self._sel()
        if not r:
            return "break"
        b, cat, d = r
        if cat != "move":
            return "break"                     # двигать некуда (legit/suspect)
        nxt = self._next_after(str(b))
        if self.rv.fadelora_move_scene(b, d['peak']):
            self.tree.delete(str(b))
            self.results = [x for x in self.results if x[0] != b]
            self._advance(nxt)
        return "break"

    def _key_drop(self, _e=None):
        """Del/Backspace на строке: снять границу без подтверждения (откат
        Ctrl+Z в главном окне)."""
        r = self._sel()
        if not r:
            return "break"
        b = r[0]
        nxt = self._next_after(str(b))
        if self.rv.fadelora_remove_scene(b):
            self.tree.delete(str(b))
            self.results = [x for x in self.results if x[0] != b]
            self._advance(nxt)
        return "break"

    def _move_all(self):
        pairs = [(b, d['peak']) for b, cat, d in self.results if cat == "move"]
        if not pairs:
            return
        if not messagebox.askyesno(
                "Подвинуть все смещённые",
                f"Подвинуть {len(pairs)} смещённых границ на их пики? "
                f"Граница остаётся, меняется только кадр. Откат одним Ctrl+Z.",
                parent=self):
            return
        n = self.rv.fadelora_move_scenes(pairs)
        messagebox.showinfo("Fade-lora",
                            f"Подвинуто {n}. Ctrl+S в главном окне.", parent=self)
        self._reclass()

    def _drop_all(self):
        frames = [b for b, cat, _d in self.results if cat == "suspect"]
        if not frames:
            return
        if not messagebox.askyesno(
                "Снять все подозрительные",
                f"СНЯТЬ {len(frames)} подозрительных границ ПАЧКОЙ?\n\n"
                f"ВНИМАНИЕ: в этой категории есть и ВЕРНЫЕ границы (тёмное-в-"
                f"тёмное, слабые смены). Они тоже будут сняты. Откат — Ctrl+Z.",
                parent=self):
            return
        n = self.rv.fadelora_remove_scenes(frames)
        messagebox.showinfo("Fade-lora",
                            f"Снято {n}. Ctrl+S в главном окне.", parent=self)
        self._reclass()
