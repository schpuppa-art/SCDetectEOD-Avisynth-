# Scene Review + Vector Detector — an extension of SCDetectEOD

Companion tools for [**SCDetectEOD**](https://github.com/schpuppa-art/SCDetectEOD-Avisynth-),
the AviSynth+ shot-boundary detector. SCDetectEOD writes a `scenes.txt` of cut
frames; these tools let you **review** that list by hand and **detect the cuts
SCDetectEOD misses or misplaces** using image embeddings.

They do **not** edit video. They edit one thing: the `scenes.txt` that every
scene-aware filter downstream reads — the same file SCDetectEOD produces.

---

## Why an extension

SCDetectEOD is a histogram/SSIM detector: cheap, runs over the whole film in
minutes, correct on the large majority of boundaries. But its metrics react to
**brightness**, so on archival material three errors remain:

- **misses (FN)** — gradual fades and dark-to-dark transitions, where the
  frame-to-frame jump is small;
- **misplacements** — the boundary lands a few frames off the real cut
  (e.g. a systematic lag of a couple of frames);
- **false positives (FP)** — a boundary on a film splice, brightness flash, or
  damaged frame where no scene change exists.

This extension adds a second, independent signal — **content change**, measured
with frozen DINOv2 image embeddings — that is robust to brightness and sees
fades. The two detectors cover each other's blind spots, so the pipeline keeps
both: **SCDetectEOD over everything (cheap), the vector layer on its remainder.**
`scenes.txt` is the shared protocol between them.

---

## Components

- **`scenes_review.py`** — the review table ("монтажный стол"). Opens a video
  through the AviSynth+ C API and a `scenes.txt`, walks the boundaries
  (before/after frame pairs), and lets you add / remove / move boundaries by
  hand. Reads and writes the same `scenes.txt` SCDetectEOD and the plugins use
  (same frame numbering, atomic save).
- **`fade_lora.py`** — the embedding detector (a module of the table, not a
  standalone). Three tools, reached from the toolbar:

  | Tool | Fixes which SCDetectEOD error | What it does |
  |------|-------------------------------|--------------|
  | **Fade-lora probe** | (measurement) | From ground-truth labels you mark in the Debug datasheet, reports whether the embedding axis separates *this film's* missed cuts from confusable non-cuts — robust gap + F0.5 threshold. A go/no-go gate before scanning. |
  | **Fade-scan** | misses (FN) | Embeds the film, computes a windowed content-divergence `D` per frame, proposes local-maxima peaks that are **not** already boundaries. Live threshold slider tunes recall to the material; accepted candidates are added to `scenes.txt` **additively** — the SCDetectEOD list is never overwritten. |
  | **Fade-audit** | misplacements + FP | For each existing boundary, a narrow (W=4) and wide (W=24) window profile classifies it: *legit* (content changes at some scale — hard cut, fade-in, dark cut), *misaligned* (sharp narrow peak a few frames away → move), *suspect* (flat at every scale → possible false positive). Nothing changes automatically; you confirm by eye. |

  Audit hotkeys mirror the scanner: `Space` moves a misaligned boundary to its
  peak, `Del` drops a boundary; both undo with `Ctrl+Z`. A "move all misaligned"
  button fixes a systematic lag in one click.

**Blind spot, stated plainly:** the embedding axis cannot tell apart
**dark-to-dark** real cuts — two near-identical dark scenes — because there is no
content difference for the model to see. Those stay manual, same as for
SCDetectEOD. Fades, hard cuts, and ordinary transitions are handled.

---

## Requirements

- **Python 3.10+** (developed on 3.13) with **Tkinter** (bundled with CPython).
- **AviSynth+** with `avisynth.dll` reachable — frames are pulled through the
  AviSynth+ C API. The same SCDetectEOD `.avs` that produced `scenes.txt` is
  used, so frame numbering matches by construction.
- Python packages: `numpy`, `Pillow`, and for the vector detector `torch` +
  `torchvision` (see `requirements.txt`).
- Optional: `windnd` (drag-and-drop), and `avs2pipemod` / `ffmpeg` /
  `DGIndexNV` for the in-app "analyze a new video" / cache helpers (located via
  the `AVS2PIPEMOD` env var, `PATH`, or common install paths).

### GPU note (RTX 50xx / Blackwell)

The detector runs DINOv2 (ViT-S/14). On Blackwell cards (sm_120, e.g.
RTX 5070 Ti) install a CUDA 12.8 build of PyTorch, otherwise the GPU is unused:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Do **not** install `xformers` unless it ships sm_120 kernels — an incompatible
build makes DINOv2 crash. Without it DINOv2 falls back to standard attention
(harmless `xFormers is not available` warnings). The code also auto-falls back
to CPU and reports why if the GPU capability is unsupported.

```
pip install -r requirements.txt
```

---

## Usage

```
python scenes_review.py
```

Drop a video and its SCDetectEOD `scenes.txt` onto the window (or open via the
toolbar; if none is found you can run the detector from inside the app).

Flow on a new film:

1. **Walk the boundaries** (`Space` / `PgUp`/`PgDn`): drop false ones with
   `Del`, add obvious misses with `A`. This also collects examples for step 2.
2. **Mark a problem range** (`Ctrl+[` / `Ctrl+]`) → **Debug…** → label frames
   `c` (cut), `n` (not a cut), `u` (unsure). Ground truth for the probe.
3. **Fade-lora probe** → confirms the embedding axis separates this film's
   missed cuts; gives a starting threshold.
4. **Fade-scan…** over the whole film → drag the threshold, review candidates
   (frames before/after, `±1` nudge, `Space` toggle), **add to scenes.txt**.
5. **Fade-audit…** → **Move all misaligned** (systematic lag in one click),
   eyeball *suspect* boundaries, drop the genuine false ones.
6. `Ctrl+S` to save. `Ctrl+Z` undoes any change.

### Embedding cache

The first scan/audit/probe embeds the film once and writes a float16 cache
beside the `.avs` (`<avs>.dinov2_vits14.emb.npz`, ~75 MB / 100k frames), shared
across all three tools and reloaded instantly next session. It is invalidated
automatically when the `.avs` changes (mtime/size), `num_frames` changes, or the
model/crop changes — if you edit a source the `.avs` only references, re-save the
`.avs` to force a recompute. Cache files are git-ignored.

---

## `scenes.txt` format (shared with SCDetectEOD)

Plain text, one integer frame number per line; an optional `#` comment may
follow (SCDetectEOD writes its metrics there); blank lines ignored. Frame 0 is
not listed — the first number is the first boundary after the clip start. See
`example/scuts.avs.scenes.txt`.

```
2685  # dHistY=542 dHistUV=308 dMeanY=11 meanY=70 ssim=489 t_ratio=823
```

Both machine- and human-readable, and interchangeable with any tool that
understands the same format.

---

## License

MIT © 2026 Shurik Pronkin. See `LICENSE`.
