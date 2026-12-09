"""Experiment helpers for notebook 03: data loading from cached features, models, training,
pseudo-labelling, metrics (segment-based F1, intersection-based F1, clip-level AUC) and bootstrap CIs."""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import median_filter
from sklearn.metrics import roc_auc_score

CLASSES = ["Infantcry", "Snoring"]
N_FRAMES = 50
FRAME_S = 0.2
CLIP_S = 10.0


# ============================================================================ data
def load_features(feat_dir, name, keys, filenames):
    """Load cached shards of one encoder, ordered like `filenames`."""
    pos = {f: i for i, f in enumerate(filenames)}
    out = {}
    files = [f for f in sorted(glob.glob(os.path.join(feat_dir, name, "*.npz")))
             if not f.endswith("text_prompts.npz")]
    for path in files:
        z = np.load(path)
        idx = np.array([pos[f] for f in z["filenames"]])
        for k in keys:
            if k not in out:
                out[k] = np.zeros((len(filenames),) + z[k].shape[1:], dtype=z[k].dtype)
            out[k][idx] = z[k]
    return out


def frame_valid_mask(durations, n_frames=N_FRAMES, frame_s=FRAME_S):
    """True for frames whose centre lies inside the real (unpadded) audio."""
    centres = (np.arange(n_frames) + 0.5) * frame_s
    return centres[None, :] < np.asarray(durations)[:, None]


def frame_targets(events, filenames, n_frames=N_FRAMES, frame_s=FRAME_S):
    idx = {f: i for i, f in enumerate(filenames)}
    Y = np.zeros((len(filenames), n_frames, len(CLASSES)), dtype=np.float32)
    for r in events.itertuples(index=False):
        i = idx.get(r.filename)
        if i is None or r.event_label not in CLASSES:
            continue
        a, b = int(np.floor(r.onset / frame_s)), int(np.ceil(r.offset / frame_s))
        Y[i, max(a, 0):min(b, n_frames), CLASSES.index(r.event_label)] = 1
    return Y


def clip_targets(labels):
    return np.stack([[c in str(l).split(",") for c in CLASSES] for l in labels]).astype(np.float32)


# ============================================================================ model
class FrameHead(nn.Module):
    """Small temporal head on top of frozen frame embeddings: LN -> Linear -> Conv1d -> BiGRU -> Linear."""

    def __init__(self, d_in, hidden=128, n_cls=len(CLASSES), dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.GELU())
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_cls))

    def forward(self, x):                      # (B, T, D) -> logits (B, T, C)
        h = self.inp(x)
        h = h + torch.relu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        h, _ = self.gru(h)
        return self.out(h)


def linear_softmax_pool(p, valid):
    """Clip probability from frame probabilities (MIL pooling), padded frames ignored."""
    v = valid.unsqueeze(-1).float()
    return (p * p * v).sum(1) / (p * v).sum(1).clamp_min(1e-6)


class Normaliser:
    """Per-domain feature standardisation. Statistics come from *unlabelled* audio of each domain."""

    def __init__(self):
        self.stats = {}

    def fit(self, key, X, valid):
        f = X[valid].astype(np.float32)
        self.stats[key] = (f.mean(0), f.std(0) + 1e-5)

    def __call__(self, key, X):
        m, s = self.stats[key]
        return ((X.astype(np.float32) - m) / s).astype(np.float16)


def train_head(X, items, d_in, seed=0, epochs=20, batch=64, lr=1e-3, device="cpu",
               group_share=None, steps_per_epoch=None, verbose=False):
    """items: dict with arrays over training samples:
         idx (n,), yf (n,T,C) frame targets, mf (n,T,C) frame-loss mask, yc (n,C) clip targets,
         mc (n,) clip-loss flag, valid (n,T), group (n,) group id for balanced sampling.
       group_share: {group_id: share of each batch}; default = proportional."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed); np.random.seed(seed)
    model = FrameHead(d_in).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n = len(items["idx"])
    groups = items["group"]
    if group_share:
        w = np.zeros(n)
        for gid, share in group_share.items():
            sel = groups == gid
            if sel.any():
                w[sel] = share / sel.sum()
        w = w / w.sum()
    else:
        w = np.full(n, 1.0 / n)
    steps = steps_per_epoch or int(np.ceil(n / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    wt = torch.tensor(w, dtype=torch.double)
    for ep in range(epochs):
        model.train()
        draws = torch.multinomial(wt, steps * batch, replacement=True, generator=g).numpy()
        tot = 0.0
        for s in range(steps):
            b = draws[s * batch:(s + 1) * batch]
            x = torch.from_numpy(X[items["idx"][b]].astype(np.float32)).to(device)
            yf = torch.from_numpy(items["yf"][b]).to(device)
            mf = torch.from_numpy(items["mf"][b]).to(device)
            yc = torch.from_numpy(items["yc"][b]).to(device)
            mc = torch.from_numpy(items["mc"][b]).to(device)
            valid = torch.from_numpy(items["valid"][b]).to(device)
            logits = model(x)
            lf = (bce(logits, yf) * mf).sum() / mf.sum().clamp_min(1.0)
            pc = linear_softmax_pool(torch.sigmoid(logits), valid).clamp(1e-6, 1 - 1e-6)
            lc_all = -(yc * torch.log(pc) + (1 - yc) * torch.log(1 - pc)).mean(1)
            lc = (lc_all * mc).sum() / mc.sum().clamp_min(1.0)
            loss = lf + lc
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        if verbose:
            print(f"  epoch {ep + 1}/{epochs} loss {tot / steps:.4f}")
    return model


@torch.no_grad()
def predict(model, X, idx, valid, device="cpu", batch=256, smooth=5):
    """Frame probabilities (n, T, C), median-smoothed over `smooth` frames, padded frames set to 0."""
    model.eval()
    out = []
    for s in range(0, len(idx), batch):
        x = torch.from_numpy(X[idx[s:s + batch]].astype(np.float32)).to(device)
        out.append(torch.sigmoid(model(x)).cpu().numpy())
    P = np.concatenate(out)
    if smooth and smooth > 1:
        P = median_filter(P, size=(1, smooth, 1), mode="nearest")
    return P * valid[:, :, None]


def pseudo_labels(P, valid, hi=0.9, lo=0.1):
    """Confident frames only: p>hi -> 1, p<lo -> 0, otherwise excluded from the loss."""
    yf = (P > hi).astype(np.float32)
    mf = (((P > hi) | (P < lo)) & valid[:, :, None]).astype(np.float32)
    return yf, mf


# ============================================================================ metrics
def _runs(binary):
    """Contiguous active runs of a 1-D boolean array -> list of (start_frame, end_frame)."""
    b = np.r_[False, binary, False].astype(np.int8)
    d = np.diff(b)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _inter(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def file_stats(P, thr, gt_events, durations, frame_s=FRAME_S, seg_len=1.0, dtc=0.5, gtc=0.5):
    """Per-file counts so metrics can be bootstrapped by resampling files.
    Returns dict of arrays (n_files, n_classes):
      seg_tp, seg_fp, seg_fn             (segment-based, 1-s segments)
      int_nsys, int_fp, int_nref, int_det (intersection-based, DCASE/PSDS definitions, no cross-triggers)"""
    n, T, Cn = P.shape
    keys = ["seg_tp", "seg_fp", "seg_fn", "int_nsys", "int_fp", "int_nref", "int_det"]
    S = {k: np.zeros((n, Cn)) for k in keys}
    for i in range(n):
        dur = float(durations[i])
        nseg = int(np.ceil(dur / seg_len - 1e-9))
        for c, cls in enumerate(CLASSES):
            dets = [(a * frame_s, min(b * frame_s, dur)) for a, b in _runs(P[i, :, c] > thr[c])]
            dets = [d for d in dets if d[1] > d[0]]
            refs = [(on, off) for on, off, lab in gt_events.get(i, []) if lab == cls]
            # segment-based
            sys_seg = np.zeros(nseg, bool); ref_seg = np.zeros(nseg, bool)
            for arr, evs in ((sys_seg, dets), (ref_seg, refs)):
                for on, off in evs:
                    a, b = int(np.floor(on / seg_len)), int(np.ceil(off / seg_len - 1e-9))
                    arr[max(a, 0):min(max(b, a + 1), nseg)] = True
            S["seg_tp"][i, c] = (sys_seg & ref_seg).sum()
            S["seg_fp"][i, c] = (sys_seg & ~ref_seg).sum()
            S["seg_fn"][i, c] = (~sys_seg & ref_seg).sum()
            # intersection-based
            ok = []
            for d0, d1 in dets:
                cover = sum(_inter(d0, d1, r0, r1) for r0, r1 in refs)
                ok.append(cover / (d1 - d0) >= dtc - 1e-9)
            S["int_nsys"][i, c] = len(dets)
            S["int_fp"][i, c] = len(dets) - sum(ok)
            S["int_nref"][i, c] = len(refs)
            S["int_det"][i, c] = sum(
                sum(_inter(d0, d1, r0, r1) for (d0, d1), k in zip(dets, ok) if k) / (r1 - r0) >= gtc - 1e-9
                for r0, r1 in refs)
    return S


def _f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def metrics_from_stats(S, sel=None):
    sel = slice(None) if sel is None else sel
    out = {}
    for c, cls in enumerate(CLASSES):
        tp, fp, fn = (S[k][sel, c].sum() for k in ("seg_tp", "seg_fp", "seg_fn"))
        out[f"segF1_{cls}"] = 2 * tp / max(2 * tp + fp + fn, 1)
        nsys, nfp, nref, ndet = (S[k][sel, c].sum() for k in ("int_nsys", "int_fp", "int_nref", "int_det"))
        prec = ndet / (ndet + nfp) if (ndet + nfp) else 0.0      # sed_scores_eval definition
        rec = ndet / nref if nref else 0.0
        out[f"interF1_{cls}"] = _f1(prec, rec)
    out["segF1_macro"] = np.mean([out[f"segF1_{c}"] for c in CLASSES])
    out["interF1_macro"] = np.mean([out[f"interF1_{c}"] for c in CLASSES])
    return out


def clip_metrics(P, Yc, valid):
    """Clip score = max over real frames. AUC per class; cry recall/false-alarm at the frame threshold."""
    score = (P * valid[:, :, None]).max(1)
    out = {}
    for c, cls in enumerate(CLASSES):
        y = Yc[:, c]
        out[f"clipAUC_{cls}"] = roc_auc_score(y, score[:, c]) if 0 < y.sum() < len(y) else np.nan
    return out, score


def evaluate(P, thr, events_by_idx, durations, Yc, valid, n_boot=1000, seed=0):
    S = file_stats(P, thr, events_by_idx, durations)
    m = metrics_from_stats(S)
    cm, score = clip_metrics(P, Yc, valid)
    m.update(cm)
    pred = score >= np.asarray(thr)[None]
    cry, sn = Yc[:, 0] == 1, Yc[:, 0] == 0
    m["cry_clip_recall"] = pred[cry, 0].mean() if cry.any() else np.nan
    m["cry_false_alarm_rate"] = pred[sn, 0].mean() if sn.any() else np.nan
    if n_boot:
        rng = np.random.default_rng(seed)
        n = len(P)
        boots = [metrics_from_stats(S, rng.integers(0, n, n)) for _ in range(n_boot)]
        for k in ("segF1_macro", "interF1_macro", "segF1_Infantcry", "interF1_Infantcry"):
            v = np.array([b[k] for b in boots])
            m[k + "_lo"], m[k + "_hi"] = np.percentile(v, [2.5, 97.5])
    return m, S


def tune_thresholds(P, events_by_idx, durations, grid=np.round(np.arange(0.1, 0.91, 0.05), 2)):
    """Per-class threshold maximising segment F1 (used on SYNTHETIC validation only)."""
    best = []
    for c, cls in enumerate(CLASSES):
        scores = []
        for t in grid:
            thr = [t if j == c else 0.5 for j in range(len(CLASSES))]
            S = file_stats(P, thr, events_by_idx, durations)
            scores.append(metrics_from_stats(S)[f"segF1_{cls}"])
        best.append(float(grid[int(np.argmax(scores))]))
    return best


def events_by_index(events, filenames):
    pos = {f: i for i, f in enumerate(filenames)}
    out = {}
    for r in events.itertuples(index=False):
        if r.filename in pos:
            out.setdefault(pos[r.filename], []).append((float(r.onset), float(r.offset), r.event_label))
    return out
