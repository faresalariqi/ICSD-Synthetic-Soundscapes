"""Shared helpers for the ICSD Colab notebooks (data prep + feature extraction).

Folder layout this expects on Google Drive (change DRIVE_ROOT if yours differs):
    MyDrive/ICSD/zips/train.zip        -> contains train/{real_strong_train,synth_strong_train,weak}/*.wav
    MyDrive/ICSD/zips/validation.zip   -> contains validation/strong_val/*.wav
    MyDrive/ICSD/zips/test.zip         -> contains test/{real_strong_test,synth_strong_test}/*.wav
    MyDrive/ICSD/metadata/...          -> train/*.tsv, validation/*.tsv, test/*.tsv
                                          (or MyDrive/ICSD/zips/metadata.zip)
"""
import os
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
import soundfile as sf

DRIVE_ROOT = os.environ.get("ICSD_DRIVE_ROOT", "/content/drive/MyDrive/ICSD")
ZIP_DIR = os.path.join(DRIVE_ROOT, "zips")
META_DIR = os.path.join(DRIVE_ROOT, "metadata")
WORK_DIR = os.path.join(DRIVE_ROOT, "work")          # manifests + features are saved here
LOCAL_ROOT = os.environ.get("ICSD_LOCAL_ROOT", "/content/ICSD_local")  # fast local disk
LOCAL_AUDIO = os.path.join(LOCAL_ROOT, "audio")
LOCAL_META = os.path.join(LOCAL_ROOT, "metadata")

SR = 16000
CLIP_SEC = 10.0
CLIP_LEN = int(SR * CLIP_SEC)

# subset folder name -> (split, metadata tsv relative to the metadata folder, domain)
SUBSETS = {
    "real_strong_train": ("train", "train/real_strong_train.tsv", "real"),
    "synth_strong_train": ("train", "train/synth_strong_train.tsv", "synth"),
    "weak": ("train", "train/weak.tsv", "weak"),
    "strong_val": ("validation", "validation/strong_val.tsv", "mixed"),
    "real_strong_test": ("test", "test/real_strong_test.tsv", "real"),
    "synth_strong_test": ("test", "test/synth_strong_test.tsv", "synth"),
}
SPLITS = ["train", "validation", "test"]


# ----------------------------------------------------------------------------- data staging
def _find_dir_containing(name, root):
    for dirpath, dirnames, _ in os.walk(root):
        if os.path.basename(dirpath) == name:
            return dirpath
    return None


def stage_audio(splits=SPLITS, verbose=True):
    """Copy each split zip from Drive to local disk and unzip it once per Colab session.

    Reading thousands of small files straight from Drive is slow and can hit Drive quotas,
    so we always work from the local copy."""
    os.makedirs(LOCAL_AUDIO, exist_ok=True)
    for split in splits:
        marker = os.path.join(LOCAL_AUDIO, f".{split}_done")
        if os.path.exists(marker):
            if verbose:
                print(f"[{split}] already unzipped")
            continue
        src = os.path.join(ZIP_DIR, f"{split}.zip")
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing {src}. Upload {split}.zip to {ZIP_DIR}.")
        tmp = os.path.join(LOCAL_ROOT, f"{split}.zip")
        if verbose:
            print(f"[{split}] copying {os.path.getsize(src)/1e9:.2f} GB from Drive ...")
        shutil.copy(src, tmp)
        if verbose:
            print(f"[{split}] unzipping ...")
        try:
            subprocess.run(["unzip", "-q", "-o", tmp, "-d", LOCAL_AUDIO], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            with zipfile.ZipFile(tmp) as z:
                z.extractall(LOCAL_AUDIO)
        os.remove(tmp)
        open(marker, "w").close()
    return locate_subsets()


def stage_metadata():
    """Use MyDrive/ICSD/metadata if present, otherwise unzip zips/metadata.zip locally."""
    if os.path.isdir(META_DIR) and _find_dir_containing("train", META_DIR):
        root = META_DIR
    else:
        src = os.path.join(ZIP_DIR, "metadata.zip")
        if not os.path.exists(src):
            raise FileNotFoundError(f"Put the metadata folder at {META_DIR} or upload {src}")
        os.makedirs(LOCAL_META, exist_ok=True)
        with zipfile.ZipFile(src) as z:
            z.extractall(LOCAL_META)
        root = LOCAL_META
    # the tsv tree may be nested one level (e.g. metadata/metadata/train)
    train_dir = _find_dir_containing("train", root)
    return os.path.dirname(train_dir)


def locate_subsets(root=None):
    root = root or LOCAL_AUDIO
    found = {}
    for name in SUBSETS:
        d = _find_dir_containing(name, root)
        if d is not None:
            found[name] = d
    return found


# ----------------------------------------------------------------------------- audio
def load_clip(path, sr=SR, length=CLIP_LEN):
    """Mono float32 at `sr`, padded / cropped to exactly `length` samples.
    Returns (wave, original_num_samples_at_sr)."""
    x, file_sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        import librosa
        x = librosa.resample(x, orig_sr=file_sr, target_sr=sr)
    n = len(x)
    if n < length:
        x = np.pad(x, (0, length - n))
    elif n > length:
        x = x[:length]
    return x.astype(np.float32), n


def load_manifest():
    p = os.path.join(WORK_DIR, "manifest.csv")
    if not os.path.exists(p):
        raise FileNotFoundError("Run notebook 01 first: manifest.csv not found in " + WORK_DIR)
    return pd.read_csv(p)


# ----------------------------------------------------------------------------- frame targets
def frame_targets(events, filenames, n_frames=50, clip_sec=CLIP_SEC,
                  classes=("Infantcry", "Snoring")):
    """Strong-label matrix (n_files, n_frames, n_classes); a frame is active if it overlaps an event."""
    idx = {f: i for i, f in enumerate(filenames)}
    Y = np.zeros((len(filenames), n_frames, len(classes)), dtype=np.uint8)
    step = clip_sec / n_frames
    for r in events.itertuples(index=False):
        i = idx.get(r.filename)
        if i is None or r.event_label not in classes:
            continue
        a = int(np.floor(r.onset / step))
        b = int(np.ceil(r.offset / step))
        Y[i, max(a, 0):min(b, n_frames), classes.index(r.event_label)] = 1
    return Y
