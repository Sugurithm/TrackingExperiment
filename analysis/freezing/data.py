# -*- coding: utf-8 -*-
"""データの読み込み（読み取りのみ．recordings/ には書き込まない）．

  sessions(dpi)        : 9 名のセッション（400 dpi は analysis_config，800 dpi はフォルダ名から探す）
  load_task_trial()    : 1 試行の関節（60 Hz・2400 点・3 Hz），カーソル・ターゲット，成績
  load_static_trial()  : 静止試行（trial_00_static_pre，10 s）
  desk_frame()         : 机座標（D3）
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as C
import utilities as U                   # analysis/utilities.py
import tsfresh_common as TC              # analysis/tsfresh/tsfresh_common.py

_NAME_RE = re.compile(r"aim_([A-Za-z]+?)(\d+)_")


@dataclass
class Sess:
    person: str
    group: str
    name: str
    dpi: int
    dir: Path


@dataclass
class TrialRec:
    person: str
    band: str
    seed: int
    dir: Path
    t: np.ndarray
    J: dict                      # 関節 → (N, 3) [mm] カメラ座標
    cursor: np.ndarray = None    # (N, 2) [cm]
    target: np.ndarray = None
    perf: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def id(self):
        return f"{self.person}_{self.band}_s{self.seed}"


def sessions(dpi=C.DPI_MAIN):
    out = []
    for e in C.SESSIONS:
        d = C.ROOT / e["dir"]
        m = _NAME_RE.match(d.name)
        name = m.group(1)
        if dpi != int(m.group(2)):
            cands = sorted((C.ROOT / "recordings").glob(f"aim_{name}{dpi}_*"))
            if len(cands) != 1:
                raise FileNotFoundError(f"{name} の {dpi} dpi のセッションが 1 つに決まりません: {cands}")
            d = cands[0]
        out.append(Sess(e["person"], e["group"], name, dpi, d))
    return out


def _shift(x, lag_s, fs):
    """時系列を lag_s だけ遅らせる（正 = 遅らせる）．端は端の値で埋める．"""
    n = np.arange(len(x)) / fs
    return np.column_stack([np.interp(n - lag_s, n, x[:, k]) for k in range(x.shape[1])])


def estimate_hand_lag(J, fs=C.FS, max_s=C.LAG_SEARCH_S):
    """hand モデルの手首が pose モデルの手首に対して何秒遅れているか（速度の相互相関）．"""
    a = np.gradient(J["wrist_pose"], axis=0)
    b = np.gradient(J["wrist"], axis=0)
    a, b = a - a.mean(0), b - b.mean(0)
    K = int(round(max_s * fs))
    lags = np.arange(-K, K + 1)
    cc = []
    for k in lags:
        if k >= 0:
            cc.append(np.sum(a[:len(a) - k] * b[k:]))
        else:
            cc.append(np.sum(a[-k:] * b[:len(b) + k]))
    cc = np.asarray(cc)
    i = int(np.argmax(cc))
    # 放物線で補間
    if 0 < i < len(cc) - 1:
        y0, y1, y2 = cc[i - 1], cc[i], cc[i + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    else:
        d = 0.0
    return (lags[i] + d) / fs


def _screen(task, grid, T):
    d = task[(task["t"] >= 0) & (task["t"] < T)]
    out = {}
    for name in ["cursor", "target"]:
        out[name] = np.column_stack([np.interp(grid, d["t"], d[f"{name}_{ax}_cm"]) for ax in "xy"])
    return out


def load_task_trial(sess, trial, fc=C.FC, lag_correct=False):
    task = U.read_task(trial.dir)
    grid, J, info = TC.load_joints_fixed(trial.dir, task, C.JOINTS, C.T, C.FS, fc)
    info["hand_lag_s"] = estimate_hand_lag(J)
    if lag_correct:
        for j in C.HAND_MODEL_POINTS:          # hand モデルの点を進めて pose に合わせる
            J[j] = _shift(J[j], -info["hand_lag_s"], C.FS)
    scr = _screen(task, grid, C.T)
    y, _ = TC.targets_y(task, trial.band, C.FREQS, C.T)
    return TrialRec(sess.person, trial.band, trial.seed, trial.dir, grid, J,
                    scr["cursor"], scr["target"], y, info)


def load_static_trial(sess, fc=C.FC):
    d = sess.dir / C.STATIC_TRIAL
    task = U.read_task(d)
    T = C.STATIC_T - 1.0 / C.FS        # 記録の終わりが 10 s ちょうどに届かないので 1 点短くする
    grid, J, info = TC.load_joints_fixed(d, task, C.JOINTS, T, C.FS, fc)
    return TrialRec(sess.person, "static", 0, d, grid, J, None, None, {}, info)


def task_trials(sess):
    return [t for t in U.find_trials(sess.dir, C.ATTEMPT) if t.band in C.BANDS and t.seed in C.SEEDS]


def desk_frame(mcp3_list):
    """机座標の基底 B (3, 3)．行 = (u, v, n)．n は机の法線（カメラの上 = −y 側）．D3."""
    X = np.vstack([m - m.mean(0) for m in mcp3_list])
    w, V = np.linalg.eigh(np.cov(X.T))
    n = V[:, 0]
    if n[1] > 0:                      # カメラ y は下向き．上向きの法線は y < 0
        n = -n
    ex = np.array([1.0, 0.0, 0.0])
    u = ex - (ex @ n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return np.vstack([u, v, n]), {"normal_sd_mm": float(np.sqrt(w[0])),
                                  "inplane_sd_mm": [float(np.sqrt(w[1])), float(np.sqrt(w[2]))]}
