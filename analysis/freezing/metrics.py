# -*- coding: utf-8 -*-
"""性能指標（D10〜D16）と協調の補助指標（D21）．

すべての指標は平均を引いた変動から作る（D9）．tip は机座標 (u, v, n) [mm]．
"""
from dataclasses import dataclass

import numpy as np

from . import config as C


@dataclass
class Context:
    """1 試行の指標の計算に必要なもの（凍結なしの再構成から作り，サロゲートにも同じものを使う）."""
    Q: np.ndarray            # ターゲット周波数の正規直交基底 (N, k)（REM）
    M: np.ndarray = None     # 写像 (3, 2): [u, v, 1] → カーソル [cm]（ERR）
    target: np.ndarray = None
    r2: tuple = (np.nan, np.nan)
    max_lag: int = 0


def freq_basis(t, band, T=C.T, both_axes=True):
    """定数 + ターゲット周波数の sin・cos を QR で正規直交化した基底．band=None なら定数のみ."""
    cols = [np.ones_like(t)]
    if band is not None:
        ns = sorted(set(C.FREQS[band]["x"]) | set(C.FREQS[band]["y"])) if both_axes else C.FREQS[band]["x"]
        for n in ns:
            w = 2 * np.pi * n / T
            cols += [np.sin(w * t), np.cos(w * t)]
    Q, _ = np.linalg.qr(np.column_stack(cols))
    return Q


def fit_map(tip_ref, cursor):
    X = np.column_stack([tip_ref[:, 0], tip_ref[:, 1], np.ones(len(tip_ref))])
    M, *_ = np.linalg.lstsq(X, cursor, rcond=None)
    pred = X @ M
    r2 = 1 - ((cursor - pred) ** 2).sum(0) / ((cursor - cursor.mean(0)) ** 2).sum(0)
    return M, tuple(float(r) for r in r2)


def make_context(t, band, tip_ref=None, cursor=None, target=None, fs=C.FS):
    Q = freq_basis(t, band)
    ctx = Context(Q=Q, max_lag=int(round(C.LAGFREE_MAX_S * fs)))
    if cursor is not None and tip_ref is not None:
        ctx.M, ctx.r2 = fit_map(tip_ref, cursor)
        ctx.target = target
    return ctx


def _sd2(X):
    X = X - X.mean(0)
    return float(np.sqrt(np.sum(np.mean(X ** 2, axis=0))))


def lagfree_rms(pred, target, max_lag):
    best = np.inf
    for k in range(max_lag + 1):
        e = pred[k:] - target[:len(target) - k]
        best = min(best, float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))))
    return best


def compute(tip, ctx):
    """tip (N, 3) → 指標の dict．"""
    uv = tip[:, :2]
    out = {
        "AMP": _sd2(uv),
        "AMP_u": _sd2(uv[:, :1]),
        "AMP_v": _sd2(uv[:, 1:]),
        "HGT": _sd2(tip[:, 2:]),
    }
    R = uv - ctx.Q @ (ctx.Q.T @ uv)
    out["REM"] = float(np.sqrt(np.sum(np.mean(R ** 2, axis=0))))
    if ctx.M is not None:
        pred = np.column_stack([uv, np.ones(len(uv))]) @ ctx.M
        e = pred - ctx.target
        out["ERR"] = float(np.sqrt(np.mean(np.sum(e ** 2, axis=1))))
        out["ERR_LF"] = lagfree_rms(pred, ctx.target, ctx.max_lag)
    else:
        out["ERR"] = out["ERR_LF"] = np.nan
    return out


def log_ratio(surr, ref, metric):
    return float(np.log10(max(surr, C.FLOOR[metric]) / max(ref, C.FLOOR[metric])))


def coordination(A, L, B, fk, joint_alone, values, tip_ref):
    """協調の補助指標（D21）．"""
    r = float(np.corrcoef(A[:, 2], A[:, 3])[0, 1])
    tip0 = fk(np.broadcast_to(values, A.shape).copy(), L, B)
    var_tip = np.sum(np.var(tip_ref[:, :2], axis=0))
    s = 0.0
    shares = {}
    for name, cols in C.JOINT_UNITS.items():
        c = fk(joint_alone(A, cols, values), L, B) - tip0
        v = float(np.sum(np.var(c[:, :2], axis=0)))
        shares[name] = v
        s += v
    Z = (A - A.mean(0)) / np.maximum(A.std(0), 1e-9)
    ev = np.linalg.eigvalsh(np.cov(Z.T))[::-1]
    n90 = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)
    out = {"r_humrot_elflex": r, "cancel_index": float(s / var_tip), "pca_n90": n90}
    for k, v in shares.items():
        out[f"alone_var_{k}"] = v / var_tip
    return out
