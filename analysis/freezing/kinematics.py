# -*- coding: utf-8 -*-
"""関節表現・順運動学・凍結（D4〜D8）．

関節表現と FK は experiment/lib/angles.py（dof6，from_dof）をそのまま使う．
  上腕 = 肩→肘（pose），前腕 = 肘→手首（pose: wrist_pose），手 = 手首→MCP3（hand: wrist → mcp3）
手のベクトルを pose の手首に付け替えて dof6 に渡すことで，hand と pose のずれを 1 本に持ち込まない．
"""
import numpy as np

import angles as ANG                     # experiment/lib/angles.py

from . import config as C


def to_dof(J, up):
    """関節の点 → (A (N,6) [deg], L (N,3) [mm])．"""
    sh, el, wp = J["shoulder"], J["elbow"], J["wrist_pose"]
    hvec = J["mcp3"] - J["wrist"]
    A = ANG.dof6(sh, el, wp, wp + hvec, up=up)
    L = np.column_stack([np.linalg.norm(el - sh, axis=1),
                         np.linalg.norm(wp - el, axis=1),
                         np.linalg.norm(hvec, axis=1)])
    return A, L


def seglen(L, mode=C.SEGLEN_MAIN):
    if mode == "fixed":
        return np.broadcast_to(np.median(L, axis=0), L.shape).copy()
    if mode == "actual":
        return L
    raise ValueError(mode)


def fk(A, L, B):
    """6 自由度 → 肩原点の手先を机座標 (u, v, n) で [mm]．B = desk_frame の基底（行 = u, v, n）."""
    tip = ANG.from_dof(A, L, up=B[2])
    return tip @ B.T


def circ_mean(a_deg, axis=0):
    r = np.radians(a_deg)
    return np.degrees(np.arctan2(np.sin(r).mean(axis), np.cos(r).mean(axis)))


def _wrap_near(v, ref):
    """v を ref に最も近い 360° の分枝へ（unwrap された列と比べられるように）."""
    return v + 360.0 * np.round((ref - v) / 360.0)


def freeze_values(A, method=C.FREEZE_MAIN, tip=None, fs=C.FS):
    """凍結に使う姿勢 (6,)．D8．"""
    if method == "mean":
        v = circ_mean(A)
    elif method == "median":
        v = np.median(A, axis=0)
    elif method == "first5s":
        v = circ_mean(A[:int(round(C.FIRST_S * fs))])
    elif method == "midstroke":
        # t ≥ 1 s で，手先の u 座標が初めて試行の平均を横切る時刻の姿勢
        if tip is None:
            raise ValueError("midstroke には tip が要る")
        u = tip[:, 0] - tip[:, 0].mean()
        k0 = int(round(1.0 * fs))
        s = np.sign(u[k0:])
        idx = np.flatnonzero(s[1:] != s[:-1])
        k = k0 + (int(idx[0]) + 1 if len(idx) else 0)
        v = A[k].copy()
    else:
        raise ValueError(method)
    return _wrap_near(v, A.mean(0))


def freeze(A, cols, values):
    """cols の自由度を values（6,）の値に固定した角度を返す（他は実測のまま）."""
    S = A.copy()
    S[:, cols] = values[cols]
    return S


def joint_alone(A, cols, values):
    """cols の自由度だけ動かし，他を values に置く（既存の「関節固定法」．D21 の相殺指数に使う）."""
    S = np.broadcast_to(values, A.shape).copy()
    S[:, cols] = A[:, cols]
    return S
