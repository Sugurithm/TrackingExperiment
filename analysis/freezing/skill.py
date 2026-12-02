# -*- coding: utf-8 -*-
"""上手さの指標（ユーザーが示した Q2_accuracy.py の calc_metrics と同じ定義を移植）．

  med          誤差の大きさの中央値 [cm]
  rms          誤差の RMS [cm]
  rms_lag      ターゲットを τ（0〜400 ms，4 ms 刻み）遅らせたときの最小の RMS [cm]（遅れを除いた誤差）
  rms_lag_tau  そのときの τ [ms]（反応の遅れ）
  on           カーソルがターゲット内にある時間の割合（0〜1．大きいほど上手い）
  lin          誤差のうち課題の周波数の成分 [cm]（追い方のゲイン・位相のずれ）
  rem          誤差のうち課題以外の周波数の成分 [cm]（ターゲットと関係ない動き）
元のコードとの違い: common.py が見つからないので，T = 40 s，FS = 60 Hz，周波数は freezing.config から取る．
"""
import numpy as np

from . import config as C

METRICS = ["med", "rms", "rms_lag", "rms_lag_tau", "on", "lin", "rem"]
HIGHER_IS_BETTER = {"on"}
TAUS = np.arange(0, 0.4001, 0.004)


def calc_metrics(task, band, T=C.T, fs=C.FS):
    t_all = task["t"].to_numpy()
    tx_all = task["target_x_cm"].to_numpy()
    ty_all = task["target_y_cm"].to_numpy()
    m = (t_all >= 0) & (t_all < T)
    t = t_all[m]
    cx = task["cursor_x_cm"].to_numpy()[m]
    cy = task["cursor_y_cm"].to_numpy()[m]
    ex, ey = cx - tx_all[m], cy - ty_all[m]
    dist = np.hypot(ex, ey)

    res = {"med": float(np.median(dist)), "rms": float(np.sqrt(np.mean(dist ** 2))),
           "on": float(task["on_target"].to_numpy()[m].mean())}

    best, best_tau = np.inf, 0.0
    for tau in TAUS:
        sx = np.interp(t - tau, t_all, tx_all)
        sy = np.interp(t - tau, t_all, ty_all)
        r = np.sqrt(np.mean((cx - sx) ** 2 + (cy - sy) ** 2))
        if r < best:
            best, best_tau = r, tau
    res["rms_lag"] = float(best)
    res["rms_lag_tau"] = 1000 * best_tau

    tg = np.arange(0, T, 1 / fs)
    freqs = np.fft.rfftfreq(len(tg), 1 / fs)
    lin_p = rem_p = 0.0
    for ax, err in (("x", np.interp(tg, t, ex)), ("y", np.interp(tg, t, ey))):
        power = 2 * np.abs(np.fft.rfft(err - err.mean()) / len(tg)) ** 2
        is_task = np.zeros(len(freqs), bool)
        is_task[np.asarray(C.FREQS[band][ax])] = True        # 周波数 n/T の bin 番号は n
        lin_p += power[is_task].sum()
        rem_p += power[~is_task & (freqs > 0)].sum()
    res["lin"] = float(np.sqrt(lin_p))
    res["rem"] = float(np.sqrt(rem_p))
    return res
