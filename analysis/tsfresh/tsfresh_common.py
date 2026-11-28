# -*- coding: utf-8 -*-
"""tsfresh_*.py の共通部品

  1. 関節座標の読み込み : 課題時刻 0〜T を FS ちょうどの共通グリッドに並べる（平均は引かない）
  2. 目的変数           : RMS 誤差と remnant（同じ軸のターゲット周波数への最小二乗の残差）
  3. 探索・確認の補助   : 条件ごとの平均を引く，特徴量名の分解，ステップ間の受け渡し

utilities.load_trial との違い
  - サンプリング周波数を試行ごとに推定せず FS に固定し，全試行を同じ点数（T × FS）にする．
    tsfresh は時刻の値を見ないので，点数と間隔がそろっていないと FFT の係数 k が試行ごとに別の周波数を指す．
  - 平均を引かない（カメラ座標の絶対位置のまま）．
  - wrist_pose も読む．
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from utilities import NPZ_PATH, read_task

FILTER_ORDER = 4


# =====================================================================
# 1. 関節座標
# =====================================================================
def task_offset(task):
    """epoch − 課題時刻 t（試行の中で一定）．関節の時刻 [epoch] − これ = 課題時刻"""
    return float(np.median(task["epoch"] - task["t"]))


def longest_gap(ok, fs):
    """ok（bool の列）で False が続く最長の長さ [s]"""
    longest = run = 0
    for v in ok:
        run = 0 if v else run + 1
        longest = max(longest, run)
    return longest / fs


def load_joints_fixed(trial_dir, task, joints, T, fs, fc):
    """
    rs_joints.npz → {関節: (T*fs, 3) [mm]}（課題時刻 0, 1/fs, …, T − 1/fs），と情報の dict．
      時刻順に並べる → 元の間隔の等間隔グリッドへ線形補間（欠損も埋まる）
      → ゼロ位相バターワース・ローパス（fc）→ 共通グリッドへ線形補間
    フィルタは切り出す前の全区間にかける（区間の端でフィルタの端の影響を受けないため）．
    """
    z = np.load(trial_dir / NPZ_PATH)
    names = [str(n) for n in z["names"]]
    missing = [j for j in joints if j not in names]
    if missing:
        raise KeyError(f"{trial_dir.name}: npz に {missing} がありません（names = {names}）")

    t = z["t"].astype(float) - task_offset(task)       # 課題時刻
    P = z["P_C"].astype(float)
    order = np.argsort(t)
    t, P = t[order], P[order]

    fs_raw = 1.0 / np.median(np.diff(t))
    raw_grid = np.arange(t[0], t[-1], 1.0 / fs_raw)
    grid = np.arange(int(round(T * fs))) / fs
    if t[0] > grid[0] or t[-1] < grid[-1]:
        raise ValueError(f"{trial_dir.name}: 関節データ（{t[0]:.2f}〜{t[-1]:.2f} s）が "
                         f"解析区間 0〜{T:.0f} s を覆っていません")
    b, a = butter(FILTER_ORDER, fc / (fs_raw / 2))

    out, info = {}, {"fs_raw": fs_raw}
    in_win = (t >= 0) & (t < T)
    for j in joints:
        X = P[:, names.index(j), :]
        ok = np.isfinite(X).all(axis=1)
        info[f"valid_{j}"] = float(ok[in_win].mean())
        info[f"gap_s_{j}"] = longest_gap(ok[in_win], fs_raw)
        Y = np.column_stack([np.interp(raw_grid, t[ok], X[ok, k]) for k in range(3)])
        Y = filtfilt(b, a, Y, axis=0)
        out[j] = np.column_stack([np.interp(grid, raw_grid, Y[:, k]) for k in range(3)])
    return grid, out, info


# =====================================================================
# 2. 目的変数
# =====================================================================
def fit_target_freqs(t, v, n_list, T):
    """
    v(t) ≈ c0 + Σ_n (a_n sin 2π(n/T)t + b_n cos 2π(n/T)t) を最小二乗で当てはめる．
    戻り値: 当てはまった分（lin）と残差（rem）
    """
    cols = [np.ones_like(t)]
    for n in n_list:
        w = 2 * np.pi * n / T
        cols += [np.sin(w * t), np.cos(w * t)]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    lin = A @ coef
    return lin, v - lin


def targets_y(task, band, bands, T):
    """
    task.csv の解析区間（0 ≤ t < T）から目的変数を作る．
      rms     : カーソル − ターゲットの 2 次元距離の RMS [cm]
      rem_ax  : カーソルの ax 成分から，同じ軸のターゲット周波数（n/T）の成分を除いた残差の RMS [cm]
                （軸間の漏れ＝横を追うときの縦の動きは rem 側に入る）
      remnant : √(rem_x² + rem_y²)
    戻り値: (y の dict, 図に使う時系列の dict)
    """
    d = task[(task["t"] >= 0) & (task["t"] < T)]
    t = d["t"].to_numpy(float)
    err = np.hypot(d["cursor_x_cm"] - d["target_x_cm"], d["cursor_y_cm"] - d["target_y_cm"])
    y = {"rms": float(np.sqrt(np.mean(err ** 2)))}
    series = {"t": t}
    for ax in "xy":
        c = d[f"cursor_{ax}_cm"].to_numpy(float)
        lin, rem = fit_target_freqs(t, c, bands[band][ax], T)
        y[f"rem_{ax}"] = float(np.sqrt(np.mean(rem ** 2)))
        series.update({f"cursor_{ax}": c, f"lin_{ax}": lin, f"rem_{ax}": rem,
                       f"target_{ax}": d[f"target_{ax}_cm"].to_numpy(float)})
    y["remnant"] = float(np.hypot(y["rem_x"], y["rem_y"]))
    return y, series


# =====================================================================
# 3. 探索・確認の補助
# =====================================================================
def center_by(df, keys):
    """keys（列名の Series の list）が同じ行どうしの平均を引く（条件の効果を除く）"""
    return df - df.groupby(keys).transform("mean")


def split_feature_name(name):
    """'wrist_X__fft_coefficient__attr_"abs"__coeff_5' → ('wrist_X', 'fft_coefficient', 'attr_"abs"__coeff_5')"""
    parts = name.split("__")
    return parts[0], parts[1] if len(parts) > 1 else "", "__".join(parts[2:])


def load_step1(dirs):
    """ステップ 1 の出力（meta, y）を id を index にして読む"""
    meta = pd.read_csv(dirs["1_dataset"] / "meta.csv", index_col="id")
    y = pd.read_csv(dirs["1_dataset"] / "y.csv", index_col="id")
    return meta, y


def load_features(dirs):
    return pd.read_pickle(dirs["2_features"] / "features.pkl")