#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tsfresh_5_noise_check.py — 確認された関節の特徴量（肘 Z など）が，本物の動きか計測ノイズかを調べる

  対象  : ステップ 1 の meta.csv の全試行（400 dpi・seed 1〜3）．チャンネルは NC_CHANNELS
          mcp3 は手そのもの（カーソルと連動するはず）なので，方法が働くかの陽性対照にする．
  前処理: tsfresh_common.load_joints_fixed（FS の共通グリッド，FC のローパス，平均は引かない）

  ① 静止区間との比較
     各セッションの NC_STATIC_DIR（マウスを握って静止，0 ≤ t < static_s）を同じ前処理で読み，
     1 秒あたりの道のり Σ|Δx| / 区間の長さ [mm/s] と，NC_BAND のパワー（welch を積分）[mm²] を，
     静止と各課題試行で求めて「課題 / 静止」の比を出す．
     比 ≈ 1 なら，課題中のその量は静止中の揺れ（計測ノイズ + 姿勢の揺れ）と同じ大きさ．
     注意：ノイズが動きの速さで増える（ブレ）なら比 > 1 でもノイズでありうる．決め手は②．

  ② カーソルの残差と時間的にそろっているか（決め手）
     関節の各チャンネルとカーソルの rem_x・rem_y（targets_y の残差の時系列を FS のグリッドに補間）に，
     同じゼロ位相バターワース（4 次，NC_BAND の帯域通過）をかけ，試行ごとに
       相互相関  : ずらし ±NC_MAX_LAG_S の範囲で |r| が最大の値とそのずらし
                   （巡回の相互相関．端の扱いは帰無分布と同じにするため．ずらしが正 = 関節が遅れる）
       コヒーレンス: scipy.signal.coherence（NC_NPERSEG）の NC_BAND の平均
     帰無分布：関節側を NC_MIN_SHIFT_S 以上ランダムに巡回シフトして NC_N_SHIFT 回．p 値は上側
       p = (1 + #{帰無 ≥ 実際}) / (1 + NC_N_SHIFT)．
     計測ノイズはカーソル（マウス）と時間的にそろわないので，同期が出るのは本物の動きだけ．

  ③ 骨の長さの揺れとの比較
     上腕長 |elbow − shoulder|，前腕長 |wrist_pose − elbow| は剛体なら一定なので，その揺れ（SD と
     NC_BAND 成分の SD）は位置推定のノイズの大きさの目安．手の速さ（mcp3 の速さの RMS）はブレの目安．
     NC_BONE_TARGETS の道のり（tsfresh の absolute_sum_of_changes と同じ）と NC_BAND のパワーについて，
     全試行で「帯域 × seed」の平均を引いてから（tsfresh_3 と同じ）
       Kendall の τ（vs remnant，rem_x，rem_y，骨の揺れ，手の速さ）
       順位に直してからの重回帰 remnant ~ 対象の量 + 骨の揺れ（NC_REG_BONE）+ 手の速さ
     を求める．確認として，elbow_Z の道のりが features.pkl の値と一致するかを見る．

出力: out/tsfresh/5_noise_check/
  static_ratio.csv   試行 × チャンネル（課題・静止の道のりとパワー，その比）
  static_ratio.png   チャンネルごとの比の分布（帯域で色分け，比 = 1 の線）
  sync.csv           試行 × チャンネル × カーソル軸（相互相関・コヒーレンスの実際，帰無の中央値・95%，p）
  sync_summary.csv   チャンネル × カーソル軸のまとめ
  sync.png           チャンネルごとのコヒーレンス（実際と帰無の 95 パーセンタイル）
  bone.csv           試行ごとの骨の揺れ・手の速さ・対象の量・y（平均を引く前）
  bone_summary.csv   Kendall の τ と重回帰の係数
  bone.png           散布図（どれも条件の平均を引いた値）
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from scipy.signal import butter, coherence, filtfilt, welch

import tsfresh_config as cfg
from tsfresh_common import FILTER_ORDER, center_by, load_features, load_joints_fixed, load_step1, targets_y
from utilities import read_task, save_fig

OUT = cfg.STEP_DIRS["5_noise_check"]
BAND_COLOR = {"slow": "C0", "fast": "C3"}
FLO, FHI = cfg.NC_BAND
# "wrist_pose" のように "_" を含む関節名があるので，チャンネル名は最後の "_" で分ける
CH_JOINTS = sorted({c.rsplit("_", 1)[0] for c in cfg.NC_CHANNELS}
                   | {j for pair in cfg.NC_BONES.values() for j in pair} | {cfg.NC_POSITIVE})


# =====================================================================
# 共通の小道具
# =====================================================================
def channel(joints, ch):
    """{関節: (N, 3)} から 'elbow_Z' の列 (N,)"""
    j, ax = ch.rsplit("_", 1)
    return joints[j][:, cfg.AXES.index(ax)]


_BP = butter(FILTER_ORDER, [FLO / (cfg.FS / 2), FHI / (cfg.FS / 2)], btype="band")


def bandpass(x):
    return filtfilt(*_BP, x)


def path_per_s(x, fs):
    """1 秒あたりの道のり Σ|x[i+1] − x[i]| / 区間の長さ"""
    return float(np.sum(np.abs(np.diff(x))) / (len(x) / fs))


def band_power(x, fs):
    """welch の PSD を NC_BAND で積分したパワー [単位²]"""
    f, P = welch(x, fs=fs, nperseg=min(cfg.NC_NPERSEG, len(x)))
    m = (f >= FLO) & (f <= FHI)
    return float(np.trapezoid(P[m], f[m]))


def load_trial(trial_dir, T):
    task = read_task(trial_dir)
    if task is None:
        raise FileNotFoundError(f"task.csv がありません: {trial_dir}")
    grid, joints, info = load_joints_fixed(trial_dir, task, CH_JOINTS, T, cfg.FS, cfg.FC)
    return task, grid, joints, info


# =====================================================================
# ① 静止区間との比較
# =====================================================================
def static_levels(session_dirs):
    """セッションのフォルダ → {チャンネル: (道のり/s, パワー)}．静止試行が無い・読めないものは飛ばす"""
    out = {}
    T_s = cfg.TASK_CFG["static_s"]
    for sdir in session_dirs:
        d = sdir / cfg.NC_STATIC_DIR
        try:
            _, _, joints, info = load_trial(d, T_s)
        except (FileNotFoundError, KeyError, ValueError) as e:
            print(f"[警告] 静止試行を飛ばす（{sdir.name}）: {e}")
            continue
        gaps = {j: info[f"gap_s_{j}"] for j in CH_JOINTS if info[f"gap_s_{j}"] > cfg.MAX_GAP_S}
        if gaps:
            print(f"[注意] 静止 {sdir.name}: 長い欠損 " + ", ".join(f"{j} {g:.2f} s" for j, g in gaps.items()))
        out[sdir] = {ch: (path_per_s(channel(joints, ch), cfg.FS), band_power(channel(joints, ch), cfg.FS))
                     for ch in cfg.NC_CHANNELS}
    return out


def static_rows(tid, m, joints, static):
    rows = []
    for ch in cfg.NC_CHANNELS:
        x = channel(joints, ch)
        tp, tw = path_per_s(x, cfg.FS), band_power(x, cfg.FS)
        sp, sw = static[ch]
        rows.append({"id": tid, "person": m.person, "band": m.band, "seed": m.seed, "channel": ch,
                     "task_path_per_s": tp, "static_path_per_s": sp, "path_ratio": tp / sp,
                     "task_power": tw, "static_power": sw, "power_ratio": tw / sw})
    return rows


def plot_static(S, path):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    chs = cfg.NC_CHANNELS
    for a, col, title in [(axs[0], "path_ratio", "path length per s: task / static"),
                          (axs[1], "power_ratio", f"power {FLO:g}-{FHI:g} Hz: task / static")]:
        for k, (b, c) in enumerate(BAND_COLOR.items()):
            off = -0.18 if k == 0 else 0.18
            data = [S.loc[(S.channel == ch) & (S.band == b), col].to_numpy() for ch in chs]
            pos = np.arange(len(chs)) + off
            a.boxplot(data, positions=pos, widths=0.3, showfliers=False,
                      boxprops=dict(color=c), medianprops=dict(color=c), whiskerprops=dict(color=c),
                      capprops=dict(color=c))
            for p, d in zip(pos, data):
                a.scatter(np.full(len(d), p) + np.random.default_rng(0).uniform(-0.07, 0.07, len(d)), d,
                          s=8, color=c, alpha=0.6, label=b if p == pos[0] else None)
        a.axhline(1, color="k", lw=1, ls="--")
        a.set_yscale("log")
        a.set_xticks(range(len(chs)), chs, rotation=30, fontsize=8)
        a.set_title(title, fontsize=10)
        a.legend(fontsize=8)
    save_fig(fig, path, 120)


# =====================================================================
# ② 同期（相互相関・コヒーレンス，巡回シフトの帰無分布）
# =====================================================================
def circular_xcorr(a, b):
    """正規化した巡回の相互相関 r[k] = Σ_n a[n+k] b[n] / (N σa σb)（k = 0..N−1）"""
    a = a - a.mean()
    b = b - b.mean()
    r = np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))).real
    return r / (len(a) * a.std() * b.std())


def band_coherence(X, b):
    """X (…, N) と b (N,) のコヒーレンスの NC_BAND 平均（…,）"""
    f, C = coherence(X, b, fs=cfg.FS, nperseg=cfg.NC_NPERSEG)
    m = (f >= FLO) & (f <= FHI)
    return C[..., m].mean(axis=-1)


def sync_one(a, b, shifts, max_lag):
    """関節 a・カーソル b（どちらも帯域通過済み）の実際の値と帰無分布"""
    N = len(a)
    r = circular_xcorr(a, b)
    lags = np.arange(-max_lag, max_lag + 1)
    win = r[lags % N]
    i = int(np.argmax(np.abs(win)))
    xc, lag = float(win[i]), int(lags[i])
    # a を s ずらす（a_s[n] = a[n − s]）と r_s[k] = r[k − s]
    null_xc = np.abs(r[(lags[None, :] - shifts[:, None]) % N]).max(axis=1)

    coh = float(band_coherence(a, b))
    A = np.stack([np.roll(a, s) for s in shifts])
    null_coh = band_coherence(A, b)

    n = len(shifts)
    return {"xc": xc, "abs_xc": abs(xc), "lag_s": lag / cfg.FS,
            "null_xc_med": float(np.median(null_xc)), "null_xc_p95": float(np.percentile(null_xc, 95)),
            "p_xc": float((1 + np.sum(null_xc >= abs(xc))) / (1 + n)),
            "coh": coh,
            "null_coh_med": float(np.median(null_coh)), "null_coh_p95": float(np.percentile(null_coh, 95)),
            "p_coh": float((1 + np.sum(null_coh >= coh)) / (1 + n))}


def summarize_sync(Y):
    rows = []
    n_alpha = cfg.NC_ALPHA
    for (ch, cur), g in Y.groupby(["channel", "cursor"], sort=False):
        n = len(g)
        k_coh, k_xc = int((g.p_coh < n_alpha).sum()), int((g.p_xc < n_alpha).sum())
        rows.append({"channel": ch, "cursor": cur, "n": n,
                     "frac_sig_coh": k_coh / n,
                     "binom_p_coh": stats.binomtest(k_coh, n, n_alpha, alternative="greater").pvalue,
                     "frac_sig_xc": k_xc / n,
                     "binom_p_xc": stats.binomtest(k_xc, n, n_alpha, alternative="greater").pvalue,
                     "coh_med": g.coh.median(), "null_coh_med": g.null_coh_med.median(),
                     "null_coh_p95_med": g.null_coh_p95.median(),
                     "abs_xc_med": g.abs_xc.median(), "null_xc_p95_med": g.null_xc_p95.median(),
                     "lag_s_med": g.lag_s.median(),
                     "frac_sig_coh_slow": float((g.p_coh[g.band == "slow"] < n_alpha).mean()),
                     "frac_sig_coh_fast": float((g.p_coh[g.band == "fast"] < n_alpha).mean())})
    return pd.DataFrame(rows)


def plot_sync(Y, path):
    chs = cfg.NC_CHANNELS
    fig, axs = plt.subplots(len(cfg.NC_CURSOR), 1, figsize=(13, 3.6 * len(cfg.NC_CURSOR)), squeeze=False)
    rng = np.random.default_rng(0)
    for a, cur in zip(axs[:, 0], cfg.NC_CURSOR):
        for k, (col, c, lab) in enumerate([("coh", "C2", "actual"), ("null_coh_p95", "0.5", "null 95%")]):
            off = -0.18 if k == 0 else 0.18
            data = [Y.loc[(Y.channel == ch) & (Y.cursor == cur), col].to_numpy() for ch in chs]
            pos = np.arange(len(chs)) + off
            a.boxplot(data, positions=pos, widths=0.3, showfliers=False,
                      boxprops=dict(color=c), medianprops=dict(color=c), whiskerprops=dict(color=c),
                      capprops=dict(color=c))
            for p, d in zip(pos, data):
                a.scatter(p + rng.uniform(-0.07, 0.07, len(d)), d, s=7, color=c, alpha=0.6,
                          label=lab if p == pos[0] else None)
        a.set_xticks(range(len(chs)), chs, fontsize=8)
        a.set_ylim(0, 1)
        a.set_ylabel(f"coherence {FLO:g}-{FHI:g} Hz")
        a.set_title(f"joint vs cursor {cur} (band-passed)", fontsize=10)
        a.legend(fontsize=8, loc="upper left")
    save_fig(fig, path, 120)


# =====================================================================
# ③ 骨の長さの揺れ・手の速さ
# =====================================================================
def bone_row(joints):
    row = {}
    for name, (p, d) in cfg.NC_BONES.items():
        L = np.linalg.norm(joints[d] - joints[p], axis=1)
        row[f"{name}_sd"] = float(L.std())
        row[f"{name}_bp_sd"] = float(bandpass(L).std())
    v = np.gradient(joints[cfg.NC_POSITIVE], 1.0 / cfg.FS, axis=0)
    row["hand_speed_rms"] = float(np.sqrt(np.mean(np.sum(v ** 2, axis=1))))
    for ch in cfg.NC_BONE_TARGETS:
        x = channel(joints, ch)
        row[f"{ch}_path"] = float(np.sum(np.abs(np.diff(x))))   # tsfresh absolute_sum_of_changes
        row[f"{ch}_power"] = band_power(x, cfg.FS)
    return row


def rank_z(s):
    r = s.rank()
    return (r - r.mean()) / r.std()


def bone_analysis(B, meta):
    keys = [meta.band, meta.seed]
    Bc = center_by(B, keys)
    rows = []
    bone_cols = [f"{n}_{k}" for n in cfg.NC_BONES for k in ["sd", "bp_sd"]]
    against = ["remnant", "rem_x", "rem_y"] + bone_cols + ["hand_speed_rms"]
    for ch in cfg.NC_BONE_TARGETS:
        for q in ["path", "power"]:
            x = f"{ch}_{q}"
            for y in against:
                tau, p = stats.kendalltau(Bc[x], Bc[y])
                rows.append({"analysis": "kendall", "target": x, "y": y, "term": x,
                             "estimate": tau, "se": np.nan, "p": p})
            bone = cfg.NC_REG_BONE[ch.rsplit("_", 1)[0]] + "_bp_sd"
            for y in ["remnant", "rem_y"]:
                Z = pd.DataFrame({c: rank_z(Bc[c]) for c in [y, x, bone, "hand_speed_rms"]})
                alone = sm.OLS(Z[y], sm.add_constant(Z[[x]])).fit()
                full = sm.OLS(Z[y], sm.add_constant(Z[[x, bone, "hand_speed_rms"]])).fit()
                rows.append({"analysis": "ols_alone", "target": x, "y": y, "term": x,
                             "estimate": alone.params[x], "se": alone.bse[x], "p": alone.pvalues[x]})
                for term in [x, bone, "hand_speed_rms"]:
                    rows.append({"analysis": "ols_full", "target": x, "y": y, "term": term,
                                 "estimate": full.params[term], "se": full.bse[term],
                                 "p": full.pvalues[term], "r2": full.rsquared})
    return Bc, pd.DataFrame(rows)


def plot_bone(Bc, band, path):
    targets = [f"{ch}_{q}" for ch in cfg.NC_BONE_TARGETS for q in ["path", "power"]]
    cols = ["remnant", "rem_y", "upper_arm_bp_sd", "forearm_bp_sd", "hand_speed_rms"]
    fig, axs = plt.subplots(len(targets), len(cols), figsize=(3.0 * len(cols), 2.5 * len(targets)), squeeze=False)
    for i, x in enumerate(targets):
        for j, y in enumerate(cols):
            a = axs[i, j]
            for b, c in BAND_COLOR.items():
                m = band == b
                a.scatter(Bc.loc[m, x], Bc.loc[m, y], s=10, color=c, label=b)
            tau, p = stats.kendalltau(Bc[x], Bc[y])
            a.text(0.02, 0.98, f"tau={tau:+.2f}\np={p:.1e}", transform=a.transAxes, va="top", fontsize=7)
            a.tick_params(labelsize=6)
            if i == len(targets) - 1:
                a.set_xlabel("x (centered)", fontsize=7)
            if j == 0:
                a.set_ylabel(x, fontsize=7)
            if i == 0:
                a.set_title(f"vs {y}", fontsize=8)
    axs[0, 0].legend(fontsize=6)
    save_fig(fig, path, 110)


# =====================================================================
# main
# =====================================================================
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, y = load_step1(cfg.STEP_DIRS)
    meta["trial_dir"] = [cfg.ROOT / d for d in meta.dir]
    meta["session_dir"] = [d.parent for d in meta.trial_dir]
    print(f"試行 {len(meta)}，チャンネル {cfg.NC_CHANNELS}，帯域 {FLO:g}〜{FHI:g} Hz，巡回シフト {cfg.NC_N_SHIFT} 回")

    # ---------- ① 静止 ----------
    sessions = list(dict.fromkeys(meta.session_dir))
    static = static_levels(sessions)
    print(f"静止試行: {len(static)} / {len(sessions)} セッション")
    for s in sessions:
        print(f"  {'あり' if s in static else 'なし'}  {s.name}")

    rng = np.random.default_rng(cfg.NC_RNG_SEED)
    N = int(round(cfg.T * cfg.FS))
    min_shift = int(round(cfg.NC_MIN_SHIFT_S * cfg.FS))
    max_lag = int(round(cfg.NC_MAX_LAG_S * cfg.FS))
    s_rows, y_rows, b_rows = [], [], []
    for tid, m in meta.iterrows():
        try:
            task, grid, joints, info = load_trial(m.trial_dir, cfg.T)
        except (FileNotFoundError, KeyError, ValueError) as e:
            print(f"[飛ばす] {e}")
            continue
        if m.session_dir in static:
            s_rows += static_rows(tid, m, joints, static[m.session_dir])

        # ---------- ② 同期 ----------
        _, series = targets_y(task, m.band, cfg.TASK_CFG["bands"], cfg.T)
        cur = {c: bandpass(np.interp(grid, series["t"], series[c])) for c in cfg.NC_CURSOR}
        shifts = rng.integers(min_shift, N - min_shift + 1, cfg.NC_N_SHIFT)
        for ch in cfg.NC_CHANNELS:
            a = bandpass(channel(joints, ch))
            for c in cfg.NC_CURSOR:
                y_rows.append({"id": tid, "person": m.person, "band": m.band, "seed": m.seed,
                               "channel": ch, "cursor": c, **sync_one(a, cur[c], shifts, max_lag)})

        # ---------- ③ 骨 ----------
        b_rows.append({"id": tid, **bone_row(joints)})
        print(f"  {tid}")

    if not y_rows:
        sys.exit("読めた試行が 1 つもありません")

    # ---------- 保存 ----------
    S = pd.DataFrame(s_rows)
    if len(S):
        S.to_csv(OUT / "static_ratio.csv", index=False)
        plot_static(S, OUT / "static_ratio.png")
    Y = pd.DataFrame(y_rows)
    Y.to_csv(OUT / "sync.csv", index=False)
    YS = summarize_sync(Y)
    YS.to_csv(OUT / "sync_summary.csv", index=False)
    plot_sync(Y, OUT / "sync.png")

    B = pd.DataFrame(b_rows).set_index("id")
    B = B.join(y[["remnant", "rem_x", "rem_y"]])
    B.to_csv(OUT / "bone.csv")
    mb = meta.loc[B.index]
    Bc, BS = bone_analysis(B, mb)
    BS.to_csv(OUT / "bone_summary.csv", index=False)
    plot_bone(Bc, mb.band, OUT / "bone.png")

    # 確認：elbow_Z の道のりが tsfresh の absolute_sum_of_changes と一致するか
    chk = None
    try:
        F = load_features(cfg.STEP_DIRS)
        fcol = "elbow_Z__absolute_sum_of_changes"
        common = B.index.intersection(F.index)
        chk = stats.spearmanr(B.loc[common, "elbow_Z_path"], F.loc[common, fcol])[0]
        diff = float(np.max(np.abs(B.loc[common, "elbow_Z_path"] - F.loc[common, fcol])))
    except (FileNotFoundError, KeyError) as e:
        print(f"[注意] features.pkl と比べられません: {e}")

    report(S, YS, BS, chk, diff if chk is not None else None)
    print(f"\n保存: {OUT}")


def report(S, YS, BS, chk, diff):
    pd.set_option("display.width", 200)
    print("\n" + "=" * 70)
    print("① 課題 / 静止 の比の中央値（チャンネルごと．1 に近い = 静止中の揺れと同じ大きさ）")
    if len(S):
        g = S.groupby("channel", sort=False)
        med = pd.DataFrame({f"{q}_{b}": S[S.band == b].groupby("channel")[f"{q}_ratio"].median()
                            for q in ["path", "power"] for b in BAND_COLOR})
        med["path_all"] = g.path_ratio.median()
        med["power_all"] = g.power_ratio.median()
        print(med.reindex(cfg.NC_CHANNELS)[["path_slow", "path_fast", "path_all",
                                            "power_slow", "power_fast", "power_all"]].round(2).to_string())
    else:
        print("  静止試行が無いので計算できません．")

    print(f"\n② 同期（p < {cfg.NC_ALPHA} の試行の割合，コヒーレンスの中央値：実際 / 帰無の 95%，ずらしの中央値 [s]）")
    cols = ["channel", "cursor", "frac_sig_coh", "frac_sig_xc", "coh_med", "null_coh_p95_med",
            "abs_xc_med", "null_xc_p95_med", "lag_s_med", "binom_p_coh"]
    print(YS[cols].round(3).to_string(index=False))

    pos = YS[YS.channel.str.startswith(cfg.NC_POSITIVE + "_")]
    best = pos.groupby("cursor").frac_sig_coh.max()
    pos_ok = bool((best >= cfg.NC_POS_FRAC).all())
    print(f"\n  陽性対照（{cfg.NC_POSITIVE}）：カーソル軸ごとの最大の有意割合 "
          + "，".join(f"{c} {v:.2f}" for c, v in best.items())
          + f" → {'働いている' if pos_ok else '働いていない'}（基準 {cfg.NC_POS_FRAC:.2f}）")
    if not pos_ok:
        print("  → 方法か時刻合わせに問題がある可能性．②の elbow・wrist の結果は解釈しない．")
    for ch in cfg.NC_BONE_TARGETS:
        g = YS[YS.channel == ch]
        for _, r in g.iterrows():
            strong = (r.frac_sig_coh >= cfg.NC_POS_FRAC
                      and r.coh_med >= cfg.NC_STRONG_RATIO * r.null_coh_p95_med)
            weak = r.binom_p_coh < cfg.NC_ALPHA
            word = "帰無より明らかに強い" if strong else ("帰無より少し強い（偶然より多い）" if weak else "帰無と区別できない")
            print(f"  {ch} vs {r.cursor}: 有意 {r.frac_sig_coh:.2f}（二項 p {r.binom_p_coh:.1e}），"
                  f"coh {r.coh_med:.2f} / 帰無 95% {r.null_coh_p95_med:.2f} → {word}")

    print("\n③ 対象の量と remnant の関係（順位の重回帰：単独の係数 → 骨の揺れ・手の速さを入れた係数）")
    for x in BS.target.unique():
        for yv in ["remnant", "rem_y"]:
            a = BS[(BS.analysis == "ols_alone") & (BS.target == x) & (BS.y == yv)].iloc[0]
            f = BS[(BS.analysis == "ols_full") & (BS.target == x) & (BS.y == yv) & (BS.term == x)].iloc[0]
            kt = BS[(BS.analysis == "kendall") & (BS.target == x)].set_index("y")
            keep = "残る" if f.p < cfg.NC_ALPHA else "残らない"
            print(f"  {x:16s} {yv:8s} 単独 {a.estimate:+.2f} (p {a.p:.3f}) → 入れた後 {f.estimate:+.2f} "
                  f"(p {f.p:.3f}) {keep}")
        print(f"  {'':16s} τ: 手の速さ {kt.loc['hand_speed_rms', 'estimate']:+.2f}，"
              f"上腕の揺れ {kt.loc['upper_arm_bp_sd', 'estimate']:+.2f}，"
              f"前腕の揺れ {kt.loc['forearm_bp_sd', 'estimate']:+.2f}")
    if chk is not None:
        print(f"\n  確認：elbow_Z の道のり vs features.pkl の elbow_Z__absolute_sum_of_changes "
              f"順位相関 {chk:.4f}，最大の差 {diff:.3g} mm → {'一致' if chk >= 0.99 else '一致しない（要確認）'}")

    print("\n判定の目安")
    print("  ・①の比 ≈ 1 なら，課題中の量は静止中の揺れと同じ大きさ（ノイズの疑いが強い）．")
    print("    ただし比 > 1 でも，ノイズが動きで増える（ブレ）ならノイズでありうる．")
    print("  ・②は陽性対照が働いているときだけ読む．計測ノイズはカーソルと時間的にそろわないので，")
    print("    帰無より明らかに強い同期があれば，その帯域の成分には本物の動きが含まれる．")
    print("  ・③で骨の揺れ・手の速さを入れても係数が残れば，成績との関係はノイズの大きさだけでは説明できない．")


if __name__ == "__main__":
    main()
