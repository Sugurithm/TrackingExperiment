#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tsfresh_1_dataset.py — 関節座標を tsfresh の long 形式にし，試行の一覧と目的変数を作る

  対象  : tsfresh_config の DPI のセッション，seed = EXPLORE_SEEDS + CONFIRM_SEEDS
  id    : "<参加者>_<帯域>_s<seed>"（例 A_slow_s1）
  kind  : "<関節>_<軸>"（例 wrist_X．カメラ座標，平均は引かない）
  time  : 課題時刻 [s]（0, 1/FS, …, T − 1/FS．全試行で同じ点数）

出力: out/tsfresh/1_dataset/
  long.pkl        long 形式（id, time, kind, value）
  meta.csv        試行の一覧（id, person, group, band, seed, split = explore/confirm, フォルダ, 関節の有効率・最長の欠損）
  y.csv           目的変数（rms, remnant, rem_x, rem_y）[cm]
  check_fit.png   remnant の当てはめの確認（先頭の試行のカーソル x・y と lin・rem）と，rms 対 remnant
"""
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tsfresh_config as cfg
from tsfresh_common import load_joints_fixed, targets_y
from utilities import iter_config_trials, read_task, save_fig

OUT = cfg.STEP_DIRS["1_dataset"]

def trial_to_long(trial_id, grid, joints):
    """{関節: (N, 3)} → long 形式の DataFrame"""
    parts = []
    for j, X in joints.items():
        for k, ax in enumerate(cfg.AXES):
            parts.append(pd.DataFrame({"id": trial_id, "time": grid, "kind": f"{j}_{ax}", "value": X[:, k]}))
    return pd.concat(parts, ignore_index=True)


def plot_check(series, y_df, meta, first_id, path):
    fig, axs = plt.subplots(3, 1, figsize=(10, 8))
    s = series
    for ax_i, ax in enumerate("xy"):
        a = axs[ax_i]
        a.plot(s["t"], s[f"target_{ax}"], color="0.6", lw=1, label="target")
        a.plot(s["t"], s[f"cursor_{ax}"], color="C0", lw=1, label="cursor")
        a.plot(s["t"], s[f"lin_{ax}"], color="C1", lw=1, ls="--", label="lin (target freqs)")
        a.plot(s["t"], s[f"rem_{ax}"], color="C3", lw=1, label="rem")
        a.set_ylabel(f"{ax} [cm]")
        a.legend(loc="upper right", fontsize=8, ncol=4)
    axs[0].set_title(f"{first_id}: rms={y_df.loc[first_id, 'rms']:.2f} cm, "
                     f"remnant={y_df.loc[first_id, 'remnant']:.2f} cm")
    axs[1].set_xlabel("task time [s]")
    a = axs[2]
    for band, c in [("slow", "C0"), ("fast", "C3")]:
        m = meta.band == band
        a.scatter(y_df.loc[m, "rms"], y_df.loc[m, "remnant"], s=18, color=c, label=band)
    a.set_xlabel("rms [cm]")
    a.set_ylabel("remnant [cm]")
    a.legend(fontsize=8)
    save_fig(fig, path, 120)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = set(cfg.EXPLORE_SEEDS) | set(cfg.CONFIRM_SEEDS)
    longs, metas, ys = [], [], []
    first_series = None

    for ses, trial in iter_config_trials(cfg, cfg.ROOT):
        if str(ses.dpi) != str(cfg.DPI) or trial.seed not in seeds:
            continue
        tid = f"{ses.person}_{trial.band}_s{trial.seed}"
        task = read_task(trial.dir)
        if task is None:
            print(f"[飛ばす] task.csv がありません: {trial.dir}")
            continue
        try:
            grid, joints, info = load_joints_fixed(trial.dir, task, cfg.JOINTS, cfg.T, cfg.FS, cfg.FC)
        except (KeyError, ValueError) as e:
            print(f"[飛ばす] {e}")
            continue
        long_gaps = {j: info[f"gap_s_{j}"] for j in cfg.JOINTS if info[f"gap_s_{j}"] > cfg.MAX_GAP_S}
        if long_gaps:
            print(f"[注意] {tid}: 長い欠損 " + ", ".join(f"{j} {g:.2f} s" for j, g in long_gaps.items()))

        y, series = targets_y(task, trial.band, cfg.TASK_CFG["bands"], cfg.T)
        if first_series is None:
            first_series, first_id = series, tid

        longs.append(trial_to_long(tid, grid, joints))
        split = "explore" if trial.seed in cfg.EXPLORE_SEEDS else "confirm"
        metas.append({"id": tid, "person": ses.person, "group": ses.group, "dpi": ses.dpi,
                      "band": trial.band, "seed": trial.seed, "attempt": trial.attempt, "split": split,
                      "dir": str(trial.dir.relative_to(cfg.ROOT)), **info})
        ys.append({"id": tid, **y})
        print(f"{tid:14s} rms {y['rms']:.3f}  remnant {y['remnant']:.3f}  ({trial.dir.name})")

    if not metas:
        sys.exit("対象の試行が 1 つもありません（SESSIONS・DPI・seed を確認）")
    meta = pd.DataFrame(metas).set_index("id")
    y_df = pd.DataFrame(ys).set_index("id")
    if meta.index.duplicated().any():
        sys.exit(f"id が重複しています: {list(meta.index[meta.index.duplicated()])}")

    long_df = pd.concat(longs, ignore_index=True)
    long_df.to_pickle(OUT / "long.pkl")
    meta.to_csv(OUT / "meta.csv")
    y_df.to_csv(OUT / "y.csv")
    plot_check(first_series, y_df, meta, first_id, OUT / "check_fit.png")

    print(f"\n試行 {len(meta)}（探索 {sum(meta.split == 'explore')}，確認 {sum(meta.split == 'confirm')}），"
          f"チャンネル {long_df.kind.nunique()}，1 試行 {long_df.groupby(['id', 'kind']).size().iloc[0]} 点")
    print(y_df.groupby(meta.band).agg(["mean", "std"]).round(3).T)
    print(f"保存: {OUT}")


if __name__ == "__main__":
    main()