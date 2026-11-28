#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tsfresh_4_confirm.py — 確認（seed = CONFIRM_SEEDS）：探索の候補だけを検定する

  1. 特徴量と y から「帯域 × seed」ごとの平均を引く（探索と同じ）
  2. 候補ごとに Kendall の τ（両側，tsfresh と同じ scipy.stats.kendalltau(method="asymptotic")）
  3. y ごとに候補 N_CANDIDATES 個の中で BH 補正（q_bh < FDR_LEVEL を「確認された」とする）
     探索と τ の向きが同じかも並べる（向きが逆なら q が小さくても確認とは言わない）

  注意：確認の試行も探索と同じ参加者なので，「人の違い」による関係はここでも再現する．
        分かるのは「軌道（seed）が変わっても出るか」まで．

出力: out/tsfresh/4_confirm/
  confirm.csv      候補ごと（y, rank, feature, tau_explore, tau_confirm, p, q_bh, same_sign, confirmed）
  confirm_<y>.png  候補ごとの散布図（左 = 探索，右 = 確認を色分けして重ねる）
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

import tsfresh_config as cfg
from tsfresh_common import center_by, load_features, load_step1, split_feature_name
from utilities import save_fig

OUT = cfg.STEP_DIRS["4_confirm"]


def centered(meta, F, y, split):
    ids = meta.index[meta.split == split]
    m = meta.loc[ids]
    keys = [m.band, m.seed]
    return center_by(F.loc[ids], keys), center_by(y.loc[ids], keys)


def plot_confirm(ycol, rows, exp, con, path):
    nc = 5
    nr = int(np.ceil(len(rows) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.9 * nr), squeeze=False)
    for a, r in zip(axs.flat, rows):
        f = r["feature"]
        a.scatter(exp[0][f], exp[1][ycol], s=12, color="0.7", label="explore")
        a.scatter(con[0][f], con[1][ycol], s=18, color="C2", label="confirm")
        kind, calc, params = split_feature_name(f)
        a.set_title(f"{kind}\n{calc}\n{params[:40]}", fontsize=7)
        a.text(0.02, 0.98, f"tau exp {r['tau_explore']:+.2f}\ntau con {r['tau_confirm']:+.2f}\n"
               f"q={r['q_bh']:.2f}", transform=a.transAxes, va="top", fontsize=7)
        a.tick_params(labelsize=6)
    for a in list(axs.flat)[len(rows):]:
        a.axis("off")
    axs[0, 0].set_ylabel(f"{ycol} (centered)")
    axs[0, 0].legend(fontsize=6)
    save_fig(fig, path, 110)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, y = load_step1(cfg.STEP_DIRS)
    F = load_features(cfg.STEP_DIRS)
    cand = pd.read_csv(cfg.STEP_DIRS["3_explore"] / "candidates.csv")
    lost = sorted(set(cand.feature) - set(F.columns))
    if lost:
        raise SystemExit(f"候補 {len(lost)} 個が特徴量の表にありません（例: {lost[0]}）．"
                         "ステップ 2 をやり直したなら，ステップ 3 も実行し直してください")
    exp = centered(meta, F, y, "explore")
    con = centered(meta, F, y, "confirm")
    print(f"確認: 試行 {len(con[0])}（探索 {len(exp[0])}）")

    out_rows = []
    for ycol, c in cand.groupby("y", sort=False):
        rows = []
        for _, r in c.iterrows():
            x = con[0][r.feature]
            if x.nunique() <= 1:
                tau, p = np.nan, np.nan        # 確認側で値が 1 種類しかない
            else:
                tau, p = stats.kendalltau(x, con[1][ycol], method="asymptotic")
            rows.append({"y": ycol, "main": r.main, "rank": r["rank"], "feature": r.feature,
                         "tau_explore": r.tau, "p_explore": r.p, "tau_confirm": tau, "p": p})
        ps = np.array([r["p"] for r in rows], float)
        ok = np.isfinite(ps)
        q = np.full(len(ps), np.nan)
        if ok.any():
            q[ok] = multipletests(ps[ok], cfg.FDR_LEVEL, "fdr_bh")[1]
        for r, qi in zip(rows, q):
            r["q_bh"] = qi
            r["same_sign"] = bool(np.sign(r["tau_confirm"]) == np.sign(r["tau_explore"]))
            r["confirmed"] = bool(qi < cfg.FDR_LEVEL and r["same_sign"])
        out_rows += rows
        plot_confirm(ycol, rows, exp, con, OUT / f"confirm_{ycol}.png")

        n_same = sum(r["same_sign"] for r in rows)
        n_conf = sum(r["confirmed"] for r in rows)
        print(f"\n[{ycol}] 向きが同じ {n_same}/{len(rows)}，確認された {n_conf}")
        for r in rows:
            mark = "◎" if r["confirmed"] else ("○" if r["same_sign"] else "×")
            print(f"  {mark} {r['rank']:2d}. tau {r['tau_explore']:+.2f} → {r['tau_confirm']:+.2f}"
                  f"  p {r['p']:.3f}  q {r['q_bh']:.3f}  {r['feature']}")

    pd.DataFrame(out_rows).to_csv(OUT / "confirm.csv", index=False)
    print("\n◎ = 確認された（q_bh < FDR_LEVEL かつ向きが同じ），○ = 向きだけ同じ，× = 向きが逆")
    print(f"保存: {OUT}")


if __name__ == "__main__":
    main()