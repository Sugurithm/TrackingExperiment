#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tsfresh_3_explore.py — 探索（seed = EXPLORE_SEEDS）：特徴量の順位付けと確認へ送る候補の選択

  1. 特徴量と y の両方から「帯域 × seed」ごとの平均を引く（帯域・軌道の難しさの効果を除く．人には触れない）
  2. tsfresh.calculate_relevance_table（y は連続値 → 主に Kendall の τ）で特徴量ごとの p 値
     BH 法の q 値も出すが参考（約 11,700 列 × 36 試行ではほぼ何も残らないのが普通）
  3. 候補：p 値の小さい順に見て，すでに選んだ候補と |順位相関| ≥ COMPANION_R の列は「仲間」として飛ばし，
     y ごとに N_CANDIDATES 個．仲間は捨てずに companions_<y>.csv に残す

出力: out/tsfresh/3_explore/
  relevance_<y>.csv   全特徴量（kind, calculator, params, type, tau, p, q_bh）．p の小さい順
  candidates.csv      候補（y, rank, feature, tau, p, q_bh, n_companions, companions_top）
  companions_<y>.csv  候補ごとの仲間（candidate, feature, rho）
  explore_<y>.png     候補ごとの散布図（横 = 特徴量，縦 = y．どちらも条件の平均を引いた値．色 = 帯域）
"""
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from tsfresh.feature_selection.relevance import calculate_relevance_table

import tsfresh_config as cfg
from tsfresh_common import center_by, load_features, load_step1, split_feature_name
from utilities import save_fig

OUT = cfg.STEP_DIRS["3_explore"]
BAND_COLOR = {"slow": "C0", "fast": "C3"}


def standardized_ranks(X):
    """列ごとの順位を平均 0・二乗平均 1 にしたもの（内積 / n = Spearman の順位相関）"""
    R = X.rank().to_numpy(float, copy=True)
    R = R - R.mean(axis=0)
    sd = R.std(axis=0)
    sd[sd == 0] = np.nan
    return R / sd


def pick_candidates(order, Z, cols, n_pick, r_max):
    """p の小さい順（order）に，選んだ列との |rho| < r_max のものを n_pick 個選ぶ．仲間は全列から探す"""
    n = Z.shape[0]
    idx = {c: i for i, c in enumerate(cols)}
    picked = []
    for f in order:
        z = Z[:, idx[f]]
        if any(abs(np.nansum(z * Z[:, idx[p]]) / n) >= r_max for p in picked):
            continue
        picked.append(f)
        if len(picked) == n_pick:
            break
    companions = {}
    for p in picked:
        rho = np.nansum(Z * Z[:, idx[p]][:, None], axis=0) / n
        m = (np.abs(rho) >= r_max) & (np.arange(len(cols)) != idx[p])
        companions[p] = pd.Series(rho[m], index=np.asarray(cols)[m]).sort_values(key=np.abs, ascending=False)
    return picked, companions


def relevance(Xc, yc):
    """tsfresh の検定（p 値）に，向きが分かるよう Kendall の τ と BH の q 値を足す"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # 定数の列・FDR の注意は表の type 列で分かる
        R = calculate_relevance_table(Xc, yc, ml_task="regression", n_jobs=cfg.N_JOBS,
                                      fdr_level=cfg.FDR_LEVEL, hypotheses_independent=True)
    R = R.drop(columns=["relevant"], errors="ignore")
    R["p_value"] = pd.to_numeric(R["p_value"], errors="coerce")   # 定数の列が混ざると object 型で返る
    real = R.type != "constant"
    R["tau"] = np.nan
    R.loc[real, "tau"] = [stats.kendalltau(Xc[f], yc)[0] for f in R.index[real]]
    R["q_bh"] = np.nan
    R.loc[real, "q_bh"] = multipletests(R.loc[real, "p_value"], cfg.FDR_LEVEL, "fdr_bh")[1]
    parts = [split_feature_name(f) for f in R.index]
    R.insert(0, "kind", [p[0] for p in parts])
    R.insert(1, "calculator", [p[1] for p in parts])
    R.insert(2, "params", [p[2] for p in parts])
    return R.rename(columns={"p_value": "p"}).drop(columns=["feature"], errors="ignore")


def plot_candidates(ycol, picked, Xc, yc, band, R, path):
    nc = 5
    nr = int(np.ceil(len(picked) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.9 * nr), squeeze=False)
    for a, f in zip(axs.flat, picked):
        for b, c in BAND_COLOR.items():
            m = band == b
            a.scatter(Xc.loc[m, f], yc[m], s=14, color=c, label=b)
        kind, calc, params = split_feature_name(f)
        a.set_title(f"{kind}\n{calc}\n{params[:40]}", fontsize=7)
        a.text(0.02, 0.98, f"tau={R.loc[f, 'tau']:+.2f}\np={R.loc[f, 'p']:.1e}",
               transform=a.transAxes, va="top", fontsize=7)
        a.tick_params(labelsize=6)
    for a in list(axs.flat)[len(picked):]:
        a.axis("off")
    axs[0, 0].set_ylabel(f"{ycol} (centered)")
    axs[0, 0].legend(fontsize=6)
    save_fig(fig, path, 110)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, y = load_step1(cfg.STEP_DIRS)
    F = load_features(cfg.STEP_DIRS)
    ids = meta.index[meta.split == "explore"]
    m, F, y = meta.loc[ids], F.loc[ids], y.loc[ids]
    keys = [m.band, m.seed]
    Xc = center_by(F, keys)
    Yc = center_by(y, keys)
    print(f"探索: 試行 {len(ids)}，特徴量 {F.shape[1]:,}，条件（帯域 × seed）{m.groupby(keys).ngroups}")

    Z = standardized_ranks(Xc)
    cols = list(Xc.columns)
    cand_rows = []
    for ycol in cfg.Y_MAIN + cfg.Y_SUB:
        R = relevance(Xc, Yc[ycol])
        R.to_csv(OUT / f"relevance_{ycol}.csv", index_label="feature")
        order = list(R.index[R.type != "constant"])           # p の小さい順に並んでいる
        picked, comp = pick_candidates(order, Z, cols, cfg.N_CANDIDATES, cfg.COMPANION_R)

        comp_rows = [{"candidate": p, "feature": f, "rho": r} for p in picked for f, r in comp[p].items()]
        pd.DataFrame(comp_rows, columns=["candidate", "feature", "rho"]).to_csv(
            OUT / f"companions_{ycol}.csv", index=False)
        for rank, f in enumerate(picked, 1):
            cand_rows.append({"y": ycol, "main": ycol in cfg.Y_MAIN, "rank": rank, "feature": f,
                              "kind": R.loc[f, "kind"], "calculator": R.loc[f, "calculator"],
                              "params": R.loc[f, "params"], "tau": R.loc[f, "tau"],
                              "p": R.loc[f, "p"], "q_bh": R.loc[f, "q_bh"],
                              "n_companions": len(comp[f]),
                              "companions_top": " | ".join(comp[f].index[:5])})
        plot_candidates(ycol, picked, Xc, Yc[ycol], m.band, R, OUT / f"explore_{ycol}.png")

        n_const = int((R.type == "constant").sum())
        print(f"\n[{ycol}] 検定 {len(order):,}（定数で除外 {n_const:,}），q_bh < {cfg.FDR_LEVEL}: "
              f"{int((R.q_bh < cfg.FDR_LEVEL).sum())}，最小 p = {R.p.min():.2e}")
        for rank, f in enumerate(picked, 1):
            print(f"  {rank:2d}. tau {R.loc[f, 'tau']:+.2f}  p {R.loc[f, 'p']:.1e}  仲間 {len(comp[f]):4d}  {f}")

    pd.DataFrame(cand_rows).to_csv(OUT / "candidates.csv", index=False)
    print(f"\n保存: {OUT}")


if __name__ == "__main__":
    main()