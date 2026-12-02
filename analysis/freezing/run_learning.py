# -*- coding: utf-8 -*-
"""練習による凍結効果の変化（decisions.md 2026-11-30「練習による変化」）．探索的．

  L1 セッション順の効果（2 回目 − 1 回目）．400 と 800 dpi の順序が人によって逆なので，dpi の効果を打ち消して推定する
  L2 セッション内の試行順（seed 1 → 3）の人ごとの傾き（全員の平均を引く）と上手さの関係（記述）

実行: python -m freezing.run_learning（run_main・run_explore_skill・run_skill_definitions の後）
出力: freezing/out/learning/
"""
import itertools

import numpy as np
import pandas as pd

from . import config as C
from . import core
from . import stats as S

OUT = C.OUT / "learning"
FIRST_400 = {"B", "C", "D"}           # 400 dpi のセッションが先（フォルダの時刻で確認）
FZ = ["AMP", "HGT", "REM", "ERR"]
EXTRA = ["gainLR|sh_elev|hi", "dphase|wrist|hi", "LR|sh_elev|ERR", "gainLR|wrist|hi"]
PERF = ["rms", "rms_lag_tau", "rem", "rms_lag"]


def order_test(d, first400):
    """d = 値(400) − 値(800)．順序の効果 = [平均 d（800 が先）− 平均 d（400 が先）] / 2 と正確な p（C(9,3)）."""
    d = np.asarray(d, float)
    f = np.asarray(first400, bool)

    def eff(mask):
        return (d[~mask].mean() - d[mask].mean()) / 2

    obs = eff(f)
    null = []
    for comb in itertools.combinations(range(len(d)), int(f.sum())):
        m = np.zeros(len(d), bool)
        m[list(comb)] = True
        null.append(eff(m))
    null = np.asarray(null)
    dpi_eff = (d[~f].mean() + d[f].mean()) / 2
    return obs, float(np.mean(np.abs(null) >= abs(obs) - 1e-12)), dpi_eff


def trial_level():
    """試行 × 特徴量（両 dpi）．凍結効果は関節単位の主指標 + 探索の候補．成績は skill_defs から."""
    rows = []
    for dpi in [C.DPI_MAIN, C.DPI_SENS]:
        eff, *_ = core.run(core.Opts(dpi=dpi), verbose=False)
        e = eff[(eff.unit_type == "joint") & eff.metric.isin(FZ)]
        w = e.pivot_table(index=["person", "band", "seed"], columns=["unit", "metric"], values="LR")
        w.columns = [f"LR|{u}|{m}" for u, m in w.columns]
        x = pd.read_csv(C.OUT / "explore_skill" / f"trial_features_{dpi}.csv")[["person", "band", "seed"] + EXTRA]
        w = w.reset_index().merge(x, on=["person", "band", "seed"])
        w["dpi"] = dpi
        rows.append(w)
    t = pd.concat(rows)
    sk = pd.read_csv(C.OUT / "skill_defs" / "skill_trials.csv")[["person", "dpi", "band", "seed"] + PERF]
    return t.merge(sk, on=["person", "dpi", "band", "seed"])


def l1(t):
    feats = [c for c in t.columns if "|" in c] + PERF
    s = t.groupby(["person", "dpi", "band"])[feats].mean().reset_index()
    rows = []
    for band in C.BANDS + ["both"]:
        g = s if band == "both" else s[s.band == band]
        g = g.groupby(["person", "dpi"])[feats].mean().reset_index()
        w4 = g[g.dpi == 400].set_index("person").sort_index()
        w8 = g[g.dpi == 800].set_index("person").sort_index()
        first = np.array([p in FIRST_400 for p in w4.index])
        for f in feats:
            d = w4[f] - w8[f]
            o, p, de = order_test(d, first)
            # 2 回目 − 1 回目 の人ごとの値（記述用）
            second_minus_first = np.where(first, -d, d)
            rows.append(dict(band=band, feature=f, order_effect=o, p_order=p, dpi_effect_400_minus_800=de,
                             n_improve=int(np.sum(second_minus_first < 0)),
                             mean_first=float(np.mean(np.where(first, w4[f], w8[f]))),
                             mean_second=float(np.mean(np.where(first, w8[f], w4[f])))))
    r = pd.DataFrame(rows)
    r["kind"] = np.where(r.feature.isin(PERF), "perf", "freezing")
    r["q_order"] = r.groupby(["band", "kind"])["p_order"].transform(S.holm)
    return r


def l2(t):
    """人ごとの seed の傾き（全員の (dpi, band, seed) 平均を引く）．上手さ（rms，帯域・dpi 内の順位）との Spearman."""
    feats = [c for c in t.columns if "|" in c]
    c = t.copy()
    for f in feats + ["rms"]:
        c[f] = c[f] - c.groupby(["dpi", "band", "seed"])[f].transform("mean")
    rows = []
    for (dpi, band), g in c.groupby(["dpi", "band"]):
        rms = t[(t.dpi == dpi) & (t.band == band)].groupby("person").rms.mean()
        for f in feats:
            sl = g.groupby("person").apply(lambda h: np.polyfit(h.seed, h[f], 1)[0], include_groups=False)
            rho, p = S.spearman_perm(rms.loc[sl.index], sl)
            rows.append(dict(dpi=dpi, band=band, feature=f, rho_slope_vs_rms=rho, p=p))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = trial_level()
    t.to_csv(OUT / "trial_features.csv", index=False)
    r = l1(t)
    r.to_csv(OUT / "l1_session_order.csv", index=False)
    pd.set_option("display.width", 250)
    print(r[r.band == "both"].round(3).to_string())
    print(r[(r.band != "both") & (r.p_order < 0.1)].round(3).to_string())
    s = l2(t)
    s.to_csv(OUT / "l2_within_session_slopes.csv", index=False)
    print(s[s.p < 0.05].round(3).to_string())
    print(f"L2: {len(s)} 本中 p < 0.05 は {int((s.p < 0.05).sum())} 本（偶然の期待 {0.05 * len(s):.1f}）")


if __name__ == "__main__":
    main()
