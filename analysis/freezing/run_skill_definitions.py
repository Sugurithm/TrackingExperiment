# -*- coding: utf-8 -*-
"""上手さを Q2_accuracy の 7 指標（+ 合成指標）で定義し直して，凍結効果との関係を調べる（探索的）．

  S1 指標の信頼性: 被験者内 3 試行の ICC(1)（seed の平均を引いた後），slow と fast・400 と 800 の順位相関
  S2 指標どうしの関係（被験者平均の Spearman）
  S3 各指標を上手さにしたときの凍結効果との関係
     - 循環を避けるため，帯域 b の凍結効果には，もう一方の帯域の上手さを対応させる（主解析と同じ）
     - 符号: すべて「大きいほど下手」にそろえる（on は −on）
     - Spearman（正確な並べ替え）と上位 4・下位 5 の差．族 = （上手さの指標，dpi，帯域，凍結指標）の 3 関節で Holm
     - さらに全体で max-T（上手さの指標 × dpi × 帯域 × 関節 × 凍結指標 を 1 族）

実行: python -m freezing.run_skill_definitions
出力: freezing/out/skill_defs/
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C
from . import core
from . import data as D
from . import skill as SK
from . import stats as S
import utilities as U

OUT = C.OUT / "skill_defs"
OTHER = {"slow": "fast", "fast": "slow"}
ERROR_LIKE = ["med", "rms", "rms_lag", "lin", "rem", "on"]     # 合成指標に使う（on は符号を反転）
SKILLS = SK.METRICS + ["composite"]
FZ_METRICS = ["AMP", "HGT", "REM", "ERR"]
EXTRA = ["gainLR|sh_elev|hi", "dphase|wrist|hi", "LR|sh_elev|ERR"]   # 前回の探索の候補


def trial_table():
    rows = []
    for dpi in [C.DPI_MAIN, C.DPI_SENS]:
        for sess in D.sessions(dpi):
            for tr in D.task_trials(sess):
                rows.append(dict(person=sess.person, group=sess.group, dpi=dpi, band=tr.band, seed=tr.seed,
                                 trial=tr.dir.name, **SK.calc_metrics(U.read_task(tr.dir), tr.band)))
    return pd.DataFrame(rows)


def worse(df, m):
    """大きいほど下手にそろえた値."""
    return -df[m] if m in SK.HIGHER_IS_BETTER else df[m]


def subject_skill(tr):
    s = tr.groupby(["person", "group", "dpi", "band"])[SK.METRICS].mean().reset_index()
    # 合成: 誤差系 6 指標の（dpi × 帯域内の）順位 z の平均
    z = []
    for _, g in s.groupby(["dpi", "band"]):
        r = np.column_stack([rankdata(worse(g, m)) for m in ERROR_LIKE])
        z.append(pd.Series(((r - r.mean(0)) / r.std(0)).mean(1), index=g.index))
    s["composite"] = pd.concat(z)
    return s


def s1_reliability(tr, subj):
    rows = []
    for (dpi, band), g in tr.groupby(["dpi", "band"]):
        for m in SK.METRICS:
            v = g[m] - g.groupby("seed")[m].transform("mean")          # 軌道（seed）の効果を除く
            rows.append(dict(dpi=dpi, band=band, metric=m, icc=U.icc_oneway(v.to_numpy(), g.person.to_numpy())))
    rel = pd.DataFrame(rows).pivot_table(index="metric", columns=["dpi", "band"], values="icc")
    rel.columns = [f"icc_{d}_{b}" for d, b in rel.columns]
    cons = []
    for m in SKILLS:
        w = subj.pivot_table(index="person", columns=["dpi", "band"], values=m)
        cons.append(dict(metric=m,
                         rho_slow_fast_400=S.spearman_perm(w[(400, "slow")], w[(400, "fast")])[0],
                         rho_slow_fast_800=S.spearman_perm(w[(800, "slow")], w[(800, "fast")])[0],
                         rho_400_800_slow=S.spearman_perm(w[(400, "slow")], w[(800, "slow")])[0],
                         rho_400_800_fast=S.spearman_perm(w[(400, "fast")], w[(800, "fast")])[0]))
    return rel.reset_index().merge(pd.DataFrame(cons), on="metric", how="right")


def s2_intercorr(subj):
    s = subj[subj.dpi == C.DPI_MAIN]
    w = s.groupby("person")[SKILLS].mean()
    for m in SK.HIGHER_IS_BETTER:
        w[m] = -w[m]
    return w.corr(method="spearman")


def freezing_subject(dpi):
    if dpi == C.DPI_MAIN and (C.OUT / "main" / "effects_subject.csv").exists():
        e = pd.read_csv(C.OUT / "main" / "effects_subject.csv")
    else:
        eff, *_ = core.run(core.Opts(dpi=dpi), verbose=False)
        e = core.subject_means(eff)
    e = e[(e.unit_type == "joint") & e.metric.isin(FZ_METRICS)]
    w = e.pivot_table(index=["person", "band"], columns=["unit", "metric"], values="LR")
    w.columns = [f"LR|{u}|{m}" for u, m in w.columns]
    f = C.OUT / "explore_skill" / f"subject_features_{dpi}.csv"
    if f.exists():
        x = pd.read_csv(f)[["person", "band"] + EXTRA]
        w = w.reset_index().merge(x, on=["person", "band"]).set_index(["person", "band"])
    return w.reset_index()


def s3_relations(subj):
    rows = []
    for dpi in [C.DPI_MAIN, C.DPI_SENS]:
        fz = freezing_subject(dpi)
        feats = [c for c in fz.columns if "|" in c]
        sk = subj[subj.dpi == dpi].copy()
        for m in SKILLS:
            sk[m + "_w"] = worse(sk, m) if m != "composite" else sk[m]
        for band in C.BANDS:
            other = sk[sk.band == OTHER[band]].set_index("person")
            g = fz[fz.band == band].set_index("person").loc[sorted(other.index)]
            for m in SKILLS:
                y = other.loc[g.index, m + "_w"].to_numpy()
                top = rankdata(y) <= 4
                for f in feats:
                    x = g[f].to_numpy()
                    rho, p = S.spearman_perm(y, x)
                    d, pt = S.label_perm_test(x, top)
                    rows.append(dict(skill=m, dpi=dpi, band=band, feature=f, rho=rho, p_rho=p,
                                     diff_top=d, p_top=pt, extra=f in EXTRA))
    t = pd.DataFrame(rows)
    t["joint_feature"] = ~t.extra
    t["fz_metric"] = [f.split("|")[-1] for f in t.feature]
    m = t.joint_feature
    t.loc[m, "q_rho"] = t[m].groupby(["skill", "dpi", "band", "fz_metric"])["p_rho"].transform(S.holm)
    t.loc[m, "q_top"] = t[m].groupby(["skill", "dpi", "band", "fz_metric"])["p_top"].transform(S.holm)
    return t


def max_t(subj, n_perm=20000):
    """全体の max-T: 人の対応を（dpi・帯域をまたいで）同じように入れ替え，|ρ| の最大の帰無分布を作る."""
    rng = np.random.default_rng(C.RNG_SEED)
    blocks = []
    for dpi in [C.DPI_MAIN, C.DPI_SENS]:
        fz = freezing_subject(dpi)
        feats = [c for c in fz.columns if c.startswith("LR|")]
        sk = subj[subj.dpi == dpi]
        for band in C.BANDS:
            other = sk[sk.band == OTHER[band]].set_index("person")
            persons = sorted(other.index)
            g = fz[fz.band == band].set_index("person").loc[persons]
            F = np.column_stack([rankdata(g[f]) for f in feats])
            F = (F - F.mean(0)) / np.sqrt(((F - F.mean(0)) ** 2).sum(0))
            for m in SKILLS:
                y = rankdata(worse(other, m) if m != "composite" else other[m])
                y = (y - y.mean()) / np.sqrt(((y - y.mean()) ** 2).sum())
                blocks.append((y, F))
    obs = np.max([np.abs(y @ F).max() for y, F in blocks])
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(9)
        null[i] = max(np.abs(y[p] @ F).max() for y, F in blocks)
    return obs, null


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = trial_table()
    tr.to_csv(OUT / "skill_trials.csv", index=False)
    subj = subject_skill(tr)
    subj.to_csv(OUT / "skill_subject.csv", index=False)
    chk = tr[tr.dpi == 400].merge(pd.read_csv(C.OUT / "main" / "trial_info.csv")[["person", "band", "seed", "rms"]],
                                  on=["person", "band", "seed"], suffixes=("", "_main"))
    print(f"rms の主解析との最大相対差: {np.max(np.abs(chk.rms - chk.rms_main) / chk.rms_main):.2e}")

    rel = s1_reliability(tr, subj)
    rel.to_csv(OUT / "s1_reliability.csv", index=False)
    print(rel.round(2).to_string())
    ic = s2_intercorr(subj)
    ic.to_csv(OUT / "s2_intercorr_400.csv")
    print(ic.round(2).to_string())

    t = s3_relations(subj)
    t.to_csv(OUT / "s3_relations.csv", index=False)
    obs, null = max_t(subj)
    j = t[t.joint_feature]
    j = j.assign(p_maxT=[(np.sum(null >= abs(r) - 1e-12) + 1) / (len(null) + 1) for r in j.rho])
    j.to_csv(OUT / "s3_relations_joint_maxT.csv", index=False)
    n = len(j)
    print(f"\n関節 × 凍結指標の検定 {n} 本: p_rho < 0.05 は {int((j.p_rho < 0.05).sum())} 本（偶然の期待 {0.05 * n:.0f} 本），"
          f"q_rho < 0.05 は {int((j.q_rho < 0.05).sum())} 本，最大 |ρ| = {obs:.2f}，max-T の最小 p = {j.p_maxT.min():.3f}")
    # 400 と 800 で同じ向き・両方 p < 0.1 のもの
    w = j.pivot_table(index=["skill", "band", "feature"], columns="dpi", values=["rho", "p_rho"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    rep = w[(np.sign(w.rho_400) == np.sign(w.rho_800)) & (w.p_rho_400 < 0.1) & (w.p_rho_800 < 0.1)]
    rep.to_csv(OUT / "s3_replicated_400_800.csv")
    print("\n400・800 dpi の両方で同じ向き・p < 0.1:\n", rep.round(3).to_string())
    e = t[t.extra].pivot_table(index=["feature", "skill"], columns=["dpi", "band"], values="rho")
    e.to_csv(OUT / "s3_candidates_by_skill.csv")
    print("\n前回の探索の候補 × 上手さの定義（ρ）:\n", e.round(2).to_string())


if __name__ == "__main__":
    main()
