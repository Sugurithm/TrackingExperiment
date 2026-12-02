# -*- coding: utf-8 -*-
"""主解析: 400 dpi・9 名の凍結効果と統計（01_hypotheses.md の族と検定）．

実行: python -m freezing.run_main
出力: freezing/out/main/
  effects_trials.csv    試行 × 凍結単位 × 指標（ref，surr，LR，delta，dvar）
  effects_subject.csv   被験者 × 帯域 × 凍結単位 × 指標（3 試行の平均）
  trial_info.csv        試行ごとの成績・写像の R²・再構成の一致度・協調の補助指標
  perf_subject.csv      被験者 × 帯域の成績（rms，remnant）と群
  tests.csv             検定（0 との比較，成績との Spearman，成績群差，経験群差）
  group_desc.csv        群ごとの平均 LR と CI（記述のみ）
  coordination.csv      協調の補助指標（被験者の平均）
  checks.csv            y.csv との一致，MDC95
"""
import numpy as np
import pandas as pd

from . import config as C
from . import core
from . import stats as S

OUT = C.OUT / "main"
OTHER = {"slow": "fast", "fast": "slow"}


def perf_table(info):
    p = info.groupby(["person", "band"])[["rms", "remnant"]].mean().reset_index()
    p["group"] = p.person.map(C.GROUP_OF)
    p["date"] = p.person.map(C.DATE_OF)
    # 循環を避ける: 帯域 b の LR には，もう一方の帯域の成績を対応させる（D18）
    oth = p.rename(columns={"rms": "rms_other", "remnant": "remnant_other"})[["person", "band", "rms_other", "remnant_other"]]
    oth["band"] = oth.band.map(OTHER)
    p = p.merge(oth, on=["person", "band"])
    p["rank_other"] = p.groupby("band").rms_other.rank()
    p["top"] = p.rank_other <= 4                          # 上位 4 名（rms が小さい）
    return p


def tests(subj, perf, metrics=None):
    metrics = metrics or C.METRICS
    d = subj.merge(perf[["person", "band", "rms_other", "remnant_other", "top", "group"]], on=["person", "band"])
    rows = []
    for (band, utype, metric, unit), g in d[d.metric.isin(metrics)].groupby(["band", "unit_type", "metric", "unit"]):
        g = g.sort_values("person")
        x = g.LR.to_numpy()
        lo, hi = S.boot_ci_mean(x)
        rho, p_rho = S.spearman_perm(g.rms_other, x)
        rho_rem, p_rem = S.spearman_perm(g.remnant_other, x)
        dt, p_top = S.label_perm_test(x, g.top.to_numpy())
        dt_lo, dt_hi = S.boot_ci_diff(x, g.top.to_numpy())
        df_, p_fps = S.label_perm_test(x, (g.group == "FPS").to_numpy())
        df_lo, df_hi = S.boot_ci_diff(x, (g.group == "FPS").to_numpy())
        rows.append(dict(band=band, unit_type=utype, metric=metric, unit=unit, n=len(x),
                         mean_LR=x.mean(), ci_lo=lo, ci_hi=hi, p_zero=S.signflip_test(x),
                         n_pos=int(np.sum(x > 0)), mean_delta=g.delta.mean(),
                         mean_ratio_pct=100 * (10 ** x.mean() - 1),
                         rho_rms=rho, p_rho=p_rho, rho_remnant=rho_rem, p_rho_remnant=p_rem,
                         diff_top=dt, diff_top_lo=dt_lo, diff_top_hi=dt_hi, p_top=p_top,
                         diff_fps=df_, diff_fps_lo=df_lo, diff_fps_hi=df_hi, p_fps=p_fps,
                         mdc95=S.mdc95(np.sqrt(np.nanmean(g.LR_sd_within ** 2)))))
    t = pd.DataFrame(rows)
    # 族 = （帯域，指標，問い，単位の種類）ごとの凍結単位で Holm
    for p in ["p_zero", "p_rho", "p_top", "p_fps", "p_rho_remnant"]:
        t[p.replace("p_", "q_")] = t.groupby(["band", "metric", "unit_type"])[p].transform(lambda v: S.holm(v))
    return t


def group_desc(subj, perf):
    d = subj.merge(perf[["person", "band", "top", "group"]], on=["person", "band"])
    d["perf_group"] = np.where(d.top, "上位", "下位")
    rows = []
    for col in ["perf_group", "group"]:
        for keys, g in d.groupby(["band", "unit_type", "metric", "unit", col]):
            lo, hi = S.boot_ci_mean(g.LR)
            rows.append(dict(zip(["band", "unit_type", "metric", "unit", "level"], keys), axis=col,
                             n=len(g), mean_LR=g.LR.mean(), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def run_all(opts=core.Opts(), out=OUT, save=True):
    eff, info, desk = core.run(opts, verbose=save)
    subj = core.subject_means(eff)
    perf = perf_table(info)
    t = tests(subj, perf)
    if save:
        out.mkdir(parents=True, exist_ok=True)
        eff.to_csv(out / "effects_trials.csv", index=False)
        subj.to_csv(out / "effects_subject.csv", index=False)
        info.to_csv(out / "trial_info.csv", index=False)
        desk.to_csv(out / "desk_frame.csv", index=False)
        perf.to_csv(out / "perf_subject.csv", index=False)
        t.to_csv(out / "tests.csv", index=False)
        group_desc(subj, perf).to_csv(out / "group_desc.csv", index=False)
        coord = info.groupby(["person", "band"])[["r_humrot_elflex", "cancel_index", "pca_n90",
                                                   "alone_var_shoulder", "alone_var_elbow", "alone_var_wrist",
                                                   "recon_explained", "recon_rms_mm", "r2_x", "r2_y",
                                                   "hand_lag_s"]].mean().reset_index()
        coord.to_csv(out / "coordination.csv", index=False)
        checks(info, out)
    return eff, subj, perf, t, info


def checks(info, out):
    rows = []
    y = pd.read_csv(C.ROOT / "analysis/tsfresh/out/tsfresh/1_dataset/y.csv", index_col="id")
    for _, r in info.iterrows():
        if r.id in y.index:
            rows.append(dict(id=r.id, rms=r.rms, rms_ycsv=y.loc[r.id, "rms"],
                             rel_diff=abs(r.rms - y.loc[r.id, "rms"]) / y.loc[r.id, "rms"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "check_rms_vs_ycsv.csv", index=False)
    print(f"  y.csv との rms の最大相対差: {df.rel_diff.max():.2e}（{len(df)} 試行）")


if __name__ == "__main__":
    run_all()
