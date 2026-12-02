# -*- coding: utf-8 -*-
"""感度解析（02_definitions.md「感度解析」）．判定には使わず，主結果の頑健性を見る．

実行: python -m freezing.run_sensitivity
出力: freezing/out/sensitivity/sensitivity.csv（条件 × 帯域 × 凍結単位 × 指標の平均 LR と検定）
      freezing/out/sensitivity/combined_bands.csv（slow・fast を被験者内で平均した LR の 0 との比較）
"""
import pandas as pd

from . import config as C
from . import core
from . import run_main as RM
from . import stats as S

OUT = C.OUT / "sensitivity"

VARIANTS = {
    "主（平均姿勢・3 Hz・固定長）": core.Opts(),
    "凍結 = 中央値": core.Opts(freeze="median"),
    "凍結 = 冒頭 5 s": core.Opts(freeze="first5s"),
    "凍結 = ストロークの中点": core.Opts(freeze="midstroke"),
    "fc = 2 Hz": core.Opts(fc=2.0),
    "fc = 5 Hz": core.Opts(fc=5.0),
    "セグメント長 = 実測": core.Opts(seglen="actual"),
    "hand モデルの遅れ補正": core.Opts(lag_correct=True),
    "trial_01 を除外": core.Opts(exclude_trial01=True),
    "800 dpi": core.Opts(dpi=C.DPI_SENS),
}
COLS = ["band", "unit_type", "metric", "unit", "mean_LR", "ci_lo", "ci_hi", "p_zero", "q_zero",
        "rho_rms", "p_rho", "diff_top", "p_top", "diff_fps", "p_fps", "mean_delta"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, comb = [], []
    for name, opts in VARIANTS.items():
        print(f"- {name}")
        eff, subj, perf, t, info = RM.run_all(opts, save=False)
        t = t[t.metric.isin(C.METRICS_MAIN + ["ERR_LF"])][COLS].copy()
        t.insert(0, "variant", name)
        t.insert(1, "opts", opts.label())
        rows.append(t)
        # 帯域を合わせる（被験者内で slow と fast の LR を平均）．成績との関係は循環を避けられないので出さない
        s = subj.groupby(["person", "unit_type", "unit", "metric"])["LR"].mean().reset_index()
        for (ut, u, m), g in s[s.metric.isin(C.METRICS_MAIN)].groupby(["unit_type", "unit", "metric"]):
            lo, hi = S.boot_ci_mean(g.LR)
            comb.append(dict(variant=name, unit_type=ut, unit=u, metric=m, mean_LR=g.LR.mean(),
                             ci_lo=lo, ci_hi=hi, p_zero=S.signflip_test(g.LR)))
    pd.concat(rows).to_csv(OUT / "sensitivity.csv", index=False)
    pd.DataFrame(comb).to_csv(OUT / "combined_bands.csv", index=False)


if __name__ == "__main__":
    main()
