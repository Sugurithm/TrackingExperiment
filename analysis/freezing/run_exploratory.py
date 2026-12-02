# -*- coding: utf-8 -*-
"""探索的な解析（仮説の判定には使わない．decisions.md 2026-11-29 の事後の追加）．

E1 2 自由度の同時凍結: hum_rot + el_flex，肩 + 肘．
   補償していれば，同時に凍結したときの悪化は，片方だけを凍結したときより小さくなる（打ち消し合いが残るため）．
   補償がなければ，同時の凍結の効果は片方ずつより大きい（寄与が足し合わさる）．
E2 方向別の振幅: AMP_u（左右）と AMP_v（前後）の凍結効果（既に main の tests.csv にある．ここでは表を作るだけ）．

実行: python -m freezing.run_exploratory
出力: freezing/out/exploratory/
"""
import numpy as np
import pandas as pd

from . import config as C
from . import core
from . import data as D
from . import kinematics as K
from . import metrics as M
from . import stats as S

OUT = C.OUT / "exploratory"
PAIRS = {"hum_rot+el_flex": [2, 3], "shoulder+elbow": [0, 1, 2, 3]}


def pair_freezing(opts=core.Opts()):
    units = {"hum_rot": [2], "el_flex": [3], **PAIRS}
    rows = []
    for sess in D.sessions(opts.dpi):
        recs, B, _ = core.load_session(sess, opts)
        for rec in recs:
            A, Lr = K.to_dof(rec.J, B[2])
            ctx_fn = lambda tip_ref, rec=rec: M.make_context(rec.t, rec.band, tip_ref, rec.cursor, rec.target)  # noqa: E731
            r, *_ = core.analyze(A, Lr, B, ctx_fn, opts, units=units)
            rows += [dict(x, person=sess.person, band=rec.band, seed=rec.seed) for x in r]
    df = pd.DataFrame(rows)
    subj = df.groupby(["person", "band", "unit", "metric"])["LR"].mean().reset_index()
    out = []
    for (band, metric, unit), g in subj.groupby(["band", "metric", "unit"]):
        lo, hi = S.boot_ci_mean(g.LR)
        out.append(dict(band=band, metric=metric, unit=unit, mean_LR=g.LR.mean(), ci_lo=lo, ci_hi=hi,
                        p_zero=S.signflip_test(g.LR)))
    summ = pd.DataFrame(out)
    # 同時凍結 − 片方ずつの大きいほう（被験者ごと）．負 = 打ち消し合い（補償）
    w = subj.pivot_table(index=["person", "band", "metric"], columns="unit", values="LR").reset_index()
    w["pair_minus_max_single"] = w["hum_rot+el_flex"] - w[["hum_rot", "el_flex"]].max(axis=1)
    comp = []
    for (band, metric), g in w.groupby(["band", "metric"]):
        x = g.pair_minus_max_single.to_numpy()
        lo, hi = S.boot_ci_mean(x)
        comp.append(dict(band=band, metric=metric, mean=x.mean(), ci_lo=lo, ci_hi=hi,
                         p_zero=S.signflip_test(x), n_neg=int(np.sum(x < 0))))
    return subj, summ, pd.DataFrame(comp)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subj, summ, comp = pair_freezing()
    subj.to_csv(OUT / "e1_pair_subject.csv", index=False)
    summ.to_csv(OUT / "e1_pair_summary.csv", index=False)
    comp.to_csv(OUT / "e1_pair_vs_single.csv", index=False)
    print(comp.round(3).to_string())


if __name__ == "__main__":
    main()
