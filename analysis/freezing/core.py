# -*- coding: utf-8 -*-
"""1 試行の凍結解析と，データセット全体の実行．

analyze(A, L, B, ctx, opts) は点の由来（実測・静止・合成）を問わず使える純粋な関数．
"""
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import kinematics as K
from . import metrics as M


@dataclass(frozen=True)
class Opts:
    dpi: int = C.DPI_MAIN
    fc: float = C.FC
    seglen: str = C.SEGLEN_MAIN
    freeze: str = C.FREEZE_MAIN
    lag_correct: bool = False
    exclude_trial01: bool = False

    def label(self):
        return (f"dpi{self.dpi}_fc{self.fc:g}_{self.seglen}_{self.freeze}"
                f"{'_lag' if self.lag_correct else ''}{'_no01' if self.exclude_trial01 else ''}")


def analyze(A, Lraw, B, ctx_fn, opts=Opts(), units=None):
    """凍結なしの再構成と各凍結サロゲートの指標．

    ctx_fn(tip_ref) → metrics.Context（再構成から写像を作るため関数で渡す）．
    戻り値: (rows: list[dict], ref_metrics, extra)
    """
    units = C.UNITS if units is None else units
    L = K.seglen(Lraw, opts.seglen)
    tip_ref = K.fk(A, L, B)
    ctx = ctx_fn(tip_ref)
    ref = M.compute(tip_ref, ctx)
    values = K.freeze_values(A, opts.freeze, tip=tip_ref)
    rows = []
    for name, cols in units.items():
        tip_s = K.fk(K.freeze(A, cols, values), L, B)
        sm = M.compute(tip_s, ctx)
        utype = "joint" if name in C.JOINT_UNITS else "dof"
        for m in C.METRICS:
            if not np.isfinite(ref[m]):
                continue
            rows.append(dict(unit=name, unit_type=utype, metric=m, ref=ref[m], surr=sm[m],
                             LR=M.log_ratio(sm[m], ref[m], m), delta=sm[m] - ref[m],
                             dvar=sm[m] ** 2 - ref[m] ** 2))
    extra = {"r2_x": ctx.r2[0], "r2_y": ctx.r2[1]}
    extra.update(M.coordination(A, L, B, K.fk, K.joint_alone, values, tip_ref))
    # V1: 凍結なしのサロゲート（どの自由度も固定しない）が再構成と一致するか
    extra["v1_max_err_mm"] = float(np.max(np.abs(K.fk(K.freeze(A, [], values), L, B) - tip_ref)))
    return rows, ref, extra, tip_ref


def load_session(sess, opts):
    recs = [D.load_task_trial(sess, tr, fc=opts.fc, lag_correct=opts.lag_correct) for tr in D.task_trials(sess)]
    B, binfo = D.desk_frame([r.J["mcp3"] for r in recs])
    return recs, B, binfo


def trial_rows(rec, B, opts):
    A, Lraw = K.to_dof(rec.J, B[2])
    ctx_fn = lambda tip_ref: M.make_context(rec.t, rec.band, tip_ref, rec.cursor, rec.target)  # noqa: E731
    rows, ref, extra, tip_ref = analyze(A, Lraw, B, ctx_fn, opts)
    # 再構成と実測 MCP3（肩原点・机座標）の一致度
    meas = (rec.J["mcp3"] - rec.J["shoulder"]) @ B.T
    d = (meas - meas.mean(0)) - (tip_ref - tip_ref.mean(0))
    var_meas = np.sum(np.var(meas, axis=0))
    extra["recon_rms_mm"] = float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))
    extra["recon_explained"] = float(1 - np.sum(np.var(d, axis=0)) / var_meas)
    base = dict(id=rec.id, person=rec.person, band=rec.band, seed=rec.seed, trial=rec.dir.name)
    info = dict(base, **{k: v for k, v in rec.info.items() if k.startswith(("hand_lag", "valid_mcp3", "valid_elbow"))},
                **rec.perf, **extra)
    return [dict(base, **r) for r in rows], info


def run(opts=Opts(), verbose=True):
    """データセット全体 → (trial 単位の凍結効果 DataFrame, 試行情報 DataFrame, 机座標の情報)."""
    allrows, infos, desks = [], [], []
    for sess in D.sessions(opts.dpi):
        recs, B, binfo = load_session(sess, opts)
        desks.append(dict(person=sess.person, dpi=sess.dpi, dir=sess.dir.name, **{
            "normal_x": B[2, 0], "normal_y": B[2, 1], "normal_z": B[2, 2],
            "normal_sd_mm": binfo["normal_sd_mm"]}))
        for rec in recs:
            if opts.exclude_trial01 and rec.dir.name.startswith("trial_01"):
                continue
            rows, info = trial_rows(rec, B, opts)
            allrows += rows
            infos.append(info)
        if verbose:
            print(f"  {sess.person} ({sess.dir.name}): {len(recs)} 試行")
    eff = pd.DataFrame(allrows)
    eff["opts"] = opts.label()
    return eff, pd.DataFrame(infos), pd.DataFrame(desks)


def subject_means(eff):
    """試行 → 被験者（帯域内の平均．D20）．"""
    g = eff.groupby(["person", "band", "unit", "unit_type", "metric"])
    out = g[["LR", "delta", "dvar", "ref", "surr"]].mean()
    out["LR_sd_within"] = g["LR"].std(ddof=1)
    out["n_trials"] = g.size()
    return out.reset_index()


def opts_dict(opts):
    return asdict(opts)
