# -*- coding: utf-8 -*-
"""検証 V1〜V5 と，肩回旋・肘屈曲の共通誤差のシミュレーション（02_definitions.md「検証」）．

実行: python -m freezing.run_validation
出力: freezing/out/validation/*.csv
V3・V4 は全被験者をまとめた量だけを出す（成績群との関係は見ない）．
"""
import numpy as np
import pandas as pd

from . import config as C
from . import core
from . import data as D
from . import kinematics as K
from . import metrics as M
from . import synthetic as SY

OUT = C.OUT / "validation"
UP = np.array([0.0, 0.0, 1.0])


def _syn_ctx(t, band, cursor_true):
    """合成データ: カーソル = 真の手先（cm），ターゲット = 同じ（遅れのない理想の追従）."""
    return lambda tip_ref: M.make_context(t, band, tip_ref, cursor_true, cursor_true)


def v2_synthetic(n_seed=10):
    rows = []
    for band in C.BANDS:
        for seed in range(n_seed):
            t, A, L = SY.independent_arm(seed=seed, band=band)
            tip = K.fk(A, L, SY.B_ID)
            r, *_ = core.analyze(A, L, SY.B_ID, _syn_ctx(t, band, tip[:, :2] / 10), core.Opts(seglen="actual"))
            rows += [dict(r_, arm="independent", band=band, seed=seed) for r_ in r]
            try:
                t, A, L, target = SY.coordinated_arm(seed=seed, band=band)
            except RuntimeError as e:
                print(f"  [除外] {band} {e}")
                continue
            r, *_ = core.analyze(A, L, SY.B_ID, _syn_ctx(t, band, target[:, :2] / 10), core.Opts(seglen="actual"))
            rows += [dict(r_, arm="coordinated", band=band, seed=seed) for r_ in r]
    df = pd.DataFrame(rows)
    summ = (df.groupby(["arm", "band", "unit_type", "unit", "metric"])["LR"]
              .agg(["mean", "min", "max", "count"]).reset_index())
    return df, summ


def v2_amplitude_contribution(n_seed=10):
    """V2(c): 肩の揺れを大きくすると，肩の凍結による AMP の減少が大きくなる（符号と大きさ）."""
    rows = []
    for scale in [0.25, 0.5, 1.0, 2.0]:
        for seed in range(n_seed):
            sds = (5 * scale, 10 * scale, 15 * scale, 10, 6, 7)
            t, A, L = SY.independent_arm(seed=seed, band="slow", sds=sds)
            tip = K.fk(A, L, SY.B_ID)
            r, *_ = core.analyze(A, L, SY.B_ID, _syn_ctx(t, "slow", tip[:, :2] / 10),
                                 core.Opts(seglen="actual"), units=C.JOINT_UNITS)
            rows += [dict(r_, shoulder_scale=scale, seed=seed) for r_ in r if r_["metric"] == "AMP"]
    df = pd.DataFrame(rows)
    return df.groupby(["shoulder_scale", "unit"])["LR"].mean().unstack().reset_index()


def v3_static(opts=core.Opts()):
    """V3: 静止試行（ノイズのみ）の凍結効果と，課題の凍結効果（全員の量）."""
    rows = []
    for sess in D.sessions(opts.dpi):
        recs, B, _ = core.load_session(sess, opts)
        st = D.load_static_trial(sess, fc=opts.fc)
        A, Lr = K.to_dof(st.J, B[2])
        ctx_fn = lambda tip_ref: M.make_context(st.t, None)  # noqa: E731
        r, ref, extra, _ = core.analyze(A, Lr, B, ctx_fn, opts)
        rows += [dict(r_, person=sess.person, cond="static", band="static", seed=0) for r_ in r]
        for rec in recs:
            A, Lr = K.to_dof(rec.J, B[2])
            ctx_fn = lambda tip_ref, rec=rec: M.make_context(rec.t, rec.band)  # noqa: E731
            r, *_ = core.analyze(A, Lr, B, ctx_fn, opts)
            rows += [dict(r_, person=sess.person, cond="task", band=rec.band, seed=rec.seed) for r_ in r]
    df = pd.DataFrame(rows)
    df = df[df.metric.isin(["AMP", "HGT", "REM"])]
    subj = df.groupby(["person", "cond", "band", "unit", "unit_type", "metric"])[["ref", "surr", "LR", "dvar"]].mean().reset_index()
    st = subj[subj.cond == "static"][["person", "unit", "metric", "ref", "dvar", "LR"]].rename(
        columns={"ref": "ref_static", "dvar": "dvar_static", "LR": "LR_static"})
    tk = subj[subj.cond == "task"].merge(st, on=["person", "unit", "metric"])
    # 静止の REM は定数だけを除く（周波数が定義できない）ので AMP と同じ量になる
    summ = (tk.groupby(["band", "unit_type", "unit", "metric"])
              .agg(ref_task=("ref", "mean"), ref_static=("ref_static", "mean"),
                   dvar_task=("dvar", "mean"), dvar_static=("dvar_static", "mean"),
                   LR_task=("LR", "mean"), LR_static=("LR_static", "mean")).reset_index())
    summ["snr_dvar"] = summ.dvar_task / summ.dvar_static.abs().clip(lower=1e-9)
    return subj, summ


def _shift_cols(A, cols, k):
    S = A.copy()
    S[:, cols] = np.roll(A[:, cols], k, axis=0)
    return S


def v4_circular_shift(opts=core.Opts(), n_shift=C.N_SHIFT):
    """V4: 肩と手首の時系列を，肘に対して独立に巡回シフト（2 s 以上）したデータの凍結効果."""
    rng = np.random.default_rng(C.RNG_SEED)
    rows = []
    for sess in D.sessions(opts.dpi):
        recs, B, _ = core.load_session(sess, opts)
        for rec in recs:
            A, Lr = K.to_dof(rec.J, B[2])
            ctx_fn = lambda tip_ref, rec=rec: M.make_context(rec.t, rec.band)  # noqa: E731
            real, *_ = core.analyze(A, Lr, B, ctx_fn, opts, units=C.JOINT_UNITS)
            real = {(r["unit"], r["metric"]): r["LR"] for r in real}
            n = len(A)
            kmin = int(C.MIN_SHIFT_S * C.FS)
            null = {key: [] for key in real}
            for _ in range(n_shift):
                As = _shift_cols(A, C.JOINT_UNITS["shoulder"], int(rng.integers(kmin, n - kmin)))
                As = _shift_cols(As, C.JOINT_UNITS["wrist"], int(rng.integers(kmin, n - kmin)))
                rs, *_ = core.analyze(As, Lr, B, ctx_fn, opts, units=C.JOINT_UNITS)
                for r in rs:
                    null[(r["unit"], r["metric"])].append(r["LR"])
            for (u, m), v in real.items():
                nl = np.asarray(null[(u, m)])
                rows.append(dict(person=sess.person, band=rec.band, seed=rec.seed, unit=u, metric=m,
                                 LR_real=v, LR_null_mean=float(nl.mean()), LR_null_sd=float(nl.std()),
                                 pct=float(np.mean(nl < v))))
    df = pd.DataFrame(rows)
    df = df[df.metric.isin(["AMP", "HGT", "REM"])]
    subj = df.groupby(["person", "band", "unit", "metric"])[["LR_real", "LR_null_mean", "pct"]].mean().reset_index()
    summ = subj.groupby(["band", "unit", "metric"]).agg(
        LR_real=("LR_real", "mean"), LR_null=("LR_null_mean", "mean"),
        pct_mean=("pct", "mean"), n_subj_above95=("pct", lambda x: int(np.sum(x > 0.95)))).reset_index()
    return subj, summ


LAG_SYN_S = 0.2     # 合成データのターゲットに対する手の遅れ（ERR の基準を実データに近づける）


def _lagged_ctx(t, band, true_tip_cm):
    """カーソル = 真の手先，ターゲット = 真の手先を LAG_SYN_S だけ進めたもの（遅れて追う理想の追従）."""
    k = int(round(LAG_SYN_S * C.FS))
    target = np.roll(true_tip_cm, -k, axis=0)
    return lambda tip_ref: M.make_context(t, band, tip_ref, true_tip_cm, target)


def common_error_sim(n_seed=10, modes=("iso", "swivel")):
    """肘の点の共通誤差 → 肩回旋・肘屈曲の見かけの補償（独立な合成腕）．

    誤差 0 の行は「協調のない腕で，その自由度の寄与が消えるだけ」の基準になる．
    """
    rows = []
    pair = {"hum_rot+el_flex": [2, 3]}
    units = {**C.UNITS, **pair}
    for mode in modes:
        for sd in C.COMMON_ERR_SD:
            for band in C.BANDS:
                for seed in range(n_seed):
                    t, A, L = SY.independent_arm(seed=seed, band=band)
                    J = SY.points_from_dof(A, L)
                    true_tip = J["mcp3"][:, :2] / 10
                    Jn = SY.add_elbow_error(J, sd, seed=1000 + seed, mode=mode)
                    An, Ln = K.to_dof(Jn, UP)
                    r, *_ = core.analyze(An, Ln, SY.B_ID, _lagged_ctx(t, band, true_tip), core.Opts(), units=units)
                    rhum = float(np.corrcoef(An[:, 2], An[:, 3])[0, 1])
                    rows += [dict(r_, mode=mode, err_sd=sd, band=band, seed=seed, r_humrot_elflex=rhum) for r_ in r]
    df = pd.DataFrame(rows)
    df = df[df.unit.isin(["hum_rot", "el_flex", "hum_rot+el_flex", "shoulder", "elbow", "wrist"])]
    return df.groupby(["mode", "err_sd", "band", "unit", "metric"]).agg(
        LR=("LR", "mean"), r_humrot_elflex=("r_humrot_elflex", "mean")).reset_index()


def coordinated_arm_r(n_seed=10):
    """協調する合成腕（手先を机面に拘束）で生じる肩回旋と肘屈曲の相関（表現の幾何による相関の目安）."""
    rows = []
    for band in C.BANDS:
        for seed in range(n_seed):
            try:
                t, A, L, _ = SY.coordinated_arm(seed=seed, band=band)
            except RuntimeError:
                continue
            rows.append(dict(band=band, seed=seed, r_humrot_elflex=float(np.corrcoef(A[:, 2], A[:, 3])[0, 1])))
    return pd.DataFrame(rows)


def v5_reproducible():
    a, *_ = core.run(core.Opts(), verbose=False)
    b, *_ = core.run(core.Opts(), verbose=False)
    return bool(a.equals(b)), len(a)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("V2 合成データ")
    df, summ = v2_synthetic()
    df.to_csv(OUT / "v2_synthetic_trials.csv", index=False)
    summ.to_csv(OUT / "v2_synthetic_summary.csv", index=False)
    v2_amplitude_contribution().to_csv(OUT / "v2_amp_vs_shoulder_scale.csv", index=False)
    print("共通誤差のシミュレーション")
    common_error_sim().to_csv(OUT / "common_error_sim.csv", index=False)
    coordinated_arm_r().to_csv(OUT / "coordinated_arm_r.csv", index=False)
    print("V3 静止試行")
    subj, summ = v3_static()
    subj.to_csv(OUT / "v3_static_subject.csv", index=False)
    summ.to_csv(OUT / "v3_static_summary.csv", index=False)
    print("V4 巡回シフト")
    subj, summ = v4_circular_shift()
    subj.to_csv(OUT / "v4_shift_subject.csv", index=False)
    summ.to_csv(OUT / "v4_shift_summary.csv", index=False)
    print("V5 再現性")
    same, n = v5_reproducible()
    pd.DataFrame([dict(identical=same, n_rows=n)]).to_csv(OUT / "v5_reproducible.csv", index=False)
    print(f"  2 回の実行の一致: {same}（{n} 行）")


if __name__ == "__main__":
    main()
