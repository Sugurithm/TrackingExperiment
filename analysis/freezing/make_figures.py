# -*- coding: utf-8 -*-
"""図（7. 成果物の (1)〜(6)）．run_main・run_validation・run_sensitivity・run_exploratory の後に実行する．

実行: python -m freezing.make_figures
出力: freezing/out/figures/fig1〜fig6_*.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from . import config as C         # noqa: E402
from . import core                # noqa: E402
from . import data as D           # noqa: E402
from . import kinematics as K     # noqa: E402

plt.rcParams.update({"font.family": ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "font.size": 9})
OUT = C.OUT / "figures"
MAIN = C.OUT / "main"
JOINT_COLOR = {"shoulder": "#257de0", "elbow": "#f47230", "wrist": "#00b894"}   # 既定の順（青・橙・水）
JOINT_JA = {"shoulder": "肩", "elbow": "肘", "wrist": "手首"}
GROUP_COLOR = {"上位": "#257de0", "下位": "#f47230", "FPS": "#257de0", "nonFPS": "#f47230"}
METRIC_JA = {"AMP": "AMP（振幅）", "HGT": "HGT（机面に直交する変動）", "REM": "REM（ターゲット外の変動）",
             "ERR": "ERR（追従誤差）"}
BAND_JA = {"slow": "slow", "fast": "fast"}
JOINTS = ["shoulder", "elbow", "wrist"]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def fig1_concept():
    """実測（再構成）と凍結サロゲートの手先軌跡（D さん slow s2 の例）."""
    sess = [s for s in D.sessions() if s.person == "D"][0]
    recs, B, _ = core.load_session(sess, core.Opts())
    rec = [r for r in recs if r.band == "slow" and r.seed == 2][0]
    A, L = K.to_dof(rec.J, B[2])
    L = K.seglen(L)
    v = K.freeze_values(A)
    ref = K.fk(A, L, B)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), gridspec_kw={"height_ratios": [1.6, 1]})
    sl = slice(0, int(20 * C.FS))
    for ax, j in zip(axs[0], JOINTS):
        s = K.fk(K.freeze(A, C.JOINT_UNITS[j], v), L, B)
        ax.plot(ref[sl, 0] - ref[:, 0].mean(), ref[sl, 1] - ref[:, 1].mean(), color="#9c9c9c", lw=1.2, label="凍結なし（再構成）")
        ax.plot(s[sl, 0] - s[:, 0].mean(), s[sl, 1] - s[:, 1].mean(), color=JOINT_COLOR[j], lw=1.6,
                label=f"{JOINT_JA[j]}を凍結")
        ax.set_aspect("equal")
        ax.set_title(f"{JOINT_JA[j]}を凍結（机面内，最初の 20 s）")
        ax.set_xlabel("u（左右）[mm]")
        ax.set_ylabel("v（前後）[mm]")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    for ax, j in zip(axs[1], JOINTS):
        s = K.fk(K.freeze(A, C.JOINT_UNITS[j], v), L, B)
        ax.plot(rec.t[sl], ref[sl, 2] - ref[:, 2].mean(), color="#9c9c9c", lw=1.2, label="凍結なし")
        ax.plot(rec.t[sl], s[sl, 2] - s[:, 2].mean(), color=JOINT_COLOR[j], lw=1.6, label=f"{JOINT_JA[j]}を凍結")
        ax.set_xlabel("時間 [s]")
        ax.set_ylabel("机面の法線方向 [mm]")
        ax.set_title("手先の高さ（HGT の元の時系列）")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("図 1  凍結の概念: 1 つの関節を平均姿勢に固定し，他の関節は実測のまま手先を再構成する（被験者 D，slow s2）")
    save(fig, "fig1_concept.png")


def _dots(ax, d, metric, band, xpos):
    for i, j in enumerate(JOINTS):
        g = d[(d.metric == metric) & (d.band == band) & (d.unit == j)]
        x = xpos + i
        jit = np.linspace(-0.12, 0.12, len(g))
        ax.scatter(x + jit, g.LR, s=18, color=JOINT_COLOR[j], alpha=0.55, edgecolor="white", linewidth=0.5, zorder=3)


def fig2_joint_effects(subj, tests):
    t = tests[tests.unit_type == "joint"]
    d = subj[subj.unit_type == "joint"]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.8), sharey=False)
    for ax, m in zip(axs, C.METRICS_MAIN):
        for b_i, band in enumerate(C.BANDS):
            x0 = b_i * 4
            _dots(ax, d, m, band, x0)
            for i, j in enumerate(JOINTS):
                r = t[(t.metric == m) & (t.band == band) & (t.unit == j)].iloc[0]
                ax.errorbar(x0 + i + 0.28, r.mean_LR, yerr=[[r.mean_LR - r.ci_lo], [r.ci_hi - r.mean_LR]],
                            fmt="o", color="#333333", ms=4, lw=1.2, capsize=0, zorder=4)
        ax.axhline(0, color="#666666", lw=0.8)
        ax.set_xticks([0, 1, 2, 4, 5, 6])
        ax.set_xticklabels(["肩", "肘", "手首"] * 2)
        ax.text(1, 1.02, "slow", transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
        ax.text(5, 1.02, "fast", transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
        ax.set_title(METRIC_JA[m], pad=16)
        ax.set_ylabel("LR = log10(凍結 ÷ 凍結なし)")
    fig.suptitle("図 2  関節別の凍結効果（色の点 = 被験者 9 名，黒 = 平均と 95% CI．正 = 凍結で増える）")
    save(fig, "fig2_joint_effects.png")


def fig3_groups(subj, perf):
    d = subj[subj.unit_type == "joint"].merge(perf[["person", "band", "top", "group"]], on=["person", "band"])
    d["perf_group"] = np.where(d.top, "上位", "下位")
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.4))
    for row, (col, levels, title) in enumerate([("perf_group", ["上位", "下位"], "成績群（もう一方の帯域の rms で上位 4・下位 5）"),
                                                ("group", ["FPS", "nonFPS"], "経験群（FPS 5・非 FPS 4）")]):
        for ax, m in zip(axs[row], C.METRICS_MAIN):
            for b_i, band in enumerate(C.BANDS):
                for i, j in enumerate(JOINTS):
                    for k, lv in enumerate(levels):
                        g = d[(d.metric == m) & (d.band == band) & (d.unit == j) & (d[col] == lv)]
                        x = b_i * 4 + i + (k - 0.5) * 0.36
                        ax.scatter(np.full(len(g), x), g.LR, s=14, color=GROUP_COLOR[lv], alpha=0.6,
                                   edgecolor="white", linewidth=0.5, label=lv if (b_i == 0 and i == 0) else None)
                        ax.plot([x - 0.14, x + 0.14], [g.LR.mean()] * 2, color=GROUP_COLOR[lv], lw=2)
            ax.axhline(0, color="#666666", lw=0.8)
            ax.set_xticks([0, 1, 2, 4, 5, 6])
            ax.set_xticklabels(["肩", "肘", "手首"] * 2)
            ax.text(1, 1.02, "slow", transform=ax.get_xaxis_transform(), ha="center")
            ax.text(5, 1.02, "fast", transform=ax.get_xaxis_transform(), ha="center")
            ax.set_title(METRIC_JA[m], pad=16, fontsize=9)
            if m == "AMP":
                ax.set_ylabel(f"LR\n{title}", fontsize=8)
                ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("図 3  群別の凍結効果（点 = 被験者，横線 = 群の平均）")
    save(fig, "fig3_groups.png")


def fig4_scatter(subj, perf):
    d = subj[(subj.unit_type == "joint")].merge(perf[["person", "band", "rms_other"]], on=["person", "band"])
    t = pd.read_csv(MAIN / "tests.csv")
    fig, axs = plt.subplots(2, 4, figsize=(12, 6))
    for r_i, band in enumerate(C.BANDS):
        for ax, m in zip(axs[r_i], C.METRICS_MAIN):
            for j in JOINTS:
                g = d[(d.metric == m) & (d.band == band) & (d.unit == j)]
                rr = t[(t.band == band) & (t.metric == m) & (t.unit == j) & (t.unit_type == "joint")].iloc[0]
                ax.scatter(g.rms_other, g.LR, s=22, color=JOINT_COLOR[j], edgecolor="white", linewidth=0.5,
                           label=f"{JOINT_JA[j]} ρ={rr.rho_rms:+.2f}")
            ax.axhline(0, color="#666666", lw=0.8)
            ax.set_title(f"{band}: {METRIC_JA[m]}", fontsize=9)
            ax.set_xlabel(f"rms（{'fast' if band == 'slow' else 'slow'} の試行）[画面 cm]")
            ax.set_ylabel("LR")
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle("図 4  凍結効果と成績（循環を避けるため，もう一方の帯域の rms と対応させた．右ほど成績が悪い）")
    save(fig, "fig4_scatter_perf.png")


def fig5_sensitivity():
    s = pd.read_csv(C.OUT / "sensitivity" / "sensitivity.csv")
    s = s[(s.unit_type == "joint") & s.metric.isin(C.METRICS_MAIN)]
    variants = list(dict.fromkeys(s.variant))
    fig, axs = plt.subplots(2, 4, figsize=(13, 7), sharey=True)
    for r_i, band in enumerate(C.BANDS):
        for ax, m in zip(axs[r_i], C.METRICS_MAIN):
            for k, j in enumerate(JOINTS):
                g = s[(s.band == band) & (s.metric == m) & (s.unit == j)].set_index("variant").loc[variants]
                y = np.arange(len(variants)) + (k - 1) * 0.22
                ax.errorbar(g.mean_LR, y, xerr=[g.mean_LR - g.ci_lo, g.ci_hi - g.mean_LR], fmt="o", ms=3.5,
                            color=JOINT_COLOR[j], lw=1, label=JOINT_JA[j])
            ax.axvline(0, color="#666666", lw=0.8)
            ax.set_yticks(range(len(variants)))
            ax.set_yticklabels(variants, fontsize=8)
            ax.invert_yaxis()
            ax.set_title(f"{band}: {METRIC_JA[m]}", fontsize=9)
            ax.set_xlabel("平均 LR（95% CI）")
            if m == "AMP" and band == "slow":
                ax.legend(fontsize=8, frameon=False)
    fig.suptitle("図 5  感度解析（9 名の平均 LR）")
    save(fig, "fig5_sensitivity.png")


def fig6_validation():
    V = C.OUT / "validation"
    syn = pd.read_csv(V / "v2_synthetic_summary.csv")
    syn = syn[(syn.unit_type == "joint") & syn.metric.isin(["HGT", "REM"]) & (syn.band == "slow")]
    st = pd.read_csv(V / "v3_static_summary.csv")
    st = st[(st.unit_type == "joint") & (st.band == "slow")]
    sh = pd.read_csv(V / "v4_shift_summary.csv")
    sh = sh[sh.band == "slow"]
    ce = pd.read_csv(V / "common_error_sim.csv")
    ce = ce[(ce.band == "slow") & (ce.metric == "REM")]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
    ax = axs[0]
    for k, arm in enumerate(["independent", "coordinated"]):
        for i, m in enumerate(["HGT", "REM"]):
            g = syn[(syn.arm == arm) & (syn.metric == m)].set_index("unit").loc[JOINTS]
            x = np.arange(3) + i * 4
            ax.bar(x + (k - 0.5) * 0.38, g["mean"], width=0.36, color=["#9c9c9c", "#257de0"][k],
                   label={"independent": "独立な腕", "coordinated": "協調する腕"}[arm] if i == 0 else None)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks([0, 1, 2, 4, 5, 6])
    ax.set_xticklabels(["肩", "肘", "手首"] * 2)
    ax.text(1, 1.02, "HGT", transform=ax.get_xaxis_transform(), ha="center")
    ax.text(5, 1.02, "REM", transform=ax.get_xaxis_transform(), ha="center")
    ax.set_ylabel("平均 LR")
    ax.set_title("V2 合成データ（slow，10 本）", pad=16)
    ax.legend(fontsize=8, frameon=False)

    ax = axs[1]
    for i, m in enumerate(["AMP", "HGT", "REM"]):
        g = st[st.metric == m].set_index("unit").loc[JOINTS]
        x = np.arange(3) + i * 4
        ax.bar(x - 0.19, g.dvar_task, width=0.36, color="#257de0", label="課題" if i == 0 else None)
        ax.bar(x + 0.19, g.dvar_static, width=0.36, color="#9c9c9c", label="静止（ノイズのみ）" if i == 0 else None)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticks([0, 1, 2, 4, 5, 6, 8, 9, 10])
    ax.set_xticklabels(["肩", "肘", "手首"] * 3, fontsize=8)
    for x, m in zip([1, 5, 9], ["AMP", "HGT", "REM"]):
        ax.text(x, 1.02, m, transform=ax.get_xaxis_transform(), ha="center")
    ax.set_ylabel("凍結による分散の変化 Δvar [mm²]")
    ax.set_title("V3 ノイズ: 課題 vs 静止（slow）", pad=16)
    ax.legend(fontsize=8, frameon=False)

    ax = axs[2]
    for i, m in enumerate(["AMP", "HGT", "REM"]):
        g = sh[sh.metric == m].set_index("unit").loc[JOINTS]
        x = np.arange(3) + i * 4
        ax.bar(x - 0.19, g.LR_real, width=0.36, color="#257de0", label="実測" if i == 0 else None)
        ax.bar(x + 0.19, g.LR_null, width=0.36, color="#9c9c9c", label="巡回シフト（同期を破壊）" if i == 0 else None)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks([0, 1, 2, 4, 5, 6, 8, 9, 10])
    ax.set_xticklabels(["肩", "肘", "手首"] * 3, fontsize=8)
    for x, m in zip([1, 5, 9], ["AMP", "HGT", "REM"]):
        ax.text(x, 1.02, m, transform=ax.get_xaxis_transform(), ha="center")
    ax.set_ylabel("平均 LR")
    ax.set_title("V4 巡回シフト（slow，9 名）", pad=16)
    ax.legend(fontsize=8, frameon=False)

    ax = axs[3]
    real = pd.read_csv(MAIN / "tests.csv")
    real = real[(real.band == "slow") & (real.metric == "REM") & (real.unit_type == "dof")].set_index("unit")
    for unit, col in [("hum_rot", "#257de0"), ("el_flex", "#f47230")]:
        for mode, ls in [("iso", "-"), ("swivel", "--")]:
            g = ce[(ce.unit == unit) & (ce["mode"] == mode)]
            ax.plot(g.err_sd, g.LR, ls, color=col, marker="o", ms=4, lw=1.6,
                    label=f"{unit}（{'等方' if mode == 'iso' else 'スイベル'}）")
        ax.axhline(real.loc[unit, "mean_LR"], color=col, lw=1, ls=":")
    ax.axvline(4, color="#9c9c9c", lw=0.8)
    ax.text(4.3, ax.get_ylim()[0], "実測の肘ノイズ 約 4 mm", fontsize=7, va="bottom")
    ax.set_xlabel("肘の点に加えた共通誤差の SD [mm]")
    ax.set_ylabel("REM の LR（合成の独立な腕）")
    ax.set_title("共通誤差シミュレーション（点線 = 実測）", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.suptitle("図 6  検証")
    save(fig, "fig6_validation.png")


def main():
    subj = pd.read_csv(MAIN / "effects_subject.csv")
    perf = pd.read_csv(MAIN / "perf_subject.csv")
    tests = pd.read_csv(MAIN / "tests.csv")
    fig1_concept()
    fig2_joint_effects(subj, tests)
    fig3_groups(subj, perf)
    fig4_scatter(subj, perf)
    fig5_sensitivity()
    fig6_validation()
    print(f"図を {OUT} に保存しました")


if __name__ == "__main__":
    main()
