# フリージング解析（Verrel et al. 2014 の方法をトラッキング課題に適用）

ある関節を試行内の平均姿勢に固定し，他の関節は実測のまま手先を再構成した「サロゲート」と，凍結なしの再構成を比べる．
効果は LR = log10(サロゲートの指標 ÷ 凍結なしの指標)．

- 設計: `00_survey.md`（探索），`01_hypotheses.md`（仮説），`02_definitions.md`（定義），`decisions.md`（判断の記録）
- 結果: `report.md`（主解析），`explore_skill.md`（探索: 上手い人と下手な人の違い），`skill_definitions.md`（上手さの定義を変えた解析），`learning.md`（練習による変化）

## 実行

`analysis/` で，既存の仮想環境を使う（numpy・scipy・pandas・matplotlib のみ．pytest は不要）．
パッケージは `analysis/freezing/`．リポジトリ直下は `config.py` が `recordings/` を上へたどって探す．

```bash
cd analysis
source ../.venv/bin/activate
python -m freezing.tests.test_all      # 単体テスト（12 件）
python -m freezing.run_main            # 主解析（約 6 s）→ out/main/
python -m freezing.run_validation      # 検証 V1〜V5・共通誤差のシミュレーション（約 1 分）→ out/validation/
python -m freezing.run_sensitivity     # 感度解析（約 45 s）→ out/sensitivity/
python -m freezing.run_exploratory     # 探索（2 自由度の同時凍結）→ out/exploratory/
python -m freezing.make_figures        # 図 → out/figures/
python -m freezing.run_explore_skill   # 探索: 上手い人と下手な人の違い（約 40 s）→ out/explore_skill/（x6〜x8 は explore_skill.md 参照）
python -m freezing.make_figures_explore  # 図 7
python -m freezing.run_skill_definitions # 上手さを Q2_accuracy の 7 指標で定義し直す → out/skill_defs/
python -m freezing.run_learning         # 練習による変化（セッション順）→ out/learning/
```

`recordings/` は読むだけで，書き込まない．既存のプログラムは改変せず，`experiment/lib/angles.py`（dof6，from_dof），`analysis/utilities.py`，`analysis/tsfresh/tsfresh_common.py`，`analysis/analysis_config.py`，`tasks/task_config.py` を import して使う．

## ファイル

| ファイル | 役割 |
|---|---|
| `config.py` | 設定（対象，前処理，凍結の単位，指標，統計，検証）．値はここだけで変える |
| `data.py` | セッション・試行の読み込み，机座標，hand モデルの遅れの推定 |
| `kinematics.py` | 関節表現（dof6 の呼び方），順運動学，円周平均，凍結 |
| `metrics.py` | 指標 AMP・HGT・REM・ERR・ERR_LF，協調の補助指標，LR |
| `core.py` | 1 試行の凍結解析（`analyze`），データセット全体の実行（`run`），被験者平均 |
| `stats.py` | 符号反転・ラベル・Spearman の正確な並べ替え検定，ブートストラップ CI，Holm |
| `synthetic.py` | 合成腕（独立・協調），肘の共通誤差（等方・スイベル） |
| `run_*.py` | 実行スクリプト．`make_figures.py` は図 |
| `tests/test_all.py` | 単体テスト |

## 主な出力（out/）

| ファイル | 中身 |
|---|---|
| `main/effects_trials.csv` | 試行 × 凍結単位 × 指標の ref・surr・LR・delta（差）・dvar（分散の差） |
| `main/effects_subject.csv` | 被験者 × 帯域 × 凍結単位 × 指標（3 試行の平均．LR_sd_within は試行間の SD） |
| `main/tests.csv` | 0 との比較（p_zero，q_zero），成績との Spearman（rho_rms，p_rho，q_rho），成績群差（diff_top，p_top，q_top），経験群差（diff_fps，p_fps，q_fps），MDC95 |
| `main/perf_subject.csv` | 被験者 × 帯域の rms・remnant，もう一方の帯域の rms，群 |
| `main/coordination.csv` | 肩回旋−肘屈曲の相関，相殺指数，PCA の次元，再構成の一致度，写像の R²，hand モデルの遅れ |
| `validation/*.csv` | V2 合成，V3 静止，V4 巡回シフト，V5 再現性，共通誤差 |
| `sensitivity/sensitivity.csv` | 感度解析の条件ごとの tests.csv の抜粋 |
| `exploratory/e1_*.csv` | 2 自由度の同時凍結 |
| `figures/fig1〜6_*.png` | 概念図，関節別の効果，群別，成績との散布図，感度解析，検証 |

列の記号: unit_type = joint（肩・肘・手首）/ dof（6 自由度），q_* = 族（帯域，指標，単位の種類）内の Holm 補正後．
