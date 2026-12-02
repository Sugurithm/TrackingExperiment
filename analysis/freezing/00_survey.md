# 00 探索の結果（2026-11-29）

対象リポジトリ: `TrackingExperiment/`（git: main，origin と同期．作業ツリーに未 commit の変更 `analysis/README.md` など 4 件あり．本解析はそれらに触れない）．

## 1. リポジトリ構成と再利用できる関数

| 場所 | 中身 | 本解析での使い方 |
|---|---|---|
| `experiment/lib/angles.py` | `dof6()`（3 次元点 → 6 自由度 [deg]），`from_dof()`（6 自由度 + セグメント長 → 肩原点の手先位置．`dof6` の厳密な逆） | **そのまま import**．関節表現と順運動学（FK）の唯一の実装として使う |
| `analysis/utilities.py` | `find_trials()`（やり直し試行の選択），`icc_oneway()`，`projection_shares()` | 試行の探索と ICC |
| `analysis/analysis_config.py` | 9 名・400 dpi のセッション一覧，人 ID（A〜I），群（FPS / nonFPS） | 対象の定義に使う |
| `analysis/tsfresh/tsfresh_common.py` | `load_joints_fixed()`（課題時刻 0〜40 s を固定 60 Hz・2400 点に並べ，3 Hz ローパス），`fit_target_freqs()`，`targets_y()`（rms・remnant） | 前処理と成績指標 |
| `tasks/task_config.py` | 帯域の周波数（n/40 s），trial_s = 40 s | ターゲット周波数 |

プロンプトとの食い違い（**実際のコード・データを正とした**）:

- `aim_coordination/`，`tools/` は存在しない．過去の `aim_eval/`（a8_dof.py ほか）は git 履歴（d51bb4e，2026-11-05 まで）にのみ残る．現行の作業ツリーにはない．
- 「関節固定法（その関節だけ動かし他を平均姿勢に固定）」「巡回シフト・サロゲート検定」の**汎用関数**は現行コードにない．巡回シフトは `analysis/tsfresh/tsfresh_5_noise_check.py`，`analysis/window/` の中に個別に書かれているのみ．よって本解析で新たに実装した．
- 並べ替え検定・ICC: ICC は `utilities.icc_oneway` がある．並べ替え検定は個別スクリプト内のみ．
- `rms_lagfree_mm`，`on_pct` は現行コードにない（`on_pct` は履歴の `aim_eval/a6_task.py` のみ）．現行の成績指標は `analysis/tsfresh/out/tsfresh/1_dataset/y.csv` の `rms`，`rem_x`，`rem_y`，`remnant`（単位は**画面 cm**．mm ではない）．本解析では `rms` を主の成績にし，遅れを除いた誤差は自分で定義した（02_definitions.md）．
- 6 自由度の寄与率（肩 57〜73% など），ICC 0.86〜0.93，MoCap 比較の結果のファイルは現行の作業ツリーで見つからなかった．`experiment/compare_joints.py` はあるが，その出力（誤差の数値）は見つからない．よって H4 の頑健性は**人工的な共通誤差のシミュレーション**で調べた．

## 2. データ

- 場所: `recordings/aim_<名前><dpi>_<日時>/trial_XX_<band>_s<seed>/`．各試行に `task.csv` と `joints/rs_joints.npz`．
- **被験者 9 名 × 2 セッション（400 dpi と 800 dpi）× 7 試行**（trial_00_static_pre = 10 s 静止，trial_01〜03 = slow s1〜s3，trial_04〜06 = fast s1〜s3）．プロンプトの「1 人 slow 3 + fast 3」は 1 セッション分に当たる．やり直し試行（`_2`）はない．
- `session.json` は存在しない．dpi はフォルダ名から取る．`task.csv` のカーソル利得（cm / count）は 400・800 とも 0.00318 で同じなので，dpi はマウス側の設定で変えている．手先 → カーソルの写像の傾き（mm あたりの画面 cm）は 800 dpi で約 2 倍になり，フォルダ名と矛盾しない（下記）．
- `rs_joints.npz` のキー: `t`（PC 時刻 [s]），`names` = [shoulder, elbow, wrist, wrist_pose, mcp3]，`P_C`（カメラのカラー光学座標系 [mm]．x 右・y 下・z 奥），`uv`，`status`，`vis`，左腕の同種キー，`pose_found`，`hand_code` など．`wrist` は hand モデル，`wrist_pose` は pose モデル．
- **サンプリングは約 59.5 Hz**（プロンプトの「約 30 fps」と異なる．stride = 1）．
- 欠損: 多くの試行で 0%．最大は Keito400 fast_s3 の 5%（B_fast_s3．既存の解析でも除外の感度分析あり），xin のセッションで 0.3〜1.6%．Suzuka・Yuuki の一部試行は npz が短い（約 2600 フレーム）が，解析区間 0〜40 s は覆う．
- `task.csv` の列: frame, t（課題時刻．負は立ち上がり），epoch，target_x/y_cm，cursor_x/y_cm，mouse_dx/dy_counts，n_events，on_target．マウスの移動量は **counts**（cm ではない）．
- 机座標系はコードにない（`angles.py` に「机座標 up = (0,0,1)」の記述のみ）．手先（MCP3）軌跡の PCA の最小分散方向で机の法線を推定すると，法線 ≈ (0, −0.55, −0.83)（カメラ座標）．最小分散方向の SD は 1.3〜2.6 mm で，面内（20〜75 mm）より 1 桁以上小さく，平面への当てはめはよい．
- 肩の仰角は 25〜55°で，`dof6` の特異点（上腕が真下，仰角 0°）から十分離れている．

## 3. 成績指標

- `y.csv`（54 試行 = 9 名 × 6，400 dpi のみ）に rms・remnant がある．本解析では task.csv から同じ定義で再計算し，y.csv と一致するかを検証する．
- 9 名の rms（帯域内の 3 試行の平均）の slow と fast の Spearman 相関は ρ = 0.87（p = 0.0025）．**slow で分けても fast で分けても上位 4 名は同じ（A, D, E, H）**．

## 4. 被験者のメタ情報

`analysis_config.py` の対応（記録フォルダ名で確認済み）:

| ID | 名前 | 群 |
|---|---|---|
| A | kakeru | FPS |
| B | Keito | nonFPS |
| C | Kosuke | nonFPS |
| D | Suguru | FPS |
| E | Syou | FPS |
| F | xin | FPS |
| G | Yuuki | nonFPS |
| H | Yuya | FPS |
| I | Suzuka | nonFPS |

FPS 5 名・非 FPS 4 名はプロンプトと一致．成績上位 4 名（A, D, E, H）はすべて FPS 群で，成績群と経験群はほぼ重なる（違いは F のみ）．

## 5. 手先 → カーソルの写像の予備確認（成績群は見ていない）

肩原点の MCP3（3 次元）からカーソル（2 次元）への線形写像の R² は x で 0.78〜0.98，y で 0.29〜0.94．y（前後方向）は当てはまりが弱い．マウスの前後の動きの一部が指や手の回転で作られ，MCP3 に映らないためと考えられる．写像を使う指標（追従誤差）はこの限界を持つ．
