# -*- coding: utf-8 -*-
"""合成データ（検証 V2 と共通誤差のシミュレーション）．

座標系は机座標そのもの（B = 単位行列，up = (0, 0, 1)）．角度は angles.py と同じ定義．
  independent_arm : 6 自由度が互いに独立（位相がランダムな正弦波の和 + 低域の雑音）
  coordinated_arm : 手先を机面（高さ一定）に拘束する逆運動学で作った腕．肩回旋は独立に揺れ，
                    肩の仰角・方位と肘屈曲が手先の位置を保つように補償する
"""
import numpy as np
from scipy.signal import butter, filtfilt

from . import config as C
from . import kinematics as K

B_ID = np.eye(3)
L_SYN = np.array([230.0, 225.0, 68.0])                    # 実測の中央値の典型値 [mm]
POSE0 = np.array([40.0, -150.0, -155.0, 58.0, 18.0, 22.0])   # 平均姿勢 [deg]（9 名の実測の典型値）


def lowpass_noise(rng, n, sd, fc=C.FC, fs=C.FS, dims=1):
    b, a = butter(4, fc / (fs / 2))
    x = filtfilt(b, a, rng.standard_normal((n + 400, dims)), axis=0)[200:-200]
    return sd * x / x.std(0)


def sines(rng, t, band, sd):
    ns = sorted(set(C.FREQS[band]["x"]) | set(C.FREQS[band]["y"]))
    x = sum(np.sin(2 * np.pi * n / C.T * t + rng.uniform(0, 2 * np.pi)) / np.sqrt(n) for n in ns)
    return sd * x / x.std()


def time_axis(T=C.T, fs=C.FS):
    return np.arange(int(round(T * fs))) / fs


def independent_arm(seed=0, band="slow", sds=(5, 10, 15, 10, 6, 7), noise_frac=0.3):
    rng = np.random.default_rng(seed)
    t = time_axis()
    A = np.empty((len(t), 6))
    for i, sd in enumerate(sds):
        A[:, i] = POSE0[i] + sines(rng, t, band, sd) + lowpass_noise(rng, len(t), sd * noise_frac)[:, 0]
    return t, A, np.broadcast_to(L_SYN, (len(t), 3)).copy()


def _ik(A_init, target, free_cols, L, n_homotopy=20, iters=8):
    """free_cols の 3 自由度を動かして手先を target (N,3) に合わせる．

    平均姿勢から目標までを n_homotopy 段に分け（ホモトピー），各段で減衰ニュートン法を回す．
    いきなり最終の目標を解くと，一部のフレームが別の解の枝や特異姿勢へ飛ぶため．
    """
    A0 = np.broadcast_to(A_init.mean(0), A_init.shape).copy()
    tip0 = K.fk(A0, L, B_ID)
    A = A0.copy()
    for s in np.linspace(0, 1, n_homotopy + 1)[1:]:
        fixed = [c for c in range(6) if c not in free_cols]
        A[:, fixed] = A0[:, fixed] + s * (A_init[:, fixed] - A0[:, fixed])
        A = _newton(A, tip0 + s * (target - tip0), free_cols, L, iters)
    return _newton(A, target, free_cols, L, 30)


def _newton(A, target, free_cols, L, iters):
    A = A.copy()
    h = 1e-3
    for _ in range(iters):
        f = K.fk(A, L, B_ID) - target
        if np.max(np.abs(f)) < 1e-6:
            break
        J = np.empty((len(A), 3, 3))
        for j, c in enumerate(free_cols):
            Ah = A.copy()
            Ah[:, c] += h
            J[:, :, j] = (K.fk(Ah, L, B_ID) - target - f) / h
        # 減衰最小二乗（特異姿勢の近くで発散しないように）
        JT = np.transpose(J, (0, 2, 1))
        step = np.linalg.solve(JT @ J + 1e-3 * np.eye(3), -(JT @ f[..., None]))[..., 0]
        A[:, free_cols] += np.clip(step, -5, 5)
    return A


def coordinated_arm(seed=0, band="slow", amp_mm=(30.0, 20.0), humrot_sd=15.0, wrist_sd=(6.0, 7.0),
                    noise_frac=0.3):
    """手先は机面内の経路（高さ一定），肩回旋と手首は独立に揺れる．肩の仰角・方位と肘屈曲が補償する."""
    rng = np.random.default_rng(seed)
    t = time_axis()
    L = np.broadcast_to(L_SYN, (len(t), 3)).copy()
    A0 = np.broadcast_to(POSE0, (len(t), 6)).copy()
    tip0 = K.fk(A0[:1], L[:1], B_ID)[0]
    target = np.broadcast_to(tip0, (len(t), 3)).copy()
    target[:, 0] += sines(rng, t, band, amp_mm[0])
    target[:, 1] += sines(rng, t, band, amp_mm[1])
    # 補償される側の揺れ: ターゲット周波数の成分 + 低域の雑音（雑音は REM に効く）
    for c, sd in [(2, humrot_sd), (4, wrist_sd[0]), (5, wrist_sd[1])]:
        A0[:, c] += sines(rng, t, band, sd) + lowpass_noise(rng, len(t), sd * noise_frac)[:, 0]
    A = _ik(A0, target, [0, 1, 3], L)
    err = float(np.max(np.abs(K.fk(A, L, B_ID) - target)))
    if err > 1e-3:
        raise RuntimeError(f"逆運動学が収束しない（seed = {seed}，最大誤差 {err:.1f} mm）")
    return t, A, L, target


def points_from_dof(A, L):
    """6 自由度 → 肩・肘・手首・MCP3 の点（肩は原点．机座標）．"""
    import angles as ANG
    tip1 = ANG.from_dof(np.column_stack([A[:, :1], A[:, 1:2], A[:, 2:3], np.zeros((len(A), 3))]),
                        np.column_stack([L[:, 0], np.zeros(len(A)), np.zeros(len(A))]))
    tip2 = ANG.from_dof(A, np.column_stack([L[:, 0], L[:, 1], np.zeros(len(A))]))
    tip3 = ANG.from_dof(A, L)
    sh = np.zeros_like(tip3)
    return {"shoulder": sh, "elbow": tip1, "wrist_pose": tip2, "wrist": tip2.copy(), "mcp3": tip3}


def add_elbow_error(J, sd, seed=0, fc=1.0, mode="iso"):
    """肘の点に低域の誤差を加える（MediaPipe の肘推定誤差の模擬）．

    mode = "iso"    : 上腕に直交する等方的な誤差
           "swivel" : 肩−手首の軸まわりに肘を回す誤差（単眼の姿勢推定で典型的なあいまいさ．
                      手首と手先は動かない．肘の変位の SD が sd [mm] になるように角度を決める）
    """
    rng = np.random.default_rng(seed)
    J = {k: v.copy() for k, v in J.items()}
    if mode == "iso":
        e1 = J["elbow"] - J["shoulder"]
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        noise = lowpass_noise(rng, len(e1), sd, fc=fc, dims=3)
        noise -= np.sum(noise * e1, axis=1, keepdims=True) * e1
        J["elbow"] = J["elbow"] + noise
    elif mode == "swivel":
        sh, el, wr = J["shoulder"], J["elbow"], J["wrist_pose"]
        k = wr - sh
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        r = el - sh
        r_par = np.sum(r * k, axis=1, keepdims=True) * k
        r_perp = r - r_par
        rad = np.linalg.norm(r_perp, axis=1).mean()
        phi = lowpass_noise(rng, len(sh), sd / max(rad, 1e-9), fc=fc)[:, 0][:, None]
        rot = r_par + np.cos(phi) * r_perp + np.sin(phi) * np.cross(k, r_perp)
        J["elbow"] = sh + rot
    else:
        raise ValueError(mode)
    return J
