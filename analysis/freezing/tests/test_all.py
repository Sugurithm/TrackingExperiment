# -*- coding: utf-8 -*-
"""単体テスト．pytest がなくても動く: python -m freezing.tests.test_all"""
import numpy as np

from freezing import config as C
from freezing import kinematics as K
from freezing import metrics as M
from freezing import stats as S
from freezing import synthetic as SY


def test_dof_roundtrip():
    """点 → 6 自由度 → FK が元の手先（肩原点）を再現する（セグメント長が実測のとき）."""
    t, A, L = SY.independent_arm(seed=1)
    J = SY.points_from_dof(A, L)
    A2, L2 = K.to_dof(J, np.array([0.0, 0.0, 1.0]))
    tip = K.fk(A2, L2, SY.B_ID)
    assert np.max(np.abs(tip - J["mcp3"])) < 1e-6
    assert np.max(np.abs(A2[:, 3] - A[:, 3])) < 1e-6


def test_freeze_nothing_is_identity():
    t, A, L = SY.independent_arm(seed=2)
    v = K.freeze_values(A)
    assert np.array_equal(K.freeze(A, [], v), A)


def test_freeze_sets_constant():
    t, A, L = SY.independent_arm(seed=3)
    v = K.freeze_values(A)
    S_ = K.freeze(A, [0, 1, 2], v)
    assert np.allclose(S_[:, :3].std(0), 0)
    assert np.array_equal(S_[:, 3:], A[:, 3:])


def test_circ_mean_wrap():
    a = np.array([179.0, -179.0, 178.0, -178.0])
    m = K.circ_mean(a)
    assert abs(abs(m) - 180) < 1e-6


def test_freeze_value_branch():
    """unwrap された角度（200° 付近）でも，凍結値は同じ分枝に置かれる."""
    A = np.zeros((100, 6)) + 200.0 + np.linspace(-5, 5, 100)[:, None]
    v = K.freeze_values(A)
    assert np.allclose(v, 200.0, atol=1e-6)


def test_rem_removes_target():
    t = SY.time_axis()
    Q = M.freq_basis(t, "slow")
    x = np.sin(2 * np.pi * 5 / C.T * t) * 30 + 7
    r = x - Q @ (Q.T @ x)
    assert np.max(np.abs(r)) < 1e-8


def test_log_ratio_floor():
    assert M.log_ratio(0.0, 0.0, "HGT") == 0.0
    assert abs(M.log_ratio(2.0, 1.0, "AMP") - np.log10(2)) < 1e-12


def test_signflip():
    assert S.signflip_test(np.ones(9)) == 2 / 512
    assert S.signflip_test(np.array([1, -1.0])) == 1.0


def test_spearman_perm():
    x = np.arange(9.0)
    rho, p = S.spearman_perm(x, x)
    assert abs(rho - 1) < 1e-12 and abs(p - 2 / 362880) < 1e-12


def test_label_perm():
    x = np.array([10, 11, 12, 13, 0, 1, 2, 3, 4.0])
    d, p = S.label_perm_test(x, np.array([1, 1, 1, 1, 0, 0, 0, 0, 0], bool))
    assert d > 0 and abs(p - 1 / 126) < 1e-12   # 4 対 5 は非対称なので最も極端な配置は 1 通り


def test_holm():
    q = S.holm([0.01, 0.04, 0.03])
    assert np.allclose(q, [0.03, 0.06, 0.06])


def test_ik_constraint():
    t, A, L, target = SY.coordinated_arm(seed=1)
    tip = K.fk(A, L, SY.B_ID)
    assert np.max(np.abs(tip - target)) < 1e-3


def run():
    names = [k for k in globals() if k.startswith("test_")]
    for k in names:
        globals()[k]()
        print(f"ok  {k}")
    print(f"{len(names)} 件すべて通過")


if __name__ == "__main__":
    run()
