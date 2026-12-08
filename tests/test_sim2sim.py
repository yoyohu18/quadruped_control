"""sim2sim：Isaac Lab 训练的策略搬进 MuJoCo 时，最容易静默出错的几处。

* 默认站姿          <- 与 Isaac Lab ``UNITREE_GO2_CFG`` 的正则规则逐关节一致
* numpy 前向        <- 与 torch 参考实现逐元素一致（含观测归一化）
* 观测拼接          <- 各段位置、投影重力符号、**关节顺序**（Isaac 按关节类型分组）
* 零动作            <- PD 目标就是默认站姿，默认站姿下力矩为零
* 闭环              <- 站得住、1.0 m/s 走得动

运行::

    pytest tests/test_sim2sim.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from kinematics import ISAAC_JOINT_ORDER, PINOCCHIO_JOINT_ORDER  # noqa: E402
from locomotion.rl_policy import (  # noqa: E402
    DEFAULT_JOINT_POS,
    RLPolicyController,
    _MLPPolicy,
    standing_configuration,
)
from sim import GO2_MJCF, MujocoGo2, SimConfig, run_episode  # noqa: E402

CKPT = Path(__file__).resolve().parents[1] / "logs" / "go2_flat" / "2026-08-05_16-24-02_rsl_rl" / "model_299.pt"

pytestmark = [
    pytest.mark.skipif(not GO2_MJCF.is_file(), reason=f"找不到 {GO2_MJCF}"),
    pytest.mark.skipif(not CKPT.is_file(), reason=f"找不到策略 {CKPT}"),
]


@pytest.fixture(scope="module")
def controller():
    return RLPolicyController(CKPT)


def test_default_pose_matches_isaac_cfg():
    """按 Isaac Lab 的写法逐关节重算一遍：``.*L_hip`` 0.1、``F[L,R]_thigh`` 0.8 ……"""
    for name, value in zip(PINOCCHIO_JOINT_ORDER, DEFAULT_JOINT_POS):
        leg, joint = name[:2], name.split("_")[1]
        expected = {"hip": 0.1 if leg[1] == "L" else -0.1, "thigh": 0.8 if leg[0] == "F" else 1.0, "calf": -1.5}
        assert value == pytest.approx(expected[joint]), name


def test_numpy_forward_matches_torch():
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["actor_state_dict"]
    policy = _MLPPolicy(CKPT, eps=1e-2)
    rng = np.random.default_rng(0)
    for _ in range(10):
        x = rng.normal(size=45)
        h = (torch.tensor(x) - sd["obs_normalizer._mean"][0].double()) / (sd["obs_normalizer._std"][0].double() + 1e-2)
        for i in (0, 2, 4, 6):
            h = h @ sd[f"mlp.{i}.weight"].double().T + sd[f"mlp.{i}.bias"].double()
            if i < 6:
                h = torch.nn.functional.elu(h)
        np.testing.assert_allclose(policy(x), h.numpy(), atol=1e-10)


def test_observation_layout(controller):
    q = np.zeros(19)
    q[2], q[6], q[7:] = 0.3, 1.0, DEFAULT_JOINT_POS
    v = np.zeros(18)
    v[3:6] = [0.1, 0.2, 0.3]
    controller.reset(0.0, q)
    obs = controller.observation(q, v, np.array([0.5, -0.2, 0.4]))
    assert obs.shape == (45,)
    np.testing.assert_allclose(obs[0:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(obs[3:6], [0.0, 0.0, -1.0], atol=1e-12)  # 水平时重力朝机体 -z
    np.testing.assert_allclose(obs[6:9], [0.5, -0.2, 0.4])
    np.testing.assert_allclose(obs[9:21], 0.0, atol=1e-12)  # 默认站姿 → 相对关节角为零
    np.testing.assert_allclose(obs[21:45], 0.0)


def test_observation_uses_isaac_joint_order(controller):
    """只动 FR_calf 一个关节，它必须出现在 Isaac 顺序里 FR_calf 的位置上。"""
    q = np.zeros(19)
    q[6], q[7:] = 1.0, DEFAULT_JOINT_POS
    q[7 + PINOCCHIO_JOINT_ORDER.index("FR_calf_joint")] += 0.2
    rel = controller.observation(q, np.zeros(18), np.zeros(3))[9:21]
    k = ISAAC_JOINT_ORDER.index("FR_calf_joint")
    assert rel[k] == pytest.approx(0.2)
    assert np.count_nonzero(np.abs(rel) > 1e-12) == 1
    assert k != PINOCCHIO_JOINT_ORDER.index("FR_calf_joint")  # 两种顺序确实不同，测试才有意义


def test_pitch_shows_in_projected_gravity(controller):
    """抬头（绕 y 轴负转）时重力在机体系指向 −x（往后）—— 符号错了策略会往反方向"纠正"。

    :math:`g_b = R^T [0, 0, -1]^T = [\\sin\\theta, 0, -\\cos\\theta]`。
    """
    th = -0.2
    q = np.zeros(19)
    q[3:7] = [0.0, np.sin(th / 2), 0.0, np.cos(th / 2)]
    q[7:] = DEFAULT_JOINT_POS
    g = controller.observation(q, np.zeros(18), np.zeros(3))[3:6]
    np.testing.assert_allclose(g, [np.sin(th), 0.0, -np.cos(th)], atol=1e-12)
    assert g[0] < 0


def test_zero_torque_at_default_pose():
    """reset 后（上一步动作为零）、在默认站姿静止时，还没跑策略的那一拍 PD 力矩为零。"""
    ctrl = RLPolicyController(CKPT)
    ctrl._next_policy_t = np.inf  # 不触发策略，只看 PD
    q = np.zeros(19)
    q[6], q[7:] = 1.0, DEFAULT_JOINT_POS
    out = ctrl.step(0.0, q, np.zeros(18))
    np.testing.assert_allclose(out.torque, 0.0, atol=1e-12)


def test_closed_loop_stands_and_walks():
    sim = MujocoGo2(SimConfig())
    q0 = standing_configuration(sim)
    log = run_episode(sim, RLPolicyController(CKPT), q0, 4.0, lambda t: np.array([1.0 if t >= 0.5 else 0.0, 0, 0]))
    assert not log.fell
    w = log.window(2.0, 4.0)
    assert log.body_velocity()[w, 0].mean() == pytest.approx(1.0, abs=0.1)
