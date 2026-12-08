"""把 Isaac Lab 里训练的 PPO 策略搬进 MuJoCo（sim2sim）。

策略在 Isaac Lab（PhysX）里训练，这里让它在**另一个物理引擎**里、用和
MPC + WBC **完全相同的评估流程**跑。接口与 :class:`LocomotionController`
一致，所以 :func:`sim.run_episode`、评估脚本、录像脚本都不用改。

要对齐的只有四件事，任何一件错了都是"站不起来 / 原地抽搐"：

=================  ==============================================================
项                 Isaac Lab 训练时的约定（见 ``isaac/go2_env_cfg.py``）
=================  ==============================================================
关节顺序           **按关节类型分组**：4 个 hip、4 个 thigh、4 个 calf
观测（45 维）      ω_body 3 · 投影重力 3 · 指令 3 · q−q_default 12 · q̇ 12 · 上一步 a 12
动作               ``q_des = q_default + 0.25·a``，策略 50 Hz
执行器             PD：Kp = 25、Kd = 0.5；DC 电机饱和 23.5 N·m、转速上限 30 rad/s
=================  ==============================================================

观测归一化的均值方差存在 checkpoint 里（rsl-rl ``EmpiricalNormalization``，
``(x − μ) / (σ + 0.01)``），部署时必须用训练结束时的那一份，**不能再更新**。

推理用 numpy 手写：一次前向是 4 个矩阵乘，几十微秒，不需要 torch。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from kinematics import LEGS, isaac_to_pinocchio, pinocchio_to_isaac

from .controller import ControlOutput

__all__ = ["RLPolicyConfig", "RLPolicyController", "standing_configuration"]

#: Isaac Lab ``UNITREE_GO2_CFG`` 的默认关节角，按 **Pinocchio 顺序**（逐腿 hip/thigh/calf）。
DEFAULT_JOINT_POS = np.array(
    [
        0.1, 0.8, -1.5,  # FL
        -0.1, 0.8, -1.5,  # FR
        0.1, 1.0, -1.5,  # RL
        -0.1, 1.0, -1.5,  # RR
    ]
)


@dataclass
class RLPolicyConfig:
    """与训练环境逐项对应的部署参数。改任何一项都等于换了一个环境。"""

    action_scale: float = 0.25
    policy_dt: float = 0.02  # decimation 4 × 5 ms
    kp: float = 25.0
    kd: float = 0.5
    saturation_effort: float = 23.5
    velocity_limit: float = 30.0
    clip_actions: float = 100.0
    obs_eps: float = 1e-2  # rsl-rl EmpiricalNormalization 的 eps


class _MLPPolicy:
    """rsl-rl ``MLPModel`` 的 actor 部分：归一化 + ELU MLP，输出动作均值。"""

    def __init__(self, checkpoint: str | Path, eps: float) -> None:
        import torch  # 只在加载时需要

        sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.mean = sd["obs_normalizer._mean"].numpy()[0].astype(np.float64)
        self.std = sd["obs_normalizer._std"].numpy()[0].astype(np.float64)
        self.eps = eps
        idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        self.layers = [(sd[f"mlp.{i}.weight"].numpy().astype(np.float64), sd[f"mlp.{i}.bias"].numpy().astype(np.float64))
                       for i in idx]
        self.num_obs = self.layers[0][0].shape[1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (obs - self.mean) / (self.std + self.eps)
        for k, (W, b) in enumerate(self.layers):
            x = W @ x + b
            if k < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(x))  # ELU
        return x


class RLPolicyController:
    """50 Hz 策略 + 每个物理步一次 PD，接口同 :class:`LocomotionController`。

    Args:
        checkpoint: rsl-rl 保存的 ``model_*.pt``（平地版，45 维观测）。
    """

    def __init__(self, checkpoint: str | Path, config: RLPolicyConfig | None = None) -> None:
        self.cfg = config or RLPolicyConfig()
        self.policy = _MLPPolicy(checkpoint, self.cfg.obs_eps)
        if self.policy.num_obs != 45:
            raise ValueError(f"只支持平地策略（45 维观测），这个 checkpoint 是 {self.policy.num_obs} 维")
        self._default_isaac = pinocchio_to_isaac(DEFAULT_JOINT_POS)
        self.reset(0.0, None)

    def reset(self, t: float, q: np.ndarray | None) -> None:
        self._action = np.zeros(12)  # Isaac 顺序，原始动作
        self._q_des = DEFAULT_JOINT_POS.copy()  # Pinocchio 顺序
        self._next_policy_t = t

    def observation(self, q: np.ndarray, v: np.ndarray, command: np.ndarray) -> np.ndarray:
        x, y, z, w = q[3:7]
        # 投影重力 = R^T · [0, 0, -1]，即 R 第三行取负
        gravity_b = -np.array([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)])
        return np.concatenate([
            v[3:6],  # Pinocchio 的 v[3:6] 已是机体系角速度
            gravity_b,
            command,
            pinocchio_to_isaac(q[7:]) - self._default_isaac,
            pinocchio_to_isaac(v[6:]),
            self._action,
        ])

    def step(
        self,
        t: float,
        q: np.ndarray,
        v: np.ndarray,
        velocity_command: np.ndarray = np.zeros(2),
        yaw_rate_command: float = 0.0,
        dt: float = 0.001,
    ) -> ControlOutput:
        cfg = self.cfg
        ran = t + 1e-9 >= self._next_policy_t
        t_inf = 0.0
        if ran:
            cmd = np.array([velocity_command[0], velocity_command[1], yaw_rate_command])
            t0 = time.perf_counter()
            a = np.clip(self.policy(self.observation(q, v, cmd)), -cfg.clip_actions, cfg.clip_actions)
            t_inf = time.perf_counter() - t0
            self._action = a
            self._q_des = DEFAULT_JOINT_POS + cfg.action_scale * isaac_to_pinocchio(a)
            self._next_policy_t += cfg.policy_dt

        qj, dqj = q[7:], v[6:]
        tau = cfg.kp * (self._q_des - qj) - cfg.kd * dqj
        # Isaac Lab 的 DCMotor：转速越高，同方向可用力矩越小（反电动势）
        tau_max = np.clip(cfg.saturation_effort * (1.0 - dqj / cfg.velocity_limit), 0.0, cfg.saturation_effort)
        tau_min = np.clip(cfg.saturation_effort * (-1.0 - dqj / cfg.velocity_limit), -cfg.saturation_effort, 0.0)
        tau = np.clip(tau, tau_min, tau_max)

        return ControlOutput(
            torque=tau, stance=(), mpc_forces=np.zeros((4, 3)), wbc_forces={}, mpc_solved=True,
            mpc_ran=ran, mpc_time=t_inf, wbc_time=0.0, wbc_success=True, foot_targets={},
        )


def standing_configuration(sim) -> np.ndarray:
    """Isaac 默认站姿、四脚刚好着地的初始位形（Pinocchio 约定）。"""
    q = np.zeros(19)
    q[2], q[6], q[7:] = 0.5, 1.0, DEFAULT_JOINT_POS
    sim.reset(q)
    foot_z = min(sim.data.geom_xpos[mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, leg)][2] for leg in LEGS)
    q[2] -= foot_z - sim.foot_radius
    return q
