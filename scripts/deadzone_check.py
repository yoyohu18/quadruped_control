"""低速死区是策略本身的问题，还是 sim2sim 带来的？两个仿真器跑同一组指令。

在 MuJoCo 里观察到：PPO 策略在 0.25 m/s 不迈步；0.5 m/s 阶跃时只走到 0.30，
缓慢斜坡升到 0.5 时干脆站着不动（迟滞）。如果在**训练它的 Isaac Lab 里**
同样的指令也是这样，那就是策略（奖励设计）的问题，不是迁移的问题。

两边用同一组条件（:data:`CONDITIONS`），关掉所有随机化（Isaac 侧的摩擦 /
质量随机化、初始状态随机化、推扰；``--randomize`` 可以打开前两项看看）：

* ``step_v``：0.5 s 时指令从 0 阶跃到 v；
* ``ramp_v``：1.0–1.8 s 指令从 0 线性升到 v（与 ``record_mujoco_demo.py`` 的剧本一致）。

指标：稳态窗口内的平均前向速度、"在迈步"的时间占比（至少一只脚腾空）。

用法::

    conda activate go2_isaac_ros2
    python scripts/deadzone_check.py --sim isaac --headless     # 约 1 分钟，大部分是 Isaac 启动
    conda activate env_isaaclab_recovered
    python scripts/deadzone_check.py --sim mujoco                # 并排打印两边结果
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_CKPT = ROOT / "logs" / "go2_flat" / "2026-08-05_16-24-02_rsl_rl" / "model_299.pt"
DURATION = 6.0
WINDOW = (2.5, 6.0)
POLICY_DT = 0.02


def _step(v):
    return lambda t: v if t >= 0.5 else 0.0


def _ramp(v):
    return lambda t: v * float(np.clip((t - 1.0) / 0.8, 0.0, 1.0))


CONDITIONS = {f"step_{v:.2f}": _step(v) for v in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0)}
CONDITIONS |= {f"ramp_{v:.2f}": _ramp(v) for v in (0.5, 0.75, 1.0)}


def summarize(t, vx, stepping, fell) -> dict:
    w = (t >= WINDOW[0]) & (t < WINDOW[1])
    return dict(mean_vx=float(np.mean(vx[w])), stepping=float(np.mean(stepping[w])), fell=bool(fell))


# -- MuJoCo -----------------------------------------------------------------------


def run_mujoco(checkpoint: Path) -> dict:
    from locomotion.rl_policy import RLPolicyController, standing_configuration
    from sim import MujocoGo2, SimConfig, run_episode

    out = {}
    for name, fn in CONDITIONS.items():
        sim = MujocoGo2(SimConfig())
        log = run_episode(sim, RLPolicyController(checkpoint), standing_configuration(sim), DURATION,
                          lambda t, fn=fn: np.array([fn(t), 0.0, 0.0]))
        stepping = (log.contact_force_true[:, :, 2] < 1.0).any(axis=1)
        out[name] = summarize(log.t, log.body_velocity()[:, 0], stepping, log.fell)
    return out


# -- Isaac Lab --------------------------------------------------------------------


def run_isaac(args, app) -> dict:
    import gymnasium as gym
    import torch

    import isaac  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    task = "Go2-Velocity-Flat-Play-v0"
    names = list(CONDITIONS)
    num_envs = len(names) * args.reps
    env_cfg = parse_env_cfg(task, device=args.device, num_envs=num_envs)

    # 指令完全由本脚本写死：不重采样、不走航向控制、没有"站立环境"
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.heading_command = False
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.resampling_time_range = (1.0e6, 1.0e6)
    cmd_cfg.ranges.lin_vel_x = cmd_cfg.ranges.lin_vel_y = cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
    cmd_cfg.debug_vis = False
    # 初始状态：默认站姿、零速度、零偏航
    env_cfg.events.reset_base.params["pose_range"] = {}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    if not args.randomize:
        env_cfg.events.physics_material = None
        env_cfg.events.add_base_mass = None

    from importlib.metadata import version

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = handle_deprecated_rsl_rl_cfg(gym.spec(task).kwargs["rsl_rl_cfg_entry_point"](), version("rsl-rl-lib"))
    env = gym.make(task, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    u = env.unwrapped
    robot = u.scene["robot"]
    contact = u.scene.sensors["contact_forces"]
    foot_ids, _ = contact.find_bodies(".*_foot")
    cmd_term = u.command_manager.get_term("base_velocity")
    fns = [CONDITIONS[n] for n in names for _ in range(args.reps)]

    n = int(round(DURATION / POLICY_DT))
    t = np.arange(n) * POLICY_DT
    vx = np.zeros((n, num_envs))
    stepping = np.zeros((n, num_envs), dtype=bool)
    fell = np.zeros(num_envs, dtype=bool)
    with torch.inference_mode():
        obs, _ = env.reset()
        for k in range(n):
            cmd_term.vel_command_b[:, 0] = torch.tensor([f(t[k]) for f in fns], device=u.device)
            cmd_term.vel_command_b[:, 1:] = 0.0
            obs, _, terminated, _, _ = env.step(policy(obs))
            fell |= terminated.cpu().numpy()
            vx[k] = robot.data.root_lin_vel_b[:, 0].cpu().numpy()
            f = contact.data.net_forces_w[:, foot_ids, :].norm(dim=-1)
            stepping[k] = (f < 1.0).any(dim=1).cpu().numpy()
    env.close()

    out = {}
    for i, name in enumerate(names):
        cols = slice(i * args.reps, (i + 1) * args.reps)
        per = [summarize(t, vx[:, j], stepping[:, j], fell[j]) for j in range(cols.start, cols.stop)]
        out[name] = dict(
            mean_vx=float(np.mean([p["mean_vx"] for p in per])),
            mean_vx_min=float(min(p["mean_vx"] for p in per)),
            mean_vx_max=float(max(p["mean_vx"] for p in per)),
            stepping=float(np.mean([p["stepping"] for p in per])),
            fell=any(p["fell"] for p in per),
        )
    return out


# -- 主流程 ---------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", choices=["isaac", "mujoco"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--reps", type=int, default=4, help="Isaac 侧每个条件的并行环境数")
    ap.add_argument("--randomize", action="store_true", help="Isaac 侧保留摩擦 / 质量随机化")
    if "--sim" in sys.argv and sys.argv[sys.argv.index("--sim") + 1] == "isaac":
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()

    app = None
    if args.sim == "isaac":
        from isaaclab.app import AppLauncher

        app = AppLauncher(args).app

    tag = "isaac_rand" if (args.sim == "isaac" and args.randomize) else args.sim
    out_path = ROOT / "logs" / f"deadzone_{tag}.json"
    res = run_isaac(args, app) if args.sim == "isaac" else run_mujoco(args.checkpoint)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))

    others = {k: json.loads((ROOT / "logs" / f"deadzone_{k}.json").read_text())
              for k in ("isaac", "isaac_rand", "mujoco") if (ROOT / "logs" / f"deadzone_{k}.json").is_file()}
    print(f"\n稳态窗口 {WINDOW[0]}–{WINDOW[1]} s：平均前向速度 m/s（迈步时间占比）")
    print(f"{'条件':12s}" + "".join(f"{k:>22s}" for k in others))
    for name in CONDITIONS:
        row = ""
        for r in others.values():
            c = r.get(name)
            row += f"{'—':>22s}" if c is None else f"{c['mean_vx']:>10.3f} ({c['stepping'] * 100:3.0f}%){' 摔' if c['fell'] else '':>4s}"
        print(f"{name:12s}{row}")
    print(f"\n结果已写入 {out_path}")
    if app is not None:
        app.close()  # Kit 的 close 会直接结束进程，必须放在最后


if __name__ == "__main__":
    main()
