"""sim2sim：Isaac Lab 训练的 PPO 策略在 MuJoCo 里跑，和 MPC + WBC 同场对比。

M9/M10 的 RL 数字来自 Isaac Lab，M11 的 MPC + WBC 数字来自 MuJoCo —— 仿真器、
指令分布、推扰定义全都不同，只能粗比。这里把策略搬进 MuJoCo，**复用
``eval_mujoco.py`` 的同一套试验函数与协议**：

1. **速度跟踪**：指令 0 → 2.0 m/s 扫描，报稳态均速、RMS、运输成本、峰值力矩。
   另跑一组关掉 MJCF 关节摩擦 / 阻尼的消融 —— Isaac 训练时没有这两项，
   它就是一个具体的 sim2sim 差距。
2. **抗推**：0.5 m/s 行走中施加 0.1 s 水平推力，4 个时刻取最差。
3. **实时性**：策略一次前向、每个控制周期的墙钟时间。

最后读 ``logs/m11_mujoco_eval.json``，把两种控制器的结果并排打印
（MPC + WBC 取同一模型参数 ``mjcf`` 的那一组）。

用法::

    conda activate env_isaaclab_recovered
    python scripts/eval_sim2sim.py            # 约 1 分钟（24 核）
    python scripts/eval_sim2sim.py --checkpoint logs/go2_flat/<时间戳>/model_299.pt
"""

from __future__ import annotations

import os

# 单线程 BLAS，必须在 import numpy 之前设。小矩阵上多线程 BLAS 的线程调度
# 会带来毫秒级尖峰：策略前向 p99 从 0.014 ms 涨到 2 ms，MPC 求解 p99 从
# 3.1 ms 涨到 15 ms。两种控制器都在同一设置下计时。
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_mujoco import speed_trial as mpc_speed_trial  # noqa: E402
from locomotion.rl_policy import RLPolicyController, standing_configuration  # noqa: E402
from sim import MujocoGo2, Push, SimConfig, run_episode  # noqa: E402

RAMP = 0.5
SETTLE = 2.0
DEFAULT_CKPT = ROOT / "logs" / "go2_flat" / "2026-08-05_16-24-02_rsl_rl" / "model_299.pt"


def command(vx):
    return lambda t: np.array([vx if t >= RAMP else 0.0, 0.0, 0.0])


def speed_trial(args, checkpoint):
    vx, joint_friction, duration = args
    sim = MujocoGo2(SimConfig(joint_friction=joint_friction))
    log = run_episode(sim, RLPolicyController(checkpoint), standing_configuration(sim), duration, command(vx))
    if log.fell:
        return dict(vx=vx, joint_friction=joint_friction, fell=True, fall_time=log.fall_time)
    w = log.window(SETTLE, duration)
    vb = log.body_velocity()[w]
    return dict(
        vx=vx, joint_friction=joint_friction, fell=False,
        mean_vx=float(vb[:, 0].mean()), mean_vy=float(vb[:, 1].mean()),
        rms=log.velocity_rms(SETTLE, duration),
        cot=log.cost_of_transport(SETTLE, duration) if vx > 0 else None,
        peak_torque=float(np.abs(log.torque[w]).max()),
        height_std=float(log.base_pos[w, 2].std()),
        stepping=bool((log.contact_force_true[w, :, 2] < 1.0).any()),
        # 去掉第一次前向（numpy 冷启动）；其余每拍只有 PD，最坏一拍就是跑策略的那一拍
        policy_ms=(log.mpc_time[1:] * 1e3).tolist(), loop_ms=(log.loop_time * 1e3).tolist(),
    )


def push_trial(args, checkpoint):
    direction, impulse, phase_offset = args
    duration = 0.1
    force = impulse / duration * (np.array([0, 1.0, 0]) if direction == "lateral" else np.array([1.0, 0, 0]))
    sim = MujocoGo2(SimConfig())
    log = run_episode(sim, RLPolicyController(checkpoint), standing_configuration(sim),
                      SETTLE + phase_offset + 2.5, command(0.5), [Push(SETTLE + phase_offset, duration, force)])
    return dict(direction=direction, impulse=impulse, phase=phase_offset, fell=log.fell)


def push_summary(push, impulses):
    """"从最小冲量起、所有时刻都存活"的上界，与 eval_mujoco.py 同一定义。"""
    out = {}
    for d in ("lateral", "forward"):
        best = 0
        for J in impulses:
            if all(not r["fell"] for r in push if r["direction"] == d and r["impulse"] == J):
                best = J
            else:
                break
        out[d] = best
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=ROOT / "logs" / "sim2sim_eval.json")
    ap.add_argument("--baseline", type=Path, default=ROOT / "logs" / "m11_mujoco_eval.json")
    args = ap.parse_args()

    speeds = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    impulses = [5, 10, 15, 20, 25, 30, 35, 40, 45]
    phases = [0.0, 0.1, 0.2, 0.3]
    duration = 6.0

    jobs_speed = [(v, jf, duration) for jf in (True, False) for v in speeds]
    jobs_push = [(d, J, p) for d in ("lateral", "forward") for J in impulses for p in phases]
    with ProcessPoolExecutor() as ex:
        speed = list(ex.map(partial(speed_trial, checkpoint=args.checkpoint), jobs_speed))
        push = list(ex.map(partial(push_trial, checkpoint=args.checkpoint), jobs_push))

    print(f"\n策略：{args.checkpoint}")
    print("\n== 1. 速度跟踪（稳态窗口 %.1f–%.1f s）" % (SETTLE, duration))
    print(f"{'关节摩擦':8s} {'指令':>5s} {'均速':>6s} {'RMS':>6s} {'CoT':>6s} {'峰值力矩':>8s}  迈步")
    for r in speed:
        tag = "有" if r["joint_friction"] else "无"
        if r["fell"]:
            print(f"{tag:8s} {r['vx']:5.2f}  摔倒 @ {r['fall_time']:.2f}s")
            continue
        cot = f"{r['cot']:.3f}" if r["cot"] is not None else "  —"
        print(f"{tag:8s} {r['vx']:5.2f} {r['mean_vx']:6.3f} {r['rms']:6.3f} {cot:>6s} {r['peak_torque']:8.1f}  "
              f"{'是' if r['stepping'] else '否'}")

    summary = push_summary(push, impulses)
    print("\n== 2. 抗推（0.5 m/s 指令，0.1 s 推力；所有时刻都存活才算）")
    for d, J in summary.items():
        per_phase = {p: [r["impulse"] for r in push if r["direction"] == d and r["phase"] == p and not r["fell"]]
                     for p in phases}
        print(f"{d:8s} 最差时刻下最大可恢复冲量 {J} N·s；各时刻存活冲量 {per_phase}")

    # 计时单进程跑，理由同 eval_mujoco.py；MPC + WBC 在同一进程、同一 BLAS 设置下重测
    timed = [speed_trial((v, True, duration), args.checkpoint) for v in (0.5, 1.0)]
    timed_mpc = [mpc_speed_trial((v, "urdf", duration)) for v in (0.5, 1.0)]

    def stats(rs, key):
        x = np.concatenate([r[key] for r in rs])
        return dict(median=float(np.median(x)), p99=float(np.percentile(x, 99)))

    timing = {
        "rl_policy": stats(timed, "policy_ms"), "rl_loop": stats(timed, "loop_ms"),
        "mpc": stats(timed_mpc, "mpc_ms"), "wbc": stats(timed_mpc, "wbc_ms"), "mpc_wbc_loop": stats(timed_mpc, "loop_ms"),
    }
    print("\n== 3. 实时性（ms，单进程，单线程 BLAS）")
    for k, s in timing.items():
        print(f"{k:13s} 中位 {s['median']:.3f}  p99 {s['p99']:.3f}")

    if args.baseline.is_file():
        base = json.loads(args.baseline.read_text())
        mpc = {r["vx"]: r for r in base["speed"] if r["inertia"] == "mjcf"}
        rl = {r["vx"]: r for r in speed if r["joint_friction"]}

        def cell(r, key):
            if r is None:
                return "—"
            if r["fell"]:
                return "摔倒"
            return "—" if r.get(key) is None else f"{r[key]:.3f}"

        print("\n== 4. 同一 MuJoCo、同一协议：MPC + WBC vs RL（官方 MJCF，含关节摩擦）")
        print(f"{'指令':>5s} | {'均速 MPC':>9s} {'均速 RL':>8s} | {'RMS MPC':>8s} {'RMS RL':>7s} | {'CoT MPC':>8s} {'CoT RL':>7s}")
        for v in speeds:
            a, b = mpc.get(v), rl.get(v)
            print(f"{v:5.2f} | {cell(a, 'mean_vx'):>9s} {cell(b, 'mean_vx'):>8s} | {cell(a, 'rms'):>8s} "
                  f"{cell(b, 'rms'):>7s} | {cell(a, 'cot'):>8s} {cell(b, 'cot'):>7s}")
        bp = base["push_summary"]
        print(f"抗推（N·s）  侧向 MPC {bp['lateral']} / RL {summary['lateral']}    "
              f"前向 MPC {bp['forward']} / RL {summary['forward']}")
        print(f"求解 p99（ms）  MPC {timing['mpc']['p99']:.2f} + WBC {timing['wbc']['p99']:.3f} / "
              f"RL 策略前向 {timing['rl_policy']['p99']:.3f}")

    for r in speed:
        r.pop("policy_ms", None)
        r.pop("loop_ms", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(checkpoint=str(args.checkpoint), speed=speed, push=push,
                                        push_summary=summary, timing=timing), ensure_ascii=False))
    print(f"\n结果已写入 {args.out}")


if __name__ == "__main__":
    main()
