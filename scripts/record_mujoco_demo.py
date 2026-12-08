"""录演示视频：MPC + WBC、RL 策略，或两者左右分屏，在 MuJoCo 里走同一套"剧本"。

先按 1 kHz 跑完整段闭环（与 ``eval_mujoco.py`` / ``eval_sim2sim.py`` 同一个
``run_episode``），再把记录下来的轨迹逐帧离屏渲染成 mp4。物理和渲染分开，
所以渲染帧率、分辨率怎么改都不影响控制结果。

画面里叠加的东西：

* 每只触地脚上的**地面反力箭头**（MuJoCo 真值）—— 对 MPC + WBC 来说就是
  MPC 规划、WBC 落实的那个量；
* 推扰期间躯干上的**红色推力箭头**；
* 左上角 HUD：当前阶段、指令速度 vs 实际速度、四条腿是否触地（真值，
  两种控制器同一口径 —— RL 没有步态调度器）；
* 底部速度曲线：指令（虚线）与实测（实线）。

用法::

    conda activate env_isaaclab_recovered
    python scripts/record_mujoco_demo.py                         # MPC + WBC
    python scripts/record_mujoco_demo.py --controller rl         # RL 策略（sim2sim）
    python scripts/record_mujoco_demo.py --controller both       # 左右分屏对比
    python scripts/record_mujoco_demo.py --out demo.mp4 --fps 60

渲染走 EGL，不需要显示器。Isaac Lab 的 RTX 渲染器在这台机器上会段错误
（见 ``play_rl.py``），所以演示视频用 MuJoCo 录。
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # 必须在 import mujoco 之前

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sim.mujoco_go2 as mujoco_go2  # noqa: E402
from dynamics import NOMINAL_BASE_HEIGHT, load_go2_dynamics, nominal_configuration  # noqa: E402
from kinematics import LEGS  # noqa: E402
from locomotion import LocomotionController  # noqa: E402
from locomotion.rl_policy import RLPolicyController, standing_configuration  # noqa: E402
from sim import EpisodeLog, MujocoGo2, Push, SimConfig, run_episode  # noqa: E402

FOOT_RADIUS = 0.022
FORCE_SCALE = 1.0 / 180.0  # 箭头长度 m / N
LEG_LABEL = {"FL": "左前", "FR": "右前", "RL": "左后", "RR": "右后"}
DEFAULT_CKPT = ROOT / "logs" / "go2_flat" / "2026-08-05_16-24-02_rsl_rl" / "model_299.pt"
TITLE = {"mpc": "Go2 · 凸 MPC + WBC", "rl": "Go2 · PPO 策略（sim2sim）"}
DEFAULT_OUT = {"mpc": "m11_mujoco_demo.mp4", "rl": "sim2sim_rl_demo.mp4", "both": "mpc_vs_rl.mp4"}

# -- 剧本 -------------------------------------------------------------------------
# (起始时刻, [vx, vy, yaw_rate], 阶段说明)。相邻两段之间线性过渡 RAMP 秒。
SCRIPT = [
    (0.0, [0.0, 0.0, 0.0], "原地站立"),
    (1.0, [0.5, 0.0, 0.0], "小跑 0.5 m/s"),
    (4.0, [1.0, 0.0, 0.0], "加速到 1.0 m/s"),
    (5.5, [1.0, 0.0, 0.0], "侧向推扰 10 N·s"),
    (7.5, [0.6, 0.0, 0.6], "边走边转 0.6 rad/s"),
    (10.5, [0.0, 0.0, 0.0], "减速停止"),
]
RAMP = 0.8
DURATION = 12.5
PUSH = Push(t_start=5.6, duration=0.1, force=np.array([0.0, 100.0, 0.0]))  # 10 N·s，MPC 最差相位极限是 15


def command(t: float) -> np.ndarray:
    cmd = np.asarray(SCRIPT[0][1], float)
    for t0, c, _ in SCRIPT[1:]:
        a = np.clip((t - t0) / RAMP, 0.0, 1.0)
        cmd = cmd + a * (np.asarray(c, float) - cmd)
    return cmd


def stage(t: float) -> str:
    return [s for t0, _, s in SCRIPT if t >= t0][-1]


def simulate(kind: str, checkpoint: Path) -> EpisodeLog:
    sim = MujocoGo2(SimConfig())
    if kind == "mpc":
        rbd = load_go2_dynamics()
        q0 = nominal_configuration(rbd)
        q0[2] = NOMINAL_BASE_HEIGHT + FOOT_RADIUS
        controller = LocomotionController(rbd)
    else:
        q0 = standing_configuration(sim)
        controller = RLPolicyController(checkpoint)
    return run_episode(sim, controller, q0, DURATION, command, [PUSH])


# -- 渲染用模型：只换地面外观，物理参数与闭环用的完全一样 --------------------------

_RENDER_FLOOR = """
  <asset>
    <texture name="demo_sky" type="skybox" builtin="gradient" rgb1="0.72 0.80 0.90" rgb2="0.30 0.36 0.45"
             width="512" height="3072"/>
    <texture name="demo_grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.86" rgb2="0.62 0.65 0.69"
             width="512" height="512" mark="edge" markrgb="0.45 0.48 0.52"/>
    <material name="demo_grid" texture="demo_grid" texrepeat="2 2" texuniform="true" reflectance="0.02"/>
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" directional="true" diffuse="0.7 0.7 0.7"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="demo_grid" friction="{mu} 0.02 0.01"/>
  </worldbody>
"""


def render_sim() -> MujocoGo2:
    saved = mujoco_go2._FLOOR
    mujoco_go2._FLOOR = _RENDER_FLOOR
    try:
        return MujocoGo2(SimConfig())
    finally:
        mujoco_go2._FLOOR = saved


def add_arrow(scene: mujoco.MjvScene, p0: np.ndarray, p1: np.ndarray, rgba, width: float = 0.012) -> None:
    if scene.ngeom >= scene.maxgeom or np.linalg.norm(p1 - p0) < 1e-3:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, p0, p1)
    scene.ngeom += 1


# -- HUD ------------------------------------------------------------------------


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path, idx in [
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 2),
        ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size, index=idx)
    return ImageFont.load_default()


class Hud:
    def __init__(self, w: int, h: int, title: str, log: EpisodeLog) -> None:
        self.w, self.h, self.title = w, h, title
        n_avg = 200  # 0.2 s 滑动平均，滤掉步频起伏，只用于 HUD 显示
        vx = log.body_velocity()[:, 0]
        self.t, self.cmd_vx = log.t, log.command[:, 0]
        self.vx = np.convolve(vx, np.ones(n_avg) / n_avg, mode="full")[: len(vx)]
        self.fall_time = log.fall_time
        s = h / 720
        self.s = s
        self.f_title = load_font(int(26 * s))
        self.f_body = load_font(int(20 * s))
        self.f_small = load_font(int(15 * s))

    def draw(self, frame: np.ndarray, k: int, t: float, contact: np.ndarray, pushing: bool) -> np.ndarray:
        s = self.s
        img = Image.fromarray(frame).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)

        # 左上信息面板
        x0, y0 = int(20 * s), int(20 * s)
        d.rounded_rectangle([x0, y0, x0 + int(420 * s), y0 + int(218 * s)], int(12 * s), fill=(18, 22, 28, 190))
        y = y0 + int(12 * s)
        d.text((x0 + int(16 * s), y), self.title, font=self.f_title, fill=(255, 255, 255))
        y += int(38 * s)
        d.text((x0 + int(16 * s), y), f"MuJoCo 物理仿真   t = {t:5.2f} s", font=self.f_small, fill=(170, 180, 190))
        y += int(28 * s)
        fallen = self.fall_time is not None and t >= self.fall_time
        label = f"已摔倒（t = {self.fall_time:.2f} s）" if fallen else f"阶段：{stage(t)}"
        d.text((x0 + int(16 * s), y), label, font=self.f_body,
               fill=(255, 120, 110) if (pushing or fallen) else (120, 210, 255))
        y += int(32 * s)
        d.text((x0 + int(16 * s), y), f"指令 vx {self.cmd_vx[k]:5.2f} m/s    实际 vx {self.vx[k]:5.2f} m/s",
               font=self.f_body, fill=(235, 235, 235))
        y += int(38 * s)
        bw, gap = int(88 * s), int(10 * s)
        for i, leg in enumerate(LEGS):
            bx = x0 + int(16 * s) + i * (bw + gap)
            on = bool(contact[i])
            d.rounded_rectangle([bx, y, bx + bw, y + int(34 * s)], int(6 * s),
                                fill=(70, 190, 120, 230) if on else (70, 76, 86, 230))
            d.text((bx + bw // 2, y + int(17 * s)), f"{LEG_LABEL[leg]} {'触地' if on else '腾空'}",
                   font=self.f_small, fill=(255, 255, 255), anchor="mm")

        # 底部速度曲线：最近 6 s
        cw, ch = min(int(520 * s), self.w - int(40 * s)), int(150 * s)
        cx0, cy0 = self.w - cw - int(20 * s), self.h - ch - int(20 * s)
        d.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], int(12 * s), fill=(18, 22, 28, 190))
        d.text((cx0 + int(14 * s), cy0 + int(8 * s)), "前向速度  ── 实测   - - 指令", font=self.f_small,
               fill=(200, 205, 210))
        px0, px1 = cx0 + int(40 * s), cx0 + cw - int(14 * s)
        py0, py1 = cy0 + int(34 * s), cy0 + ch - int(14 * s)
        vmax = 1.3

        def to_px(tt, v):
            return (px0 + (tt - (t - 6.0)) / 6.0 * (px1 - px0), py1 - (v / vmax) * (py1 - py0))

        for v in (0.0, 0.5, 1.0):
            _, yy = to_px(t, v)
            d.line([px0, yy, px1, yy], fill=(80, 86, 96), width=1)
            d.text((px0 - int(6 * s), yy), f"{v:.1f}", font=self.f_small, fill=(150, 156, 166), anchor="rm")
        w = (self.t > t - 6.0) & (self.t <= t)
        idx = np.where(w)[0][::5]
        if len(idx) > 1:
            pts_c = [to_px(self.t[j], self.cmd_vx[j]) for j in idx]
            for a in range(0, len(pts_c) - 1, 16):  # 每段 80 ms 实、80 ms 空
                d.line(pts_c[a : a + 9], fill=(255, 200, 90), width=max(2, int(2 * s)))
            d.line([to_px(self.t[j], np.clip(self.vx[j], -0.1, vmax)) for j in idx], fill=(120, 210, 255),
                   width=max(2, int(3 * s)))

        return np.asarray(Image.alpha_composite(img, over).convert("RGB"))


class Panel:
    """一路控制器的画面：自己的镜头跟随状态和 HUD，共用渲染器。"""

    def __init__(self, kind: str, log: EpisodeLog, w: int, h: int) -> None:
        self.log = log
        self.hud = Hud(w, h, TITLE[kind], log)
        self.lookat = log.q[0, :3].copy()

    def render(self, rs: MujocoGo2, renderer: mujoco.Renderer, cam: mujoco.MjvCamera, opt: mujoco.MjvOption,
               foot_geom: list[int], t: float) -> np.ndarray:
        log = self.log
        k = min(int(round(t / rs.cfg.dt)), len(log.t) - 1)  # 摔倒后定格在最后一帧
        rs.set_state(log.q[k], log.v[k])
        mujoco.mj_forward(rs.model, rs.data)
        self.lookat += 0.08 * (log.q[k, :3] - self.lookat)  # 镜头低通跟随，避免跟着步态抖
        cam.lookat[:] = [self.lookat[0], self.lookat[1], 0.25]
        renderer.update_scene(rs.data, cam, opt)

        contact = log.contact_force_true[k, :, 2] > 5.0
        for i, g in enumerate(foot_geom):
            if contact[i]:
                p = rs.data.geom_xpos[g] - np.array([0, 0, FOOT_RADIUS])
                add_arrow(renderer.scene, p, p + log.contact_force_true[k, i] * FORCE_SCALE, (0.1, 0.9, 0.4, 0.95),
                          width=0.02)
        pushing = PUSH.t_start - 0.15 <= t < PUSH.t_start + PUSH.duration + 0.25
        if pushing:
            c = rs.data.xpos[1]
            add_arrow(renderer.scene, c - np.array([0, 0.55, 0]), c - np.array([0, 0.12, 0]),
                      (0.95, 0.25, 0.2, 1.0), width=0.025)
        return self.hud.draw(renderer.render(), k, t, contact, pushing)


# -- 主流程 ---------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--controller", choices=["mpc", "rl", "both"], default="mpc")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT, help="RL 策略（rsl-rl 平地 checkpoint）")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--width", type=int, default=None, help="整幅画面宽度；默认单路 1280、分屏 1920")
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    kinds = ["mpc", "rl"] if args.controller == "both" else [args.controller]
    width = args.width or (1920 if len(kinds) == 2 else 1280)
    out = args.out or ROOT / "logs" / "demo" / DEFAULT_OUT[args.controller]
    sep = 4  # 分屏中间的分隔线宽度
    pw = (width - sep * (len(kinds) - 1)) // len(kinds)

    # 1. 闭环
    logs = {}
    for kind in kinds:
        print(f"[1/2] {TITLE[kind]}：闭环仿真 {DURATION} s（1 kHz）…")
        log = logs[kind] = simulate(kind, args.checkpoint)
        if log.fell:
            print(f"      ！在 t = {log.fall_time:.2f} s 摔倒")
        for t0, _, name in SCRIPT:
            t1 = min([s[0] for s in SCRIPT if s[0] > t0] + [DURATION])
            if log.t[-1] > t0 + RAMP:
                print(f"      {name:<14s} {t0:5.1f}–{t1:5.1f} s   速度 RMS {log.velocity_rms(t0 + RAMP, t1):.3f} m/s")

    # 2. 回放渲染
    rs = render_sim()
    rs.model.vis.global_.offwidth = max(rs.model.vis.global_.offwidth, pw)
    rs.model.vis.global_.offheight = max(rs.model.vis.global_.offheight, args.height)
    renderer = mujoco.Renderer(rs.model, args.height, pw)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 2.3, -18.0, 135.0
    opt = mujoco.MjvOption()
    foot_geom = [mujoco.mj_name2id(rs.model, mujoco.mjtObj.mjOBJ_GEOM, leg) for leg in LEGS]
    panels = [Panel(kind, logs[kind], pw, args.height) for kind in kinds]

    times = np.arange(0.0, DURATION, 1.0 / args.fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[2/2] 渲染 {len(times)} 帧 → {out}")
    with imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8, pixelformat="yuv420p",
                            macro_block_size=8) as writer:
        for t in times:
            frames = [p.render(rs, renderer, cam, opt, foot_geom, t) for p in panels]
            if len(frames) == 2:
                frames.insert(1, np.full((args.height, sep, 3), 20, np.uint8))
            writer.append_data(np.hstack(frames))
    renderer.close()
    print(f"完成：{out}（{len(times) / args.fps:.1f} s）")


if __name__ == "__main__":
    main()
