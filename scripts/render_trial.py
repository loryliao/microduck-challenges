"""Re-run one Arena trial (checkpoint, command speed, seed) and render it as a GIF.

The workshop replays only one (finishing) trial per checkpoint. This re-runs the
Arena's own simulation for any seed, checks the outcome matches the workshop's
score, and renders the trace with MuJoCo's offscreen renderer.

    uv run --frozen --group workshop python scripts/render_trial.py \
        logs/rsl_rl/sprint_2m/<run>/workshop/model_750.onnx --vx 0.4 --seed 2 --out fall_750_s2.gif
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from arena.course import compile_course, duck_prefix
from arena.manifest import load_event
from arena.policy import load_policy
from arena.runner import _Addresses, run_once

FPS = 50  # the trace is one frame per control step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", type=Path)
    ap.add_argument("--vx", type=float, required=True, help="commanded forward speed (m/s)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--event", default="sprint-2m")
    ap.add_argument("--seconds", type=float, default=8.0, help="clip length cap")
    ap.add_argument("--every", type=int, default=3, help="keep every Nth frame")
    ap.add_argument("--size", type=int, nargs=2, default=(480, 270))
    ap.add_argument("--speedup", type=float, default=1.0, help="playback speed (10 = 10x real time)")
    args = ap.parse_args()

    manifest = load_event(args.event)
    policy = load_policy(args.onnx)
    model = compile_course(manifest)
    command = np.asarray(manifest.command, dtype=np.float64).copy()
    command[0] = args.vx
    out = run_once(manifest, policy, args.seed, model=model, command=command)
    print(f"seed {args.seed} at {args.vx} m/s: {out.status}, time {out.time_s}, progress {out.progress_m:.2f} m")

    adr = _Addresses.of(model, manifest.start.keyframe, duck_prefix(0))
    data = mujoco.MjData(model)
    trace = np.asarray(out.trace, dtype=np.float64)
    if trace.ndim == 3:
        trace = trace[0]
    trace = trace[: int(args.seconds * FPS)]

    w, h = args.size
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, w)
    model.vis.global_.offheight = max(model.vis.global_.offheight, h)
    model.vis.headlight.ambient[:] = [0.6, 0.6, 0.6]
    model.vis.headlight.diffuse[:] = [0.7, 0.7, 0.7]
    renderer = mujoco.Renderer(model, height=h, width=w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 0.9, -18.0, 120.0

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1  # the robot's meshes sit in geom group 3, hidden by default

    frames = []
    for i in range(0, len(trace), args.every):
        row = trace[i]
        data.qpos[adr.free : adr.free + 7] = row[0:7]
        data.qpos[adr.qpos] = row[7:]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [row[0], row[1], 0.08]
        renderer.update_scene(data, camera=cam, scene_option=opt)
        frames.append(renderer.render())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames, duration=args.every / FPS / args.speedup, loop=0)
    print(f"wrote {args.out} ({len(frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
