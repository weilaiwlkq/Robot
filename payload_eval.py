"""Matched, frozen-policy load tests. Use trusted local BodyGen checkpoints only."""
import argparse
import csv
import hashlib
from pathlib import Path
import pickle
import random
import sys
from xml.etree import ElementTree as ET

import numpy as np
import torch
from omegaconf import OmegaConf


def digest(data):
    return hashlib.sha256(data).hexdigest()


def apply_load(env, fraction, absolute_kg=None):
    """Recompile the unchanged geometry with a heavier central sphere before reset."""
    xml = env.cur_xml_str
    root = ET.fromstring(xml)
    center, = root.findall("./worldbody/body[@name='0']/geom")
    assert center.get("type") == "sphere" and np.allclose(np.fromstring(center.get("pos"), sep=" "), 0)
    model = env.model
    root_id = model.body_name2id("0")
    mass = model.body_mass.copy()
    inertia = model.body_inertia.copy()
    extra = mass.sum() * fraction if absolute_kg is None else absolute_kg
    if extra:
        center.set("mass", format(mass[root_id] + extra, ".17g"))
        xml = ET.tostring(root, encoding="unicode")
        env.reload_sim_model(xml)
    inertia[root_id] *= (mass[root_id] + extra) / mass[root_id]
    mass[root_id] += extra
    np.testing.assert_allclose(env.model.body_mass, mass, rtol=1e-10)
    np.testing.assert_allclose(env.model.body_inertia, inertia, rtol=1e-10)
    for field in ("jnt_range", "geom_size", "geom_pos", "actuator_gear", "body_pos"):
        np.testing.assert_allclose(getattr(env.model, field), getattr(model, field), atol=1e-12)
    return float(mass.sum() - extra), float(extra), xml


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--out", type=Path, default=Path("test_runs"))
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--start", type=int, default=20000)
    loads = p.add_mutually_exclusive_group()
    loads.add_argument("--kg", type=float, help="One fixed additional mass, replacing the percentage sweep")
    loads.add_argument("--loads", type=int, nargs="+", default=[0, 25, 50, 100])
    p.add_argument("--initial", action="store_true", help="Control the initial body without design actions")
    p.add_argument("--record", type=int, nargs="*", default=[20000])
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    from runner import SpeedAgent, base
    from experiment import verify_source, TASKS
    from design_opt.utils.config import Config
    from design_opt.agents.genesis_agent import tensorfy
    verify_source()
    assert args.task in TASKS and min(args.loads) >= 0
    if args.kg is not None:
        assert np.isfinite(args.kg) and args.kg > 0
        args.loads = [None]
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    run = root / "runs" / (args.task + "-seed4")
    seed_all(args.start)
    flags = OmegaConf.load(run / ".hydra/config.yaml")
    cfg = Config(flags, str(base.REPO), base_dir=str(run))
    agent = SpeedAgent(cfg, torch.float64, torch.device("cpu"), args.start, 1, training=False)
    weights = (Path(cfg.model_dir) / "final.p").read_bytes()
    model = pickle.loads(weights)
    assert model["task_id"] == cfg.id and model["identity"]["task"] == args.task
    for attr, key in [("policy_net", "policy_dict"), ("value_net", "value_dict"), ("obs_norm", "obs_norm")]:
        module = getattr(agent, attr)
        module.load_state_dict(model[key])
        module.eval()
    env = agent.env
    target = cfg.reward_specs["target_speed"]
    duration = 1000
    frame_dt = env.dt
    assert np.isclose(frame_dt, .04)
    control_start = env.transit_execution
    name = args.task + ("_initial" if args.initial else "")
    if args.kg is not None:
        name += f"_{args.kg:g}kg"
    reference = run / "evaluation/final/episodes.csv"
    official = {}
    if reference.exists() and not args.initial:
        with reference.open() as f:
            official = {int(r["seed"]): r for r in csv.DictReader(f)}
    with (out / (name + ".csv")).open("x", newline="") as f, torch.no_grad():
        writer = None
        design = None
        for seed in range(args.start, args.start + args.count):
            reset_hash = None
            for pct in args.loads:
                tag = f"{name}_{pct}_{seed}" if pct is not None else f"{name}_{seed}"
                seed_all(seed)
                env.seed(seed)
                state = env.reset()
                meta = {}

                def start_control():
                    meta["design_hash"] = digest(env.cur_xml_str.encode())
                    mass, extra, xml = apply_load(env, (pct or 0) / 100, args.kg)
                    meta.update(mass_kg=mass, extra_kg=extra)
                    if seed in args.record:
                        (out / (tag + ".xml")).write_text(xml)
                    ok = control_start()
                    meta["reset_hash"] = digest(env.state_vector().tobytes())
                    return ok

                env.transit_execution = start_control
                if args.initial:
                    env.cur_t = cfg.skel_transform_nsteps + 1
                    assert env.transit_execution()
                    state = env._get_obs()
                rows, encoder, ctx = [], None, None
                for _ in range(duration + cfg.skel_transform_nsteps + 1):
                    obs = agent.normalize_observation(tensorfy([state]))
                    action = agent.policy_net.select_action(obs, True).numpy().astype(np.float64)
                    state, reward, term, trunc, info = env.step(action)
                    if "velocity" in info:
                        q = env.state_vector()
                        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[4]**2 + q[5]**2), -1, 1)))
                        rows.append([len(rows)+1, info["velocity"], reward, q[2], tilt, info["control_cost"]])
                        if args.video and seed in args.record:
                            if ctx is None:
                                import mujoco_py
                                import subprocess
                                ctx = mujoco_py.MjRenderContextOffscreen(env.sim, device_id=-1)
                                ctx.cam.distance = 6.5
                                ctx.cam.azimuth, ctx.cam.elevation = 135, -28
                                encoder = subprocess.Popen([
                                    "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                                    "-pix_fmt", "rgb24", "-s", "800x600", "-r", str(1 / frame_dt),
                                    "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                                    str(out / (tag + ".mp4"))], stdin=subprocess.PIPE)
                            ctx.cam.lookat[:] = env.sim.data.qpos[:3]
                            ctx.render(800, 600)
                            encoder.stdin.write(np.ascontiguousarray(ctx.read_pixels(800, 600, depth=False)[::-1]).tobytes())
                    if term or trunc:
                        break
                if encoder is not None:
                    encoder.stdin.close()
                    assert encoder.wait(timeout=60) == 0
                assert rows and (term or trunc)
                reset_hash = reset_hash or meta["reset_hash"]
                design = design or meta["design_hash"]
                assert reset_hash == meta["reset_hash"] and design == meta["design_hash"]
                if seed in args.record:
                    np.savetxt(out / (tag + ".trace.csv"), rows, delimiter=",", comments="",
                               header="step,vx,reward,z,tilt_deg,control_cost")
                _, v, rewards, z, angle, cost = np.array(rows).T
                assert np.isfinite(rows).all()
                rel = np.abs(v - target) / target
                full = bool(info.get("full_horizon", False))
                reason = ("complete" if full else "height" if z[-1] <= 0 or z[-1] >= 2
                          else "tilt" if angle[-1] >= 60 else "other")
                row = dict(task=args.task, body="initial" if args.initial else "designed",
                           seed=seed, load_pct=pct if pct is not None else 100 * meta["extra_kg"] / meta["mass_kg"], target=target, steps=len(v), full=int(full),
                           reason=reason, speed=v.mean(), mae=rel.mean()*target, rel_mae=rel.mean(),
                           in20_fixed=np.sum(rel <= .2)/duration, ret=rewards.sum(),
                           max_tilt=angle.max(), final_height=z[-1], ctrl_cost=cost.mean(),
                           success=int(full and rel.mean() <= .10), **meta, model_hash=digest(weights))
                # Record replay drift instead of dropping any divergent reset.
                row["delta_reference"] = ""
                if pct == 0 and seed in official:
                    row["delta_reference"] = row["mae"] - float(official[seed]["speed_mae"])
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(tag, len(v), reason, round(row["speed"], 3), round(row["rel_mae"], 4), flush=True)
    env.close()


if __name__ == "__main__":
    main()
