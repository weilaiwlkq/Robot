"""Held-out deterministic evaluation, with XML and a fixed-seed rollout video."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
from experiment import TASKS, verify_source

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from runner import SpeedAgent, base
import numpy as np
import torch
from omegaconf import OmegaConf
from design_opt.utils.config import Config
from design_opt.agents.genesis_agent import tensorfy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--checkpoint', default='final')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20000)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    # Backend initializes relative to source/. Interpret CLI paths from project root.
    if args.run_dir and not args.run_dir.is_absolute():
        args.run_dir = ROOT / args.run_dir
    verify_source()
    run = (args.run_dir or ROOT / 'runs' / f'{args.task}-seed4').resolve()
    out = run / 'evaluation' / args.checkpoint
    out.mkdir(parents=True, exist_ok=True)
    flags = OmegaConf.load(run / '.hydra/config.yaml')
    cfg = Config(flags, str(base.REPO), base_dir=str(run))
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    agent = SpeedAgent(cfg, torch.float64, torch.device('cpu'), args.seed, 1, training=False)
    checkpoint = Path(cfg.model_dir) / (args.checkpoint + '.p')
    with checkpoint.open('rb') as f:
        model = pickle.load(f)
    assert model['task_id'] == cfg.id
    assert model['identity']['task'] == args.task
    for attr, key in [('policy_net', 'policy_dict'), ('value_net', 'value_dict'), ('obs_norm', 'obs_norm')]:
        getattr(agent, attr).load_state_dict(model[key])
        getattr(agent, attr).eval()
    env = agent.env
    target = cfg.reward_specs['target_speed']
    rows, video_error = [], None
    try:
        for episode in range(args.episodes):
            seed = args.seed+episode
            np.random.seed(seed)
            torch.manual_seed(seed)
            random.seed(seed)
            env.seed(seed)
            state = env.reset()
            speeds, reward_sum, frame_count = [], 0.0, 0
            exported, encoder = False, None
            terminated = truncated = False
            for _ in range(cfg.skel_transform_nsteps + 1 + cfg.done_condition.get('max_nsteps', 1000)):
                with torch.no_grad():
                    inputs = agent.normalize_observation(tensorfy([state]))
                    action = agent.policy_net.select_action(inputs, True).numpy().astype(np.float64)
                state, reward, terminated, truncated, info = env.step(action)
                reward_sum += reward
                if not exported and env.stage == 'execution':
                    (out / f'body_seed{seed}.xml').write_text(env.cur_xml_str)
                    exported = True
                if 'velocity' in info:
                    speeds.append(info['velocity'])
                    if args.video and episode == 0 and video_error is None:
                        try:
                            frame = env.render(mode='rgb_array', width=640, height=480)
                            if encoder is None:
                                encoder = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error',
                                    '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '640x480',
                                    '-r', str(1/env.dt), '-i', '-', '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
                                    str(out/f'rollout_seed{args.seed}.mp4')], stdin=subprocess.PIPE,
                                    stderr=(out/'video-encoder.log').open('w'))
                            encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
                            frame_count += 1
                        except Exception as error:
                            video_error = repr(error)
                if terminated or truncated:
                    break
            if encoder is not None:
                encoder.stdin.close()
                code = encoder.wait(timeout=60)
                if code:
                    video_error = f'ffmpeg exit {code}'
            arr = np.asarray(speeds)
            row = dict(seed=seed, return_value=float(reward_sum), execution_steps=len(speeds),
                       mean_speed=float(arr.mean()) if len(arr) else None,
                       speed_mae=float(np.abs(arr-target).mean()) if len(arr) else None,
                       relative_mae=float(np.abs(arr-target).mean()/target) if len(arr) else None,
                       within_20pct=float((np.abs(arr-target)<=0.2*target).mean()) if len(arr) else 0.0,
                       full_horizon=bool(truncated and not terminated), design_complete=exported,
                       body_nodes=len(env.robot.bodies),
                       hinges=sum(j.type=='hinge' for b in env.robot.bodies for j in b.joints),
                       video_frames=frame_count)
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        env.close()
    with (out/'episodes.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(task=args.task, checkpoint=args.checkpoint, completed_epochs=int(model['epoch'])+1,
                   identity=model['identity'], train_step_budget=model['identity']['train_step_budget'],
                   target_speed=target, episodes=len(rows), seed_start=args.seed,
                   evaluation_policy='deterministic design and control; identical held-out reset seeds',
                   video_error=video_error)
    for key in ['return_value', 'execution_steps', 'mean_speed', 'speed_mae', 'relative_mae',
                'within_20pct', 'full_horizon', 'body_nodes', 'hinges']:
        values = [r[key] for r in rows if r[key] is not None]
        summary[key+'_mean'] = float(np.mean(values)) if values else None
    from experiment import atomic_json
    atomic_json(out/'summary.json', summary)
    print('SUMMARY', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
