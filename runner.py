"""One task on one visible GPU, ending at a frozen environment-step budget."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import signal
import sys
import time
import traceback
from experiment import TASKS, TRAIN_STEPS, budget_reached, remaining_epochs, verify_source

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'backend'))
import base_agent as base
import next_ops
import numpy as np
import torch
from omegaconf import OmegaConf
from design_opt.utils.config import Config
from metrics_logger import SpeedLogger

next_ops.install()
stop_requested = False


class SpeedAgent(base.Agent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger_cls = SpeedLogger

    def sample_worker(self, pid, *args, **kwargs):
        if pid:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
        return super().sample_worker(pid, *args, **kwargs)

    def update_policy(self, states, *args, **kwargs):
        next_ops.register(states)
        try:
            return super().update_policy(states, *args, **kwargs)
        finally:
            next_ops.clear()


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True
    print('Graceful stop requested; saving at the next epoch boundary', flush=True)


def atomic_save(path, value, pickle_format=False):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as f:
        if pickle_format:
            pickle.dump(value, f)
        else:
            torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def save(agent, epoch, totals, metrics, identity, final=False):
    directory = Path(agent.cfg.model_dir)
    native = dict(obs_norm=base.cpu_tree(agent.obs_norm.state_dict()),
                  policy_dict=base.cpu_tree(agent.policy_net.state_dict()),
                  value_dict=base.cpu_tree(agent.value_net.state_dict()),
                  loss_iter=agent.loss_iter, best_rewards=agent.best_rewards, epoch=epoch,
                  task_id=agent.cfg.id, identity=identity)
    names = ['latest.p']
    if (epoch + 1) % agent.cfg.save_model_interval == 0:
        names.append(f'epoch_{epoch + 1:04d}.p')
    if agent.save_best_flag:
        names.append('best.p')
    if final:
        names.append('final.p')
    for name in names:
        atomic_save(directory / name, native, pickle_format=True)
    full = dict(model=native, next_epoch=epoch + 1, totals=totals, identity=identity,
                committed_metrics=metrics, numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                python_rng=random.getstate(), env_rng=agent.env.np_random.get_state())
    for attr in ['optimizer_policy', 'optimizer_value', 'design_ret_norm', 'control_ret_norm', 'ret_norm']:
        full[attr] = base.cpu_tree(getattr(agent, attr).state_dict())
    full['schedulers'] = {k: None if getattr(agent, k) is None else getattr(agent, k).state_dict()
                          for k in ['scheduler_policy', 'scheduler_value']}
    current = directory / 'training_state_latest.pt'
    # Keep a previous complete checkpoint as a recovery option.
    if current.exists():
        previous = directory / 'training_state_previous.pt'
        temp_link = directory / 'training_state_previous.pt.link'
        temp_link.unlink(missing_ok=True)
        os.link(current, temp_link)
        os.replace(temp_link, previous)
    atomic_save(current, full)
    return current


def restore(agent, cp, identity):
    assert cp['identity'] == identity, 'Refusing a checkpoint with a different task/config/source'
    for attr, key in [('policy_net', 'policy_dict'), ('value_net', 'value_dict'), ('obs_norm', 'obs_norm')]:
        getattr(agent, attr).load_state_dict(cp['model'][key])
        for name, tensor in getattr(agent, attr).state_dict().items():
            assert torch.equal(tensor.cpu(), cp['model'][key][name])
    for attr in ['optimizer_policy', 'optimizer_value', 'design_ret_norm', 'control_ret_norm', 'ret_norm']:
        getattr(agent, attr).load_state_dict(cp[attr])
    for name, value in cp['schedulers'].items():
        if value is not None:
            getattr(agent, name).load_state_dict(value)
    agent.best_rewards = cp['model']['best_rewards']
    agent.loss_iter = cp['model']['loss_iter']
    np.random.set_state(cp['numpy_rng'])
    torch.set_rng_state(cp['torch_rng'])
    torch.cuda.set_rng_state_all(cp['cuda_rng'])
    random.setstate(cp['python_rng'])
    agent.env.np_random.set_state(cp['env_rng'])
    print('RESTORED models, optimizers, return/observation norms and RNG; completed', cp['next_epoch'], flush=True)


def append_metric(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=1200)
    parser.add_argument('--train-steps', type=int, default=TRAIN_STEPS)
    parser.add_argument('--stop-after-epochs', type=int, default=0,
                        help='Graceful boundary stop for a pilot/resume check; not a new budget')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--deadline', type=float, default=0)
    args = parser.parse_args()
    # Backend initializes relative to source/. Interpret CLI paths from project root.
    if args.run_dir and not args.run_dir.is_absolute():
        args.run_dir = ROOT / args.run_dir
    assert args.train_steps > 0 and args.epochs > 0
    verify_source()
    out = args.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    metrics_file = out / 'metrics.jsonl'
    if metrics_file.exists() and not args.resume:
        raise RuntimeError('Existing progress: use --resume, never overwrite')
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    flags = OmegaConf.load(ROOT / f'configs/{args.task}.yaml')
    task_file = base.REPO / f'design_opt/cfg/{flags.cfg}.yml'
    identity = dict(task=args.task, seed=int(flags.seed), dtype='float64', backend='single-gpu-packed-v5',
                    train_step_budget=args.train_steps, maximum_epochs=args.epochs,
                    config_sha256=hashlib.sha256(OmegaConf.to_yaml(flags).encode()).hexdigest(),
                    task_sha256=hashlib.sha256(task_file.read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256((ROOT / 'source-manifest.json').read_bytes()).hexdigest())
    (out / '.hydra').mkdir(exist_ok=True)
    OmegaConf.save(flags, out / '.hydra/config.yaml')
    base.atomic_json(out / 'identity.json', identity)
    status = dict(state='starting', stage='initializing', completed_epochs=0, total_epochs=args.epochs,
                  pid=os.getpid(), started_at=time.time(), physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  deadline=args.deadline, **identity)

    def stage(name, **extra):
        status.update(stage=name, stage_started_at=time.time(), **extra)
        base.atomic_json(out / 'status.json', status)
        print('STAGE', name, flush=True)

    agent = None
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, request_stop)
    try:
        stage('initializing')
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        random.seed(int(flags.seed))
        np.random.seed(int(flags.seed))
        torch.manual_seed(int(flags.seed))
        torch.cuda.manual_seed_all(int(flags.seed))
        cfg = Config(flags, str(base.REPO), base_dir=str(out))
        agent = SpeedAgent(cfg, torch.float64, torch.device('cuda:0'), int(flags.seed),
                           int(flags.num_threads), training=True, checkpoint=0)
        assert agent.env.model.nsensor == 0 and agent.attr_design_dim == 5
        assert all(p.dtype == torch.float64 for p in agent.policy_net.parameters())
        status.update(target_speed=cfg.reward_specs['target_speed'], speed_sigma=cfg.reward_specs['speed_sigma'])
        start = 0
        totals = dict(train_steps=0, eval_steps=0, epoch_seconds=[], epoch_train_steps=[])
        if args.resume:
            cp = torch.load(Path(cfg.model_dir) / 'training_state_latest.pt', map_location='cpu')
            restore(agent, cp, identity)
            start, totals = cp['next_epoch'], cp['totals']
            rows = [json.loads(x) for x in metrics_file.read_text().splitlines()] if metrics_file.exists() else []
            last = rows[-1]['epoch'] if rows else 0
            if last == start - 1:
                append_metric(metrics_file, cp['committed_metrics'])
            else:
                assert last == start, 'Metrics/checkpoint epoch mismatch'
            del cp
            if budget_reached(totals['train_steps'], args.train_steps):
                stage('complete', state='completed', completed_epochs=start,
                      train_steps=totals['train_steps'], completion_reason='train_step_budget')
                return
        else:
            assert not agent.optimizer_policy.state and not agent.optimizer_value.state
            initial_hash = hashlib.sha256()
            for net in [agent.policy_net, agent.value_net]:
                for p in net.parameters():
                    initial_hash.update(p.detach().cpu().numpy().tobytes())
            base.atomic_json(out / 'initialization.json', dict(seed=int(flags.seed),
                              loaded_checkpoint=None, model_sha256=initial_hash.hexdigest()))
        print('TRAINING', json.dumps(dict(task=args.task, reward=cfg.reward_specs,
              min_batch=cfg.min_batch_size, minibatch=cfg.mini_batch_size,
              ppo_epochs=cfg.num_optim_epoch, workers=agent.num_threads, dtype='float64')), flush=True)
        (out / 'bodies').mkdir(exist_ok=True)
        for epoch in range(start, args.epochs):
            if stop_requested or (args.deadline and time.time() >= args.deadline):
                stage('stopped_at_epoch_boundary', state='stopped', completed_epochs=epoch)
                return
            begin = time.time()
            torch.cuda.reset_peak_memory_stats(0)
            stage('sampling', state='running', completed_epochs=epoch)
            batch, train_log = agent.sample(cfg.min_batch_size)
            sampled = time.time()
            stage('updating')
            agent.policy_losses, agent.value_losses, agent.value_grads = [], [], []
            agent.update_params(batch)
            torch.cuda.synchronize()
            for net in [agent.policy_net, agent.value_net]:
                assert all(torch.isfinite(p).all().item() for p in net.parameters()), 'Nonfinite model'
            updated = time.time()
            del batch
            stage('evaluating')
            _, eval_log = agent.sample(cfg.eval_batch_size, mean_action=True)
            evaluated = time.time()
            for key in ['scheduler_policy', 'scheduler_value']:
                scheduler = getattr(agent, key)
                if scheduler is not None:
                    scheduler.step()
            agent.log_optimize_policy(epoch, dict(log=train_log, log_eval=eval_log,
                T_sample=sampled-begin, T_update=updated-sampled, T_eval=evaluated-updated, T_total=evaluated-begin))
            totals['train_steps'] += train_log.num_steps
            totals['eval_steps'] += eval_log.num_steps
            totals['epoch_seconds'].append(evaluated-begin)
            totals['epoch_train_steps'].append(train_log.num_steps)
            final = budget_reached(totals['train_steps'], args.train_steps)
            metrics = dict(epoch=epoch+1, target_speed=cfg.reward_specs['target_speed'],
                           train_steps=totals['train_steps'], eval_steps=totals['eval_steps'],
                           train_return=train_log.avg_episode_reward, eval_return=eval_log.avg_exec_episode_reward,
                           best_eval_return=agent.best_rewards, train_episode_length=train_log.avg_episode_len,
                           eval_episode_length=eval_log.avg_episode_len,
                           policy_loss=float(np.mean(agent.policy_losses)), value_loss=float(np.mean(agent.value_losses)),
                           value_grad_norm=float(np.mean(agent.value_grads)), sample_seconds=sampled-begin,
                           update_seconds=updated-sampled, eval_seconds=evaluated-updated,
                           epoch_seconds=evaluated-begin, gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30,
                           eta_hours=float(np.mean(totals['epoch_seconds'][-10:]))*remaining_epochs(
                               totals['train_steps'], args.train_steps, totals['epoch_train_steps'])/3600,
                           train_step_budget=args.train_steps,
                           budget_fraction=min(1.0, totals['train_steps']/args.train_steps),
                           sample_steps_per_second=train_log.num_steps/(sampled-begin),
                           end_to_end_steps_per_second=train_log.num_steps/(evaluated-begin), recorded_at=time.time())
            for prefix, logger in [('train', train_log), ('eval', eval_log)]:
                metrics.update({f'{prefix}/{key}': value for key, value in logger.physical_metrics.items()})
            assert all(math.isfinite(v) for v in metrics.values())
            stage('checkpoint')
            checkpoint = save(agent, epoch, totals, metrics, identity, final=final)
            if agent.save_best_flag:
                (out / 'bodies/best.xml').write_text(agent.env.cur_xml_str)
            if (epoch+1) % cfg.save_model_interval == 0 or epoch == 0 or final:
                (out / f'bodies/epoch_{epoch+1:04d}.xml').write_text(agent.env.cur_xml_str)
            if final:
                (out / 'bodies/final.xml').write_text(agent.env.cur_xml_str)
            metrics['wall_epoch_seconds'] = time.time()-begin
            append_metric(metrics_file, metrics)
            for key, value in metrics.items():
                agent.tb_logger.add_scalar('direction2/' + key, value, epoch+1)
            agent.tb_logger.flush()
            stage('epoch_complete', completed_epochs=epoch+1, metrics=metrics, checkpoint=str(checkpoint))
            print('METRICS', json.dumps(metrics, allow_nan=False), flush=True)
            torch.cuda.empty_cache()
            if final:
                stage('complete', state='completed', completed_epochs=epoch+1,
                      train_steps=totals['train_steps'], completion_reason='train_step_budget')
                return
            if (out / 'STOP_AFTER_EPOCH').exists() or (args.stop_after_epochs and epoch+1 >= args.stop_after_epochs):
                stage('stopped_at_epoch_boundary', state='stopped', completed_epochs=epoch+1)
                return
        raise RuntimeError('Epoch safety limit reached before the training-step budget')
    except BaseException as error:
        stage('failed', state='failed', error=repr(error))
        traceback.print_exc()
        raise
    finally:
        if agent is not None:
            agent.tb_logger.close()
            agent.env.close()


if __name__ == '__main__':
    main()
