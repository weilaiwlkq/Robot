import os,sys,json,time,math,random,pickle,argparse,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT/'source'
sys.path.insert(0,str(REPO));os.chdir(REPO)
import numpy as np,torch
from omegaconf import OmegaConf
from design_opt.utils.config import Config
from design_opt.agents.genesis_agent import BodyGenAgent
from design_opt.models.bodygen_critic import BodyGenValue
import optimized_ops,optimized_data_v3,headless_runtime
optimized_data_v3.install()
headless_runtime.install()
def atomic_json(path,data):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));os.replace(t,path)
def cpu_tree(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu_tree(v) for v in x)
    return x
class Agent(BodyGenAgent):
    def sample(self,min_batch_size,mean_action=False,render=False,nthreads=None):
        from khrylib.utils.torch import to_test,to_cpu
        import multiprocessing,queue
        nthreads=self.num_threads if nthreads is None else nthreads
        t_start=time.time();to_test(*self.sample_modules)
        if self.cfg.uni_obs_norm:self.obs_norm.eval();self.obs_norm.to('cpu')
        workers=[];q=multiprocessing.Queue()
        try:
            with to_cpu(*self.sample_modules),torch.no_grad():
                quota=int(math.floor(min_batch_size/nthreads))
                memories=[None]*nthreads;loggers=[None]*nthreads
                for i in range(nthreads-1):
                    worker=multiprocessing.Process(target=self.sample_worker,args=(i+1,q,quota,mean_action,render))
                    worker.start();workers.append(worker)
                memories[0],loggers[0]=self.sample_worker(0,None,quota,mean_action,render)
                deadline=time.time()+1800
                for _ in workers:
                    while True:
                        try:pid,memory,logger=q.get(timeout=5);break
                        except queue.Empty:
                            if any(w.exitcode not in [None,0] for w in workers):raise RuntimeError('sampling worker failed')
                            if time.time()>deadline:raise TimeoutError('sampling worker timeout')
                    memories[pid]=memory;loggers[pid]=logger
                for w in workers:w.join(timeout=30)
                if any(w.is_alive() for w in workers):raise RuntimeError('sampling worker did not exit')
                batch=self.traj_cls(memories);logger=self.logger_cls.merge(loggers,**self.logger_kwargs)
            logger.sample_time=time.time()-t_start
            return batch,logger
        finally:
            for w in workers:
                if w.is_alive():w.terminate()
                w.join(timeout=5)
            q.close();q.join_thread()
    def update_value(self,states,returns):
        for _ in range(self.value_opt_niter):
            pred=self.value_net(states);loss=(pred-returns).pow(2).mean()
            if not torch.isfinite(loss):raise RuntimeError('nonfinite critic loss')
            self.optimizer_value.zero_grad();loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(self.value_net.parameters(),self.cfg.max_grad_norm,error_if_nonfinite=True)
            self.optimizer_value.step();self.value_losses.append(loss.item());self.value_grads.append(norm.item())
    def ppo_loss(self,*args):
        loss=super().ppo_loss(*args)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite policy loss')
        self.policy_losses.append(loss.item());return loss

