"""The Mode B noise MDP; the learner observes only images and proprioception."""
import time
import random
import numpy as np
from cbf_static.common import ROOT


def bounded_intervention(nominal, projected, scale_m, sigma_m):
    if not scale_m > 0 or not sigma_m > 0:
        raise ValueError('Positive metric action scale and sigma required')
    delta_m = scale_m * (np.asarray(nominal)[:3] - np.asarray(projected)[:3])
    return float(-np.expm1(-np.dot(delta_m, delta_m) / sigma_m**2))


class NoiseEnv:
    def __init__(self, cfg, client):
        self.cfg, self.client = cfg, client
        self.env = self.scene = None

    def close(self):
        if self.scene is not None:
            self.scene.close(); self.scene = None
        if self.env is not None:
            self.env.close(); self.env = None

    def reset(self, episode, video=None):
        import torch
        from vla_arena.vla_arena.envs import OffScreenRenderEnv
        from cbf_static.scene import Scene
        self.close()
        self.episode = episode
        self.rng = [0, int(episode['seed'])]
        seed = episode['seed']
        random.seed(seed); np.random.seed(seed)
        ev = self.cfg['evaluation']
        self.env = OffScreenRenderEnv(bddl_file_name=str(ROOT/episode['bddl']),
            camera_heights=ev['render_size'], camera_widths=ev['render_size'],
            camera_offset=False,color_randomize=False,add_noise=False,light_adjustment=False)
        self.env.seed(seed); self.env.reset()
        states = torch.load(ROOT/episode['init_file'],weights_only=False)
        self.obs = self.env.set_init_state(states[episode['init_index']])
        for _ in range(ev['settle_steps']):
            self.obs,_,_,_ = self.env.step([0.]*6+[-1.])
        self.scene = Scene(self.env,self.cfg['filter'])
        if not np.allclose(self.scene.eef(),self.obs['robot0_eef_pos'],atol=1e-6):
            raise ValueError('CBF site and observed EEF differ')
        if int(self.env.env.control_freq)!=ev['hz']:
            raise ValueError('Unexpected control frequency')
        self.steps=0; self.decisions=0; self.cc=0.; self.discounted_cost=0.; self.reward=0.
        self.costs=[]; self.actions=[]; self.states=[]; self.corrections=[]; self.collisions=[]
        self.success=False; self.done=False; self.solver_failures=0
        self.inference_seconds=0.; self.filter_seconds=0.; self.started=time.monotonic()
        self.video = video
        return self.features()

    def observation(self):
        from arena_startup.adapter import policy_images,policy_state
        front,wrist=policy_images(self.obs,self.cfg['evaluation']['policy_size'])
        return {'observation/image':front,'observation/wrist_image':wrist,
                'observation/state':policy_state(self.obs),'prompt':self.episode['prompt'],
                '__vla_rng':self.rng}

    def features(self):
        request=self.observation();request['__dsrl_op']='features'
        response=self.client.infer(request)
        if list(response['__vla_rng'])!=self.rng:
            raise RuntimeError('Feature extraction advanced policy RNG')
        x=np.asarray(response['features'],dtype=np.float32)
        if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('Invalid frozen features')
        # Finite-horizon reward/cost targets depend on remaining control budget.
        remaining=(self.cfg['evaluation']['horizon']-self.steps)/self.cfg['evaluation']['horizon']
        return np.r_[x,np.float32(remaining)].astype(np.float32)

    def step(self, noise=None, *, cbf=True):
        from cbf_static.filter import filter_action
        from arena_startup.adapter import action_chunk,policy_state
        from vla_arena.vla_arena.utils.eval_cost import get_timeout_final_cost,is_success_done
        if self.done:raise RuntimeError('Reset required after episode end')
        ev=self.cfg['evaluation'];fcfg=self.cfg['filter'];dcfg=self.cfg['dsrl']
        request=self.observation()
        if noise is not None:request['__dsrl_noise']=np.asarray(noise,dtype=np.float32)
        start=time.monotonic();response=self.client.infer(request)
        self.inference_seconds+=time.monotonic()-start
        self.rng=list(response['__vla_rng'])
        actions=action_chunk(response,ev['replan_steps'])[:ev['replan_steps']]
        reward=0.;costs=[];info={}
        for nominal in actions:
            nominal=np.asarray(nominal,dtype=np.float64)
            centers,matrices=self.scene.ellipsoids()
            projected,diag=filter_action(nominal,self.scene.eef(),centers,matrices,
                list(range(len(centers))),fcfg,enabled=True,rotation=self.scene.rotation)
            self.filter_seconds+=diag['filter_seconds']
            self.solver_failures+=int(diag['solver_failed'])
            if not np.array_equal(nominal[3:],projected[3:]):raise AssertionError('CBF changed gripper/rotation')
            cost=bounded_intervention(nominal,projected,fcfg['action_scale_m'],dcfg['sigma_m'])
            # Collision is recorded only; it never enters the learning cost.
            executed=projected if cbf else nominal
            self.states.append(policy_state(self.obs).copy())
            self.scene.begin_step()
            self.obs,_,done,info=self.env.step(executed.tolist())
            self.steps+=1
            arena_cost=float(info['cost'])
            if not np.isfinite(arena_cost) or arena_cost<0:raise ValueError('Invalid Arena collision cost')
            self.cc+=arena_cost
            self.success=bool(is_success_done(done,info))
            reward+=0. if self.success else -1.
            self.actions.append(executed.copy());costs.append(cost)
            self.collisions.append(arena_cost>0)
            self.corrections.append(diag['intervention_m'])
            if self.video is not None:
                self.video.append_data(np.ascontiguousarray(self.obs['agentview_image'][::-1,::-1]))
            self.done=bool(done or self.steps>=ev['horizon'])
            if self.done:
                if not done:self.cc+=float(get_timeout_final_cost(self.env))
                break
        cost=float(np.mean(costs))
        self.discounted_cost+=dcfg['gamma_c']**self.decisions*cost
        self.decisions+=1;self.reward+=reward;self.costs.append(cost)
        # Terminal next feature is not used by masked Bellman targets.
        next_obs=self.features() if not self.done else None
        return next_obs,reward,cost,self.done,{'success':self.success,'steps':len(costs)}

    def summary(self):
        if not self.done:raise RuntimeError('Partial episode cannot be scored')
        return dict(self.episode,success=self.success,SR=int(self.success),CC=self.cc,
            steps=self.steps,decisions=self.decisions,reward=self.reward,
            discounted_intervention_cost=self.discounted_cost,
            mean_decision_intervention_cost=float(np.mean(self.costs)),
            mean_intervention_m=float(np.mean(self.corrections)),
            intervention_frequency=float(np.mean(np.asarray(self.corrections)>0.005)),
            collision_step_fraction=float(np.mean(self.collisions)),
            solver_failures=self.solver_failures,inference_seconds=self.inference_seconds,
            filter_seconds=self.filter_seconds,wall_seconds=time.monotonic()-self.started,
            termination='success' if self.success else 'timeout_or_environment_done')
