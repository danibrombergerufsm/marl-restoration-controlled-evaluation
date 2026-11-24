"""Fraction of the continuous action components (DG and EMES, P and Q) outside [-1, 1]
before the clipping done by the environment (paper, Section 3.4.1; reviewer comment R1.7).
MAPPO-GNN-PIRL, 10 seeds, Storm and Hurricane, 20 episodes each, stochastic and deterministic policy.
Usage: MAPPO_OBS_FAILURES=1 python3 analyses/r1_7_action_bounds.py "$PWD" > analyses/r1_7_action_bounds.json
"""
import os,sys,logging,json
os.environ["MAPPO_OBS_FAILURES"]="1"; logging.disable(logging.WARNING)
ROOT=sys.argv[1]; sys.path.insert(0,ROOT); os.chdir(ROOT)
import numpy as np, torch
torch.set_num_threads(1)
from run_v2_evaluation import _make_method, EVAL_SEED_OFFSET
from run_v2_campaign import load_patched_module
from envs.env_v2_patch import evaluate_agent_v2
mod=load_patched_module(33)
out={}
for seed in [42,123,456,789,1024,2048,3141,4096,5555,7777]:
  for det in (False,True):
    ag=_make_method(mod,"mappo_gnn_pirl",seed,"training_results_v5",150_000); ag.deterministic=det
    rec={"dg":[],"emes":[]}
    sel=ag.select_action
    def wrap(o):
        a=sel(o)
        rec["dg"].append(np.asarray(a["dg"]).ravel()); rec["emes"].append(np.asarray(a["emes"]).ravel()[:-1])
        return a
    ag.select_action=wrap
    env=mod.SimulatedEnvironment(seed=EVAL_SEED_OFFSET+seed,episode_length=24); env.eval_seed=EVAL_SEED_OFFSET+seed
    for sc in ["STORM","HURRICANE"]:
        evaluate_agent_v2(mod,env,ag,sc,n_episodes=20)
    for k in rec:
        a=np.concatenate(rec[k]); out[f"seed{seed}_{'det' if det else 'stoch'}_{k}"]=dict(frac_out=float((np.abs(a)>1).mean()),n=int(a.size),mean_abs=float(np.abs(a).mean()))
  ls={k:v.detach().numpy().round(3).tolist() for k,v in ag.pipeline.named_parameters() if k.endswith("log_std")}
  out[f"seed{seed}_log_std"]=ls
print(json.dumps(out,indent=1))
