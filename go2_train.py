from configs.config import Go2Config, Go2PPOCfg
from multitransport.envs.unused.go2_env import Go2Env
from utils.helpers import get_args, class_to_dict, parse_sim_params
import os
from datetime import datetime
from multitransport.global_config import ROOT_DIR
from runners.on_policy_constraint_runner import OnConstraintPolicyRunner

if __name__ == '__main__':
    args = get_args()

    # make env
    sim_params = {"sim": class_to_dict(Go2Config.sim)}
    sim_params = parse_sim_params(args, sim_params)
    go2_env = Go2Env(cfg=Go2Config,
                     sim_params=sim_params,
                     physics_engine=args.physics_engine,
                     sim_device=args.sim_device,
                     headless=args.headless)

    log_root = os.path.join(ROOT_DIR, 'logs', Go2PPOCfg.runner.experiment_name)
    log_dir = os.path.join(log_root, datetime.now().strftime('%b%d_%H-%M-%S') + '_' + Go2PPOCfg.runner.run_name)
    
    # make runner
    train_cfg_dict = class_to_dict(Go2PPOCfg)
    runner_class = eval(Go2PPOCfg.runner.runner_class_name)
    runner = runner_class(go2_env, train_cfg_dict, log_dir, device=args.rl_device)
    
    runner.learn(num_learning_iterations=Go2PPOCfg.runner.max_iterations, init_at_random_ep_len=True)
    
    