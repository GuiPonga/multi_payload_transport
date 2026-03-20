from configs.config import Go2Config, Go2PPOCfg
from envs.go3_env import MultiRobotGo2Env
from utils.helpers import get_args, class_to_dict, parse_sim_params

import os
from datetime import datetime
from global_config import ROOT_DIR
#from runners.on_policy_constraint_runner import OnConstraintPolicyRunner
from runners.high_policy_runner import OnConstraintHighPolicyRunner

if __name__ == '__main__':
    args = get_args()

    # Change some configs
    Go2Config.commands.heading_command = False
    Go2Config.noise.add_noise = True
    Go2Config.domain_rand.push_robots = True

    # make env
    sim_params = {"sim": class_to_dict(Go2Config.sim)}
    sim_params = parse_sim_params(args, sim_params)
    go2_env = MultiRobotGo2Env(cfg=Go2Config,
                     sim_params=sim_params,
                     physics_engine=args.physics_engine,
                     #sim_device=args.sim_device,
                     sim_device='cuda:0',
                     headless=args.headless)

    log_root = os.path.join(ROOT_DIR, 'logs', Go2PPOCfg.runner.experiment_name)
    log_dir = os.path.join(log_root, datetime.now().strftime('%b%d_%H-%M-%S') + '_' + Go2PPOCfg.runner.run_name)
    
    # make runner
    train_cfg_dict = class_to_dict(Go2PPOCfg)
    runner_class = eval(Go2PPOCfg.runner.runner_class_name)
    runner = runner_class(go2_env, train_cfg_dict, log_dir, device=args.rl_device)
    
    runner.learn(num_learning_iterations=Go2PPOCfg.runner.max_iterations, init_at_random_ep_len=True)
 

    ## I can quite frankly say that until now without phased training and phased rewards and without heading command the training was better and actions were more stable.
    ## By adding those the robots were not able to perform well.