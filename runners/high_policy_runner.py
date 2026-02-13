import time
import os
from collections import deque
import statistics
import warnings

from torch.utils.tensorboard import SummaryWriter

import torch
from global_config import ROOT_DIR
from envs.base_env import BaseEnv
from envs.go3_env import MultiRobotGo2Env

from modules.actor_critic import ActorCriticBarlowTwins
from algorithms.cppo import NP3O

from modules.depth_backbone import DepthOnlyFCBackbone58x87, RecurrentDepthBackbone

from copy import copy, deepcopy

class OnConstraintHighPolicyRunner:

    def __init__(self,
                 env: MultiRobotGo2Env,
                 train_cfg,
                 log_dir=None,
                 device='cpu'):

        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.depth_encoder_cfg = train_cfg["depth_encoder"]
        self.device = device
        self.env = env

        # self.phase1_end = self.cfg["phase1_end"] 
        # 从 self.cfg["policy_class_name"] 中获取策略类的名称（比如 "ActorCritic"），用 eval 函数将其转换为类对象。这是一种动态加载类的方式
        actor_critic_class = eval(self.cfg["policy_class_name"]) 
        # 创建一个演员-评论家模型实例
        actor_critic = actor_critic_class(self.env.num_highobs, # self.env.cfg.env.n_proprio
                                                      0, # n_scan
                                                      self.env.num_totalhighobs, # 21 (num_obs)
                                                      0, # num_priv_latent or self.env.cfg.env.n_priv_latent
                                                      self.env.cfg.env.history_len, # Set to 10
                                                      self.env.num_high_actions, # 3 (Command velocity)
                                                      **self.policy_cfg)
        
        # 如果配置中指定了 'resume'（恢复训练）为 True：
        # 从 ROOT_DIR 和 self.cfg['resume_path'] 拼接的路径加载模型文件。
        # 将加载的状态字典（model_dict['model_state_dict']）加载到 actor_critic 模型中。
        if self.cfg['resume']:
            model_dict = torch.load(os.path.join(ROOT_DIR, self.cfg['resume_path']))
            actor_critic.load_state_dict(model_dict['model_state_dict'])
            print('successfully load the policy to continue training')
        
        actor_critic.to(self.device)
        

        # Depth encoder (Skip if camera is not used)
        self.if_depth = self.depth_encoder_cfg["if_depth"]
        if self.if_depth:
            depth_backbone = DepthOnlyFCBackbone58x87(env.cfg.env.n_proprio, 
                                                    self.policy_cfg["scan_encoder_dims"][-1], 
                                                    self.depth_encoder_cfg["hidden_dims"],
                                                    )
            depth_encoder = RecurrentDepthBackbone(depth_backbone, env.cfg).to(self.device)
            depth_actor = deepcopy(actor_critic.actor)
        else:
            depth_encoder = None
            depth_actor = None

        # Create algorithm
        self.alg_cfg['k_value'] = self.env.cost_k_values # 将环境的 cost_k_values（可能是约束相关的参数）添加到算法配置中。
        alg_class = eval(self.cfg["algorithm_class_name"]) # 从配置中获取算法类名称（比如 "PPO"），用 eval 转换为类对象。
        # 创建算法实例
        self.alg = alg_class(actor_critic, 
                                  depth_encoder, self.depth_encoder_cfg, depth_actor,
                                  device=self.device,
                                  **self.alg_cfg)
        self.num_steps_per_env = self.cfg["num_steps_per_env"] # # 每个环境的步数
        self.save_interval = self.cfg["save_interval"] # # 保存模型的间隔
        self.dagger_update_freq = self.alg_cfg["dagger_update_freq"] # Dagger 算法的更新频率（一种模仿学习方法）

        # 初始化算法的存储空间
        self.alg.init_storage(
            self.env.num_robots_per_env * self.env.num_envs,   # 环境数量
            self.num_steps_per_env,   # 每个环境的步数
            [self.env.num_totalhighobs],   # 观测空间维度（列表形式）。
            [None], # [self.env.num_privileged_obs],  # 特权观测维度。
            [3], # [self.env.num_actions], # 动作空间维度。
            [self.env.cfg.cost.num_costs], # 成本数量。
            self.env.cost_d_values_tensor # 成本相关的张量。
        )
        # Log
        self.log_dir = log_dir # 保存日志目录
        self.writer = None # TensorBoard 的写入器，初始为 None。
        self.tot_timesteps = 0 # 总时间步，初始为 0。
        self.tot_time = 0 # 总时间，初始为 0。
        self.current_learning_iteration = 0 # 当前学习迭代次数，初始为 0。

        self.env.reset() # 重置环境，准备开始训练。

        # Load policy
        print("Loading pretrained policy...")
        self.low_policy = torch.jit.load(os.path.join(ROOT_DIR, 'model.pt'))
        self.low_policy.half()
        self.low_policy.eval()
        self.low_policy = self.low_policy.to(self.device)
        print("Policy loaded successfully!\n")

        self.num_hist = self.env.cfg.env.history_len
        self.num_obs = 45
    
    # 定义学习方法，参数：
    # num_learning_iterations: 学习迭代次数。
    # init_at_random_ep_len: 是否在随机回合长度处初始化（默认 False）。
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        # initialize writer
        # 如果有日志目录且 writer 未初始化，创建 SummaryWriter，每 10 秒刷新一次日志。
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            
        # 作用: 如果指定随机回合长度初始化，用随机整数（最大为 max_episode_length）替换回合长度缓冲区。    
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf,
                                                             high=int(self.env.max_episode_length))

        # obs = self.env.get_observations() # 获取当前观测
        # privileged_obs = self.env.get_privileged_observations() # 获取特权观测
        ## get_high_observations returns the obs for a particular robot_id
        high_obs_full_r0,_,_ = self.env.get_high_observations(0)  ## Returns high_obs_full (obs+history) for robot 0
        high_obs_full_r1,_,_ = self.env.get_high_observations(1)  ## Returns high_obs_full (obs+history) for robot 1
        print(f'High level obs shape before added history: {high_obs_full_r0.shape}')

        # Combine
        obs = torch.cat((high_obs_full_r0, high_obs_full_r1), dim=0)  ## (num_robots_per_env * num_env, num_obs + history)  (20, 21 + 210)
        print(f'High level obs shape after added history: {obs.shape}')

        privileged_obs = None
        critic_obs = privileged_obs if privileged_obs is not None else obs # 如果有特权观测用它，否则用普通观测
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device) # 将 obs 和 critic_obs 移动到指定设备。

        low_obs_r0, _, _ = self.env.get_observations_for_robot(0)  ## Shape(num_env, num_obs*history_len+1)  (10,495)
        low_obs_r1, _, _ = self.env.get_observations_for_robot(1)
        low_obs = torch.cat((low_obs_r0, low_obs_r1)).to(self.device)  ## (num_robots_per_env * num_env, num_obs*history_len+1)  (20, 495)

        command_3 = torch.zeros((self.env.num_envs, 1)).to(self.device) # command_volicities[3] (heading) is not used here  ## Reminder: Need to knwo what's this for here
        
        # infos: 创建一个空字典，用于存储额外信息。
        # 如果启用了深度编码器，将深度缓冲区克隆并移动到设备，否则为 None。
        infos = {}
        infos["depth"] = self.env.depth_buffer.clone().to(self.device) if self.if_depth else None
        
        # 将演员-评论家模型设置为训练模式（比如启用 Dropout）。
        self.alg.actor_critic.train() # switch to train mode (for dropout for example)
 
        ep_infos = [] # 存储回合信息
        rewbuffer = deque(maxlen=100) # 奖励缓冲区，最多存 100 个。
        lenbuffer = deque(maxlen=100) # 回合长度缓冲区，最多存 100 个。
        successbuffer = deque(maxlen=100) # 成功率缓冲区，最多存 100 个。
        cur_reward_sum = torch.zeros(self.env.num_robots_per_env * self.env.num_envs, dtype=torch.float, device=self.device) # 当前奖励和，初始化为零向量。 (English: current reward sum, initialized as zero vector.)
        cur_episode_length = torch.zeros(self.env.num_robots_per_env * self.env.num_envs, dtype=torch.float, device=self.device) # 当前回合长度，初始化为零向量。 (English: current episode length, initialized as zero vector.)
        cur_success = torch.zeros(self.env.num_robots_per_env * self.env.num_envs, dtype=torch.long, device=self.device) # 当前回合是否成功。
        
        # Per-environment success tracking for curriculum
        env_success_counts = torch.zeros(self.env.num_envs, dtype=torch.long, device=self.device)
        env_episode_counts = torch.zeros(self.env.num_envs, dtype=torch.long, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations # 计算总迭代次数。
        # self.act_shed,self.imi_shed,self.lag_shed = hard_phase_schedualer(max_iters=tot_iter,
        #             phase1_end=self.phase1_end)

        # imitation_mode
        if self.alg.actor_critic.imi_flag and self.cfg['resume']: 
            self.alg.actor_critic.imitation_mode()
        
        # 开始学习循环，从当前迭代到总迭代次数。  (English: Start learning loop, from current iteration to total iterations.)  
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode(): # torch.inference_mode(): 禁用梯度计算（节省内存，加速推理）。
                for i in range(self.num_steps_per_env): # 循环 num_steps_per_env 次：

                    high_actions = self.alg.act(obs, critic_obs, infos) # actions
                    
                    #Get the low actions from high actions and low observations
                    self.env.robot_commands[0] = torch.cat((high_actions[:self.env.num_envs, :], command_3), dim=1) #First Robot
                    self.env.robot_commands[1] = torch.cat((high_actions[self.env.num_envs:, :], command_3), dim=1) #second Robot
                    
                    low_obs = low_obs.to(self.device)
                    low_obs_current_r0 = low_obs.half()[:self.env.num_envs, :self.num_obs] #First Robot
                    low_obs_current_r1 = low_obs.half()[self.env.num_envs:, :self.num_obs] #second Robot
                    low_obs_hist_r0 = low_obs.half()[:self.env.num_envs, -self.num_hist * self.num_obs:].view(-1, self.num_hist, self.num_obs) #3D history of low obs
                    low_obs_hist_r1 = low_obs.half()[self.env.num_envs:, -self.num_hist * self.num_obs:].view(-1, self.num_hist, self.num_obs)


                    with torch.no_grad():
                        actions_robot0 = self.low_policy(low_obs_current_r0, low_obs_hist_r0)
                        actions_robot1 = self.low_policy(low_obs_current_r1, low_obs_hist_r1)
                    low_actions_dict = {0: actions_robot0, 1: actions_robot1}
                    
                    # 执行动作，获取新观测、特权观测、奖励、成本、完成标志和信息。 (English: Execute actions to get new observations, privileged observations, rewards, costs, done flags, and infos.)

                    
                    #TODO: (second priority: remove COST)
                    # actions here should be dict // return self.robot_low_obs_buf, None, self.rew_buf, self.cost_buf, self.reset_buf, self.extras, self.robot_high_obs_buf, self.highrew_buf
                    ## Dict, None, 
                    low_obs, low_privileged_obs, low_rewards, costs,dones, infos, high_obs, rewards = self.env.step(low_actions_dict)  # obs has changed to next_obs !! if done obs has been reset
                    low_obs = torch.cat((low_obs[0], low_obs[1]), dim=0)
                    #TODO: Probably will have bugs about costs dimension
                    #TODO: make obs and rew tensor instead of dict

                    obs = torch.cat((high_obs[0], high_obs[1]), dim=0)
                    obs = obs.to(self.device)

                    #+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                    # Split high obs into current obs and history for both robots (Not needed anymore because high_obs from env is same)
                    # high_obs_current_r0 = obs.half()[:self.env.num_envs, :self.env.num_totalhighobs] #First Robot
                    # high_obs_current_r1 = obs.half()[self.env.num_envs:, :self.env.num_totalhighobs] #second Robot
                    # tempt_hist_r0 = obs.half()[:self.env.num_envs, self.env.num_totalhighobs:] #First Robot
                    # tempt_hist_r1 = obs.half()[self.env.num_envs:, self.env.num_totalhighobs:] #second Robot
                    #++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

                    #critic_obs = privileged_obs if privileged_obs is not None else obs # 更新 critic_obs。
                    critic_obs = obs

                    # 将所有数据移动到指定设备。(English: Move all data to the specified device.)
                    rewards = rewards.flatten()
                    low_obs, obs, critic_obs,rewards,costs,dones = low_obs.to(self.device), obs.to(self.device), critic_obs.to(self.device), rewards.to(self.device),costs.to(self.device),dones.to(self.device)
                    # 处理环境步进，存储数据等。 (English: Process environment step, store data, etc.)
                    repeated_costs = costs.repeat(self.env.num_robots_per_env, 1) # I think costs should be 0 tensors to disable costs completely
                    repeated_dones = dones.repeat(self.env.num_robots_per_env)  #dones is reset_buf in go3__env.py, so should be repeated here before being fed into the algorithm
                    self.alg.process_env_step(rewards,repeated_costs,repeated_dones, infos)

                    # 如果有日志目录：
                    if self.log_dir is not None:
                        # Book keeping
                        # 如果 infos 中有回合信息，添加到 ep_infos。
                        # 更新当前奖励和和回合长度。
                        if 'episode' in infos:
                            ep_infos.append(infos['episode'])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        cur_success += torch.tensor(self.env.success_buf.repeat(self.env.num_robots_per_env), device=self.device, dtype=torch.long)
                        new_ids = (dones > 0).nonzero(as_tuple=False) # new_ids: 找到已完成的回合。
                        # 将完成的回合的奖励和长度添加到缓冲区。
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist()) 
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()) 
                        successbuffer.extend(cur_success[new_ids][:, 0].cpu().numpy().tolist())
                        
                        # Track per-environment success for curriculum (map robot indices back to env indices)
                        env_ids_from_dones = new_ids % self.env.num_envs  # Get environment IDs (0 to num_envs-1)
                        for idx, env_id in enumerate(env_ids_from_dones):
                            env_id = env_id.item()
                            env_episode_counts[env_id] += 1
                            if cur_success[new_ids[idx]].item() > 0:
                                env_success_counts[env_id] += 1
                        
                        # 重置完成的回合的奖励和和长度。
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        cur_success[new_ids] = 0
                # 计算 rollout 时间。
                stop = time.time()
                collection_time = stop - start

                # Learning step
                # 更新开始时间。
                # 计算回报和成本回报。
                start = stop
                self.alg.compute_returns(critic_obs)
                self.alg.compute_cost_returns(critic_obs)

            #update k value for better expolration
            k_value = self.alg.update_k_value(it)
            
            # 更新算法，返回各种损失和观测批次的最小最大值。(Eng;lish: Update the algorithm, returning various losses and min/max of observation batches.)
            mean_value_loss,mean_cost_value_loss,mean_viol_loss,mean_surrogate_loss, mean_imitation_loss,obs_batch_min,obs_batch_max = self.alg.update()
            
            print(f'Success Rate: {self.env.success_counter.micro_avg()}')

            if it % 10 == 0:
                # Update target position curriculum based on per-environment success rate
                env_success_rates = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
                valid_envs = env_episode_counts > 0
                env_success_rates[valid_envs] = env_success_counts[valid_envs].float() / env_episode_counts[valid_envs].float()
                
                # Call curriculum update only for envs with success rate > 0.5
                good_performance = (env_success_rates > 0.5) & valid_envs
                update_env_ids = torch.arange(self.env.num_envs, device=self.device)[good_performance]
                if len(update_env_ids) > 0:
                    self.env._update_targetpos_curriculum(update_env_ids)
                    # Reset counters for updated environments
                    env_success_counts[good_performance] = 0
                    env_episode_counts[good_performance] = 0
            
            # 计算学习时间
            stop = time.time()
            learn_time = stop - start
            
            # 如果有日志目录，记录日志。
            # 如果到达保存间隔，保存模型。
            # 清空回合信息。
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it)))
            ep_infos.clear()

        self.current_learning_iteration += num_learning_iterations # 更新当前迭代次数。
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration))) # 保存最终模型。

    # 定义日志方法，参数：
    # locs: 局部变量字典。
    # width: 打印宽度。
    # pad: 填充宽度。
    #TODO Log the success rate and reward over episodes
    def log(self, locs, width=80, pad=35):
        '''
        更新总时间步。
        更新总时间。
        计算单次迭代时间。
        '''
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']

        '''
        如果有回合信息，计算每个键的均值，记录到 TensorBoard，并添加到 ep_string。
        '''
        ep_string = f''
        if locs['ep_infos']:
            for key in locs['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs['ep_infos']:
                    # handle scalar and zero dimensional tensor infos
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar('Episode/' + key, value, locs['it'])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        
        # 获取动作噪声标准差均值。
        mean_std = self.alg.actor_critic.get_std().mean()
        # 计算每秒帧数
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))
        # 将各种指标（损失、学习率、性能等）记录到 TensorBoard。
        self.writer.add_scalar('Loss/value_function', locs['mean_value_loss'], locs['it'])
        self.writer.add_scalar('Loss/cost_value_function', locs['mean_cost_value_loss'], locs['it'])
        self.writer.add_scalar('Loss/surrogate', locs['mean_surrogate_loss'], locs['it'])
        self.writer.add_scalar('Loss/mean_viol_loss', locs['mean_viol_loss'], locs['it'])
        self.writer.add_scalar('Loss/mean_imitation_loss', locs['mean_imitation_loss'], locs['it'])
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])

        self.writer.add_scalar('Data/obs_max', locs['obs_batch_max'], locs['it'])
        self.writer.add_scalar('Data/obs_min', locs['obs_batch_min'], locs['it'])
        
        # 如果有奖励数据，记录平均奖励和回合长度。
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)
        
        # 如果有成功率数据，记录成功率。
        if len(locs['successbuffer']) > 0:
            success_rate = statistics.mean(locs['successbuffer'])
            self.writer.add_scalar('Train/success_rate', success_rate, locs['it'])
            self.writer.add_scalar('Train/success_rate/time', success_rate, self.tot_time)

        # 创建迭代进度字符串（加粗显示）
        str = f" \033[1m Learning iteration {locs['it']}/{self.current_learning_iteration + locs['num_learning_iterations']} \033[0m "

        # 根据是否有奖励数据，创建格式化的日志字符串。
        if len(locs['rewbuffer']) > 0:
            success_rate = statistics.mean(locs['successbuffer']) if len(locs['successbuffer']) > 0 else 0.0
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                              'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'cost value function loss:':>{pad}} {locs['mean_cost_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'viol loss:':>{pad}} {locs['mean_viol_loss']:.4f}\n"""

                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
                          f"""{'Success rate:':>{pad}} {success_rate:.2%}\n""")
        else:
            log_string = (f"""{'#' * width}\n"""
                          f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                              'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                          f"""{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"""
                          f"""{'cost value function loss:':>{pad}} {locs['mean_cost_value_loss']:.4f}\n"""
                          f"""{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"""
                          f"""{'viol loss:':>{pad}} {locs['mean_viol_loss']:.4f}\n"""

                          f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n""")
            #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
            #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        # 添加回合信息和总时间步、迭代时间等。
        # 打印日志字符串。
        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n""")
        print(log_string)

    def save(self, path, infos=None):
        '''
        创建状态字典，包含模型、优化器状态、迭代次数和额外信息。
        '''
        state_dict = {
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
            }
        '''
        如果启用了深度编码器，添加深度编码器和深度演员的状态。
保存状态字典到指定路径。
        '''
        if self.if_depth:
            state_dict['depth_encoder_state_dict'] = self.alg.depth_encoder.state_dict()
            state_dict['depth_actor_state_dict'] = self.alg.depth_actor.state_dict()
        torch.save(state_dict, path)

    def load(self, path, load_optimizer=True):
        # 打印加载信息。
        print("*" * 80)
        print("Loading model from {}...".format(path))
        loaded_dict = torch.load(path, map_location=self.device)  # 加载模型文件。
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict']) # 将模型状态加载到 actor_critic。
        self.alg.estimator.load_state_dict(loaded_dict['estimator_state_dict'])
        
        if self.if_depth: # 如果启用了深度编码器，尝试加载深度编码器状态，否则发出警告。
            if 'depth_encoder_state_dict' not in loaded_dict: 
                warnings.warn("'depth_encoder_state_dict' key does not exist, not loading depth encoder...")
            else:
                print("Saved depth encoder detected, loading...")
                self.alg.depth_encoder.load_state_dict(loaded_dict['depth_encoder_state_dict'])
            if 'depth_actor_state_dict' in loaded_dict:
                print("Saved depth actor detected, loading...")
                self.alg.depth_actor.load_state_dict(loaded_dict['depth_actor_state_dict'])
            else:
                print("No saved depth actor, Copying actor critic actor to depth actor...")
                self.alg.depth_actor.load_state_dict(self.alg.actor_critic.actor.state_dict())
        # 如果指定加载优化器，加载优化器状态。
        #    返回额外信息。
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
        # self.current_learning_iteration = loaded_dict['iter']
        print("*" * 80)
        return loaded_dict['infos']
    
    '''
    将模型设置为评估模式。
    如果指定设备，移动模型。
    返回推理动作函数。
    '''
    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
    
    '''
    将模型设置为评估模式。
    如果指定设备，移动模型。
    返回演员-评论家模型。
    '''
    def get_actor_critic(self, device=None):
        self.alg.actor_critic.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic
    
