import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from modules.actor_critic import ActorCriticBarlowTwins
from runners.rollout_storage_with_cost import RolloutStorageWithCost


class NP3O:
    actor_critic: ActorCriticBarlowTwins # 核心组件是 ActorCritic 模型，这里指定ActorCriticTransBarlowTwins (core component is ActorCritic model, here specified as ActorCriticTransBarlowTwins)
    # 构造函数接收大量算法参数  (# The constructor receives a large number of algorithm parameters)
    def __init__(self,
                 actor_critic,
                 depth_encoder,
                 depth_encoder_paras,
                 depth_actor,
                 k_value,
                 num_learning_epochs=1,
                 num_mini_batches=1,
                 clip_param=0.2,
                 gamma=0.998,
                 lam=0.95,
                 value_loss_coef=1.0,
                 cost_value_loss_coef=0.0, 
                 cost_viol_loss_coef=0.0, #Cost coefs set to 0 to disable cost loss
                 entropy_coef=0.01,
                 learning_rate=1e-3,
                 max_grad_norm=1.0,
                 use_clipped_value_loss=True,
                 schedule="fixed",
                 desired_kl=0.01,
                 device='cpu',
                 dagger_update_freq=20,
                 priv_reg_coef_schedual = [0, 0, 0],
                 **kwargs
                 ):


        self.device = device # 将传入的设备（CPU或GPU）保存到对象属性。 (Save the passed device (CPU or GPU) to the object attribute.)
        self.desired_kl = desired_kl # 保存期望的KL散度。 (desired KL divergence)
        self.schedule = schedule # 保存学习率调度策略。 (Learning rate scheduling strategy.)
        self.learning_rate = learning_rate # 保存学习率。 (Learning rate.)

        # PPO components
        self.actor_critic = actor_critic # 将传入的actor_critic对象保存。 ( Save the passed actor_critic object. )
        self.actor_critic.to(self.device) # 将模型移动到指定设备（比如从CPU移到GPU）。( Move the model to the specified device (e.g., from CPU to GPU). )
        self.storage = None # initialized later # 存储对象先设为None，稍后初始化。
        # self.optimizer = optim.Adam(...): 创建一个Adam优化器，用于更新actor_critic的参数。
        #   self.actor_critic.parameters(): 获取模型的所有可训练参数。
        #   lr=learning_rate: 设置优化器的学习率。
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)

        # 检查actor_critic是否有imitation_learning_loss方法（模仿学习损失）； 检查actor_critic是否有属性imi_flag且为True。(note if the actor_critic has an imitation_learning_loss method; check if actor_critic has attribute imi_flag and it is True.)
        if hasattr(self.actor_critic, 'imitation_learning_loss') and self.actor_critic.imi_flag:
            self.imi_flag = True
            # self.imitation_optimizer = optim.Adam(self.actor_critic.parameters(), lr=1e-3)
            print('running with imi loss on')
        else:
            self.imi_flag = False
            print('running with imi loss off')

        self.imi_weight = 1 # 设置模仿学习的权重为1（稍后可调整）。 (Set the weight for imitation learning to 1 (can be adjusted later).)

        # self.imitation_params_list = list(self.actor_critic.actor_student_backbone.parameters())
        # self.imitation_optimizer = optim.Adam(self.imitation_params_list, lr=3e-4)
        self.transition = RolloutStorageWithCost.Transition() # 创建一个Transition对象，用于临时存储一步的交互数据（动作、奖励等）。

        # PPO parameters 将传入的参数保存到对象属性，比如clip_param、gamma等，这些在训练中会用到。
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.cost_value_loss_coef = cost_value_loss_coef
        self.cost_viol_loss_coef = cost_viol_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.k_value = k_value

        # 设置子步数，默认1
        self.substeps = 1

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape,cost_shape,cost_d_values):
        '''
            初始化存储
        '''
        self.storage = RolloutStorageWithCost(num_envs, num_transitions_per_env, actor_obs_shape,  critic_obs_shape, action_shape,cost_shape,cost_d_values,self.device)


    
    # 动作选择
    def act(self, obs, critic_obs, info):
        '''
            根据观测选择动作。
            参数:
                obs: Actor的输入观测。
                critic_obs: Critic的输入观测。
                info: 额外信息（这里未使用）。

            
        '''
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        self.transition.actions = self.actor_critic.act(obs).detach() # 用Actor生成动作（这里是从distribution里面sample的），并脱离计算图（.detach()）。 注意这里是用的act_teacher,代码上来看是纯pripro(包括历史的pripro)
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach() # 用Critic评估状态价值。这里才用到了地形等特权信息。
        self.transition.cost_values = self.actor_critic.evaluate_cost(critic_obs).detach() # 评估成本价值。
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach() # 计算动作的对数概率。
        self.transition.action_mean = self.actor_critic.action_mean.detach() # 保存动作分布的均值。
        self.transition.action_sigma = self.actor_critic.action_std.detach() # 保存动作分布的标准差。
        # 保存输入的观测。
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs

        return self.transition.actions
    
    def process_env_step(self, rewards, costs, dones, infos):
        '''
            处理环境返回的数据。
                参数:
                    rewards: 奖励。
                    costs: 成本。
                    dones: 是否结束。
                    infos: 额外信息。
        '''
        self.transition.rewards = rewards.clone()
        self.transition.costs = costs.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            """
            print(infos['time_outs'].shape)
            print(infos['time_outs'].unsqueeze(1).shape)
            print(self.transition.values.shape)
            print(self.transition.rewards.shape)
            """
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)
            self.transition.costs += self.gamma * (self.transition.costs * infos['time_outs'].unsqueeze(1).to(self.device))
        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
    
    def compute_returns(self, last_critic_obs):
        last_values= self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def compute_cost_returns(self, obs):
        last_cost_values = self.actor_critic.evaluate_cost(obs).detach()
        self.storage.compute_cost_returns(last_cost_values,self.gamma,self.lam)

    # def compute_surrogate_loss(self,actions_log_prob_batch,old_actions_log_prob_batch,advantages_batch):
    #     '''
    #         计算PPO的代理损失
    #         参数:
    #             actions_log_prob_batch: 当前动作的对数概率。
    #             old_actions_log_prob_batch: 旧策略的动作对数概率。
    #             advantages_batch: 优势（预期收益）。
    #     '''
    #     ratio = torch.exp(actions_log_prob_batch.reshape(-1) - torch.squeeze(old_actions_log_prob_batch)) # 计算新旧策略的比率。
    #     surrogate = -torch.squeeze(advantages_batch) * ratio # 计算未裁剪的损失
    #     surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
    #                                                                            1.0 + self.clip_param) # 计算裁剪后的损失（限制更新幅度）。
    #     surrogate_loss = torch.max(surrogate, surrogate_clipped).mean() # 取两者最大值并求均值。
    #     return surrogate_loss

    def compute_surrogate_loss(self, actions_log_prob_batch, 
                            old_actions_log_prob_batch, advantages_batch):
        
        # Flatten everything to [batch_size] explicitly
        log_prob_new = actions_log_prob_batch.reshape(-1)
        log_prob_old = old_actions_log_prob_batch.reshape(-1)
        advantages   = advantages_batch.reshape(-1)
        
        ratio = torch.exp(log_prob_new - log_prob_old)
        
        surrogate         = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(
            ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
        return surrogate_loss
    
    def compute_cost_surrogate_loss(self,actions_log_prob_batch,old_actions_log_prob_batch,cost_advantages_batch):
        '''
            与上一个类似: 但针对成本优势，计算成本相关的代理损失。
        '''
        # cost_advantages_batch : batch_size,num_type_costs
        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        # (batch_size,num_type_costs) * (batch_size,1) = (batch_size,num_type_costs)
        surrogate = cost_advantages_batch*ratio.view(-1,1)
        surrogate_clipped = cost_advantages_batch*torch.clamp(ratio.view(-1,1), 1.0 - self.clip_param,1.0 + self.clip_param)
        # num_type_costs
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean(0)
        return surrogate_loss
    
    # def compute_value_loss(self,target_values_batch,value_batch,returns_batch):
    #     '''
    #     目标: 让Critic预测的价值接近实际回报。
    #     过程: 如果启用裁剪，使用裁剪后的损失；否则用均方误差。
    #     '''
    #     # Value function loss
    #     if self.use_clipped_value_loss:
    #         value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
    #                                                                                         self.clip_param)
    #         value_losses = (value_batch - returns_batch).pow(2)
    #         value_losses_clipped = (value_clipped - returns_batch).pow(2)
    #         value_loss = torch.max(value_losses, value_losses_clipped).mean()
    #     else:
    #         value_loss = (returns_batch - value_batch).pow(2).mean()
    #     return value_loss

    def compute_value_loss(self, target_values_batch, value_batch, returns_batch):
    
        target_values = target_values_batch.reshape(-1)
        values        = value_batch.reshape(-1)
        returns       = returns_batch.reshape(-1)
        
        if self.use_clipped_value_loss:
            value_clipped = target_values + (values - target_values).clamp(
                -self.clip_param, self.clip_param
            )
            value_losses         = (values - returns).pow(2)
            value_losses_clipped = (value_clipped - returns).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            value_loss = (returns - values).pow(2).mean()
        
        return value_loss
    
    def update_k_value(self,i):
        '''
        作用: 动态调整k_value，可能是控制成本损失的权重。
        过程: 随迭代次数i缓慢增加，但不超过1。
        '''
        self.k_value = torch.min(torch.ones_like(self.k_value),self.k_value*(1.0004**i))
        return self.k_value
    
    def compute_viol(self,actions_log_prob_batch,old_actions_log_prob_batch,cost_advantages_batch,cost_volation_batch):
        '''
        目标: 计算成本违反的损失。
        过程: 结合代理损失和违反项，用ReLU确保非负，再加权求和。
        '''
        # compute cliped cost advantage
        cost_surrogate_loss = self.compute_cost_surrogate_loss(actions_log_prob_batch=actions_log_prob_batch,
                                                          old_actions_log_prob_batch=old_actions_log_prob_batch,
                                                          cost_advantages_batch=cost_advantages_batch)
        # compute the violation term,d_values :(num_type_costs)
        # cost_volation = (1-self.gamma)*(torch.squeeze(cost_returns_batch).mean() - self.d_values)
        cost_volation_loss = cost_volation_batch.mean()
        # combine the result
        cost_loss = cost_surrogate_loss + cost_volation_loss
        # do max and sum over
        #cost_loss = self.k_value*torch.sum(F.relu(cost_loss))
        cost_loss = torch.sum(self.k_value*F.relu(cost_loss))
        return cost_loss

    def update(self):
        
        
        
        '''
        定义了一些变量来记录平均损失，比如mean_value_loss是价值损失，mean_cost_value_loss是成本价值损失。
        obs_batch_max和obs_batch_min记录输入状态的最大和最小值，可能用来检查数据范围。
        '''
        mean_value_loss = 0
        mean_cost_value_loss = 0
        mean_viol_loss = 0
        mean_surrogate_loss = 0
        mean_imitation_loss = 0
        obs_batch_max = -math.inf
        obs_batch_min = math.inf
        
        '''
        self.storage里存了智能体和环境互动时收集的数据（状态、动作、奖励等）。
        如果模型是循环的（比如RNN，适合处理序列数据），用reccurent_mini_batch_generator生成小份数据。
        如果是普通模型，用mini_batch_generator。
        num_mini_batches是每轮分几批，num_learning_epochs是训练几轮。
        '''
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        
        for obs_batch, critic_obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch, target_cost_values_batch,cost_advantages_batch,cost_returns_batch,cost_violation_batch in generator:
                

                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0]) # match distribution dimension
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch) 
                value_batch = self.actor_critic.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                cost_value_batch = self.actor_critic.evaluate_cost(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy
                
                '''
                调整学习率：
                    kl计算新旧策略的差异（KL散度）。
                    如果差异太大（> desired_kl * 2），减小学习率，慢点学。
                    如果差异太小（< desired_kl / 2），增大学习率，快点学。
                    更新优化器的学习率。
                '''
                # KL
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)

                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        
                        for param_group in self.optimizer.param_groups:
                            param_group['lr'] = self.learning_rate

                # PPO的核心，用新旧策略概率和优势计算一个损失，指导Actor改进。
                surrogate_loss = self.compute_surrogate_loss(actions_log_prob_batch=actions_log_prob_batch,
                                                         old_actions_log_prob_batch=old_actions_log_prob_batch,
                                                         advantages_batch=advantages_batch)

                # Cost voilation: 控制成本，确保不超过某个限制。
                viol_loss = self.compute_viol(actions_log_prob_batch=actions_log_prob_batch,
                                old_actions_log_prob_batch=old_actions_log_prob_batch,
                                cost_advantages_batch=cost_advantages_batch,
                                cost_volation_batch=cost_violation_batch)
                
                # value function loss and  Cost value function loss
                '''
                价值损失：
                    让Critic的预测（value_batch）接近实际回报（returns_batch）。
                    成本价值损失类似，但针对成本。
                '''
                value_loss = self.compute_value_loss(target_values_batch=target_values_batch,
                                        value_batch=value_batch,
                                        returns_batch=returns_batch)
                cost_value_loss = self.compute_value_loss(target_values_batch=target_cost_values_batch,
                                                        value_batch=cost_value_batch,
                                                        returns_batch=cost_returns_batch)

                main_loss = surrogate_loss + self.cost_viol_loss_coef * viol_loss 
                combine_value_loss = self.cost_value_loss_coef * cost_value_loss + self.value_loss_coef * value_loss
                entropy_loss = - self.entropy_coef * entropy_batch.mean()

                # 如果imi_flag为真，算模仿损失（模仿专家行为），加到总损失里。
                if self.imi_flag:
                    imitation_loss = self.actor_critic.imitation_learning_loss(obs_batch,self.imi_weight)

                    loss = main_loss + combine_value_loss + entropy_loss + imitation_loss
                else:
                    loss = main_loss + combine_value_loss + entropy_loss


                ''''
                更新模型：
                    清零梯度。
                    计算总损失的梯度。
                    限制梯度大小（防止变化太大）。
                    更新模型参数。
                '''
                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                
                # 把每种损失加到对应的变量里
                mean_value_loss += value_loss.item()
                mean_cost_value_loss += cost_value_loss.item()
                mean_viol_loss += viol_loss.item()
                mean_surrogate_loss += surrogate_loss.item()

                # 更新状态范围：
                # 记录这批状态的最大和最小值。
                current_max = obs_batch.max().item()
                current_min = obs_batch.min().item()
                if current_max > obs_batch_max:
                    obs_batch_max = current_max
                if current_min < obs_batch_min:
                    obs_batch_min = current_min
                if self.imi_flag:
                    mean_imitation_loss += imitation_loss.item()
                else:
                    mean_imitation_loss += 0

        # 把累加的损失除以更新次数，得到平均值。
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_cost_value_loss /= num_updates
        mean_viol_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_imitation_loss /= num_updates#*self.substeps

        self.storage.clear()
   
        return mean_value_loss,mean_cost_value_loss,mean_viol_loss,mean_surrogate_loss,mean_imitation_loss,obs_batch_min,obs_batch_max
    
    def update_depth_actor(self, actions_student_batch, actions_teacher_batch):
        if self.if_depth:
            depth_actor_loss = (actions_teacher_batch.detach() - actions_student_batch).norm(p=2, dim=1).mean()
            self.depth_actor_optimizer.zero_grad()
            depth_actor_loss.backward()
            nn.utils.clip_grad_norm_(self.depth_actor.parameters(), self.max_grad_norm)
            self.depth_actor_optimizer.step()
            return depth_actor_loss.item()