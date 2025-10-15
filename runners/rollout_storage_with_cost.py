import torch
import numpy as np


def split_and_pad_trajectories(tensor, dones):
    """ Splits trajectories at done indices. Then concatenates them and padds with zeros up to the length og the longest trajectory.
    Returns masks corresponding to valid parts of the trajectories
    Example:
        Input: [ [a1, a2, a3, a4 | a5, a6],
                 [b1, b2 | b3, b4, b5 | b6]
                ]

        Output:[ [a1, a2, a3, a4], | [  [True, True, True, True],
                 [a5, a6, 0, 0],   |    [True, True, False, False],
                 [b1, b2, 0, 0],   |    [True, True, False, False],
                 [b3, b4, b5, 0],  |    [True, True, True, False],
                 [b6, 0, 0, 0]     |    [True, False, False, False],
                ]                  | ]

    Assumes that the inputy has the following dimension order: [time, number of envs, aditional dimensions]
    """
    dones = dones.clone()
    dones[-1] = 1
    # Permute the buffers to have order (num_envs, num_transitions_per_env, ...), for correct reshaping
    flat_dones = dones.transpose(1, 0).reshape(-1, 1)

    # Get length of trajectory by counting the number of successive not done elements
    done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero()[:, 0]))
    trajectory_lengths = done_indices[1:] - done_indices[:-1]
    trajectory_lengths_list = trajectory_lengths.tolist()
    # Extract the individual trajectories
    trajectories = torch.split(tensor.transpose(1, 0).flatten(0, 1), trajectory_lengths_list)
    padded_trajectories = torch.nn.utils.rnn.pad_sequence(trajectories)

    trajectory_masks = trajectory_lengths > torch.arange(0, tensor.shape[0], device=tensor.device).unsqueeze(1)
    return padded_trajectories, trajectory_masks


class RolloutStorageWithCost:
    class Transition:
        def __init__(self):
            self.observations = None
            self.critic_observations = None
            self.actions = None
            self.rewards = None
            self.costs = None
            self.dones = None
            self.values = None
            self.cost_values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.hidden_states = None

        def clear(self):
            self.__init__()

    def __init__(self, num_envs, num_transitions_per_env, obs_shape, privileged_obs_shape, actions_shape, cost_shape,cost_d_values,device='cpu'):

        self.device = device

        self.obs_shape = obs_shape
        self.cost_shape = cost_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape

        # print('obs_shape: ',obs_shape) #762
        # Core
        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device) #[24, 3096, 762]

        if privileged_obs_shape[0] is not None:
            self.privileged_observations = torch.zeros(num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device)
        else:
            self.privileged_observations = None
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.costs = torch.zeros(num_transitions_per_env, num_envs, *cost_shape, device=self.device)

        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # For PPO
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.cost_values = torch.zeros(num_transitions_per_env, num_envs, *cost_shape, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.cost_returns = torch.zeros(num_transitions_per_env, num_envs, *cost_shape, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.cost_advantages = torch.zeros(num_transitions_per_env, num_envs, *cost_shape, device=self.device)
        self.cost_violation = torch.zeros(num_transitions_per_env, num_envs, *cost_shape, device=self.device)
        self.cost_d_values = cost_d_values
    
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs

        # rnn
        self.saved_hidden_states_a = None
        self.saved_hidden_states_c = None

        self.step = 0

    def add_transitions(self, transition: Transition):
        '''
        Copies data from the transition object to the corresponding buffer at index self.step.
        Reshapes rewards, dones, and actions_log_prob to [num_envs, 1] using .view(-1, 1) to match buffer shapes.
        Handles privileged_observations only if initialized.
        '''
        if self.step >= self.num_transitions_per_env: # Check overflow: Ensures the buffer isn’t full (i.e., step < num_transitions_per_env).
            raise AssertionError("Rollout buffer overflow")
        # print("transition.observations.shape: ",transition.observations.shape)
        # print("self.observations.shape: ",self.observations.shape)
        self.observations[self.step].copy_(transition.observations)
        if self.privileged_observations is not None: self.privileged_observations[self.step].copy_(transition.critic_observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.costs[self.step].copy_(transition.costs)
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.cost_values[self.step].copy_(transition.cost_values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)

        self._save_hidden_states(transition.hidden_states)
        self.step += 1

    def _save_hidden_states(self, hidden_states):
        if hidden_states is None or hidden_states==(None, None):
            return
        # make a tuple out of GRU hidden state sto match the LSTM format
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)

        # initialize if needed 
        if self.saved_hidden_states_a is None:
            self.saved_hidden_states_a = [torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device) for i in range(len(hid_a))]
            self.saved_hidden_states_c = [torch.zeros(self.observations.shape[0], *hid_c[i].shape, device=self.device) for i in range(len(hid_c))]
        # copy the states
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])


    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam):
        '''
        Computes reward returns and advantages using GAE.
        Parameters:
            last_values: Value estimates for the final state.
            gamma: Discount factor (e.g., 0.99).
            lam: GAE parameter (e.g., 0.95).
        '''
        advantage = 0
        # Iterates backward over steps. 
        for step in reversed(range(self.num_transitions_per_env)): 
            
            # next_values: Uses last_values for the last step, else values[step+1].
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            
            # next_is_not_terminal: 1 - dones (0 if done, 1 if not).
            next_is_not_terminal = 1.0 - self.dones[step].float()
            
            # delta: TD error = reward + gamma * next_value * (1-done) - value.
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            
            # advantage: GAE update = delta + gamma * lam * (1-done) * previous_advantage.
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            
            # final returns: advantage + value.
            self.returns[step] = advantage + self.values[step]

        # Compute and normalize the advantages
        # Compute advantages: returns - values.
        # Normalize: Subtracts mean and divides by standard deviation (with 1e-8 for numerical stability).
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)
    
    def compute_cost_returns(self, last_values, gamma, lam):
        
        # Similar to compute_returns, but for costs.
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.cost_values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.costs[step] + next_is_not_terminal * gamma * next_values - self.cost_values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.cost_returns[step] = advantage + self.cost_values[step]

        # cost volation
        #self.cost_violation =  (1-self.gamma)*(self.cost_returns - self.d_values.view(1,1,-1))
        #cancel d values or epsilon, treat them as 0
        ##self.cost_violation =  (1-gamma)*self.cost_returns
        # Compute and normalize the advantages
        
        # Cost advantages: cost_returns - cost_values, normalized per cost dimension.
        self.cost_advantages = self.cost_returns - self.cost_values
        cost_adv_mean = self.cost_advantages.view(self.num_envs*self.num_transitions_per_env,-1).mean(0)
        cost_adv_std = self.cost_advantages.view(self.num_envs*self.num_transitions_per_env,-1).std(0)
        # Normalized cost related
        self.cost_advantages = (self.cost_advantages - cost_adv_mean.view(1,1,-1)) / (cost_adv_std.view(1,1,-1) + 1e-8)
        # self.cost_violation = ((1.-gamma)*self.cost_returns + cost_adv_mean.view(1,1,-1)) / (cost_adv_std.view(1,1,-1) + 1e-8)
        # Cost violation: Computes normalized violation as (1-gamma)*(cost_returns - cost_d_values) + mean / std.
        # Note: cost_d_values is a threshold for acceptable costs; violations guide constraint optimization.
        self.cost_violation = ((1.-gamma)*(self.cost_returns - self.cost_d_values) + cost_adv_mean.view(1,1,-1)) / (cost_adv_std.view(1,1,-1) + 1e-8)


    def get_statistics(self):
        '''
        Purpose: Computes average trajectory length and reward.
        Logic: Similar to split_and_pad_trajectories, finds trajectory lengths by identifying done indices.
        Returns: Mean trajectory length and mean reward.
        '''
        done = self.dones
        done[-1] = 1
        flat_dones = done.permute(1, 0, 2).reshape(-1, 1)
        done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero(as_tuple=False)[:, 0]))
        trajectory_lengths = (done_indices[1:] - done_indices[:-1])
        return trajectory_lengths.float().mean(), self.rewards.mean()

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        '''
        Generates mini-batches for non-recurrent PPO training.
        Parameters:
                num_mini_batches: Number of mini-batches per epoch.
                num_epochs: Number of passes over the data.
        
        '''
            
            
            
        batch_size = self.num_envs * self.num_transitions_per_env # batch_size: Total number of transitions (num_envs * num_transitions).
        mini_batch_size = batch_size // num_mini_batches # mini_batch_size: Size of each mini-batch.
        indices = torch.randperm(num_mini_batches*mini_batch_size, requires_grad=False, device=self.device) # indices: Random permutation of indices for shuffling.

        
        # Flatten tensors: Converts buffers to shape [batch_size, ...] for indexing.
        observations = self.observations.flatten(0, 1)
        if self.privileged_observations is not None:
            critic_observations = self.privileged_observations.flatten(0, 1)
        else:
            critic_observations = observations
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        cost_values = self.cost_values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        cost_returns = self.cost_returns.flatten(0, 1)
        cost_violation = self.cost_violation.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        cost_advantages = self.cost_advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        for epoch in range(num_epochs):
            for i in range(num_mini_batches):

                start = i*mini_batch_size
                end = (i+1)*mini_batch_size
                batch_idx = indices[start:end]

                obs_batch = observations[batch_idx]
                critic_observations_batch = critic_observations[batch_idx]
                actions_batch = actions[batch_idx]
                target_values_batch = values[batch_idx]
                target_cost_values_batch = cost_values[batch_idx]
                returns_batch = returns[batch_idx]
                cost_returns_batch = cost_returns[batch_idx]
                cost_violation_batch = cost_violation[batch_idx]
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]
                advantages_batch = advantages[batch_idx]
                cost_advantages_batch = cost_advantages[batch_idx]
                old_mu_batch = old_mu[batch_idx]
                old_sigma_batch = old_sigma[batch_idx]

                
                yield obs_batch, critic_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, \
                    old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (None, None), None,\
                    target_cost_values_batch,cost_advantages_batch,cost_returns_batch,cost_violation_batch

    # for RNNs only
    def reccurent_mini_batch_generator(self, num_mini_batches, num_epochs=8):

        padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(self.observations, self.dones)
        if self.privileged_observations is not None: 
            padded_critic_obs_trajectories, _ = split_and_pad_trajectories(self.privileged_observations, self.dones)
        else: 
            padded_critic_obs_trajectories = padded_obs_trajectories

        mini_batch_size = self.num_envs // num_mini_batches
        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start = i*mini_batch_size
                stop = (i+1)*mini_batch_size

                dones = self.dones.squeeze(-1)  
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)
                last_was_done[1:] = dones[:-1]
                last_was_done[0] = True
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size
                
                masks_batch = trajectory_masks[:, first_traj:last_traj]
                obs_batch = padded_obs_trajectories[:, first_traj:last_traj]
                critic_obs_batch = padded_critic_obs_trajectories[:, first_traj:last_traj]

                actions_batch = self.actions[:, start:stop]
                old_mu_batch = self.mu[:, start:stop]
                old_sigma_batch = self.sigma[:, start:stop]
                returns_batch = self.returns[:, start:stop]
                cost_returns_batch = self.cost_returns[:,start:stop]
                cost_violation_batch = self.cost_violation[:, start:stop]
                advantages_batch = self.advantages[:, start:stop] 
                cost_advantage_batch = self.cost_advantages[:,start:stop]
                values_batch = self.values[:, start:stop]
                cost_values_batch = self.cost_values[:, start:stop]
                old_actions_log_prob_batch = self.actions_log_prob[:, start:stop]

                # reshape to [num_envs, time, num layers, hidden dim] (original shape: [time, num_layers, num_envs, hidden_dim])
                # then take only time steps after dones (flattens num envs and time dimensions),
                # take a batch of trajectories and finally reshape back to [num_layers, batch, hidden_dim]
                last_was_done = last_was_done.permute(1, 0)
                hid_a_batch = [ saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj].transpose(1, 0).contiguous()
                                for saved_hidden_states in self.saved_hidden_states_a ] 
                hid_c_batch = [ saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj].transpose(1, 0).contiguous()
                                for saved_hidden_states in self.saved_hidden_states_c ]
                # remove the tuple for GRU
                hid_a_batch = hid_a_batch[0] if len(hid_a_batch)==1 else hid_a_batch
                hid_c_batch = hid_c_batch[0] if len(hid_c_batch)==1 else hid_a_batch

                yield obs_batch, critic_obs_batch, actions_batch, values_batch, advantages_batch, returns_batch, \
                       old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (hid_a_batch, hid_c_batch), masks_batch,\
                       cost_values_batch,cost_advantage_batch,cost_returns_batch,cost_violation_batch
                
                first_traj = last_traj