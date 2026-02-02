import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from modules.utils import get_activation, mlp_factory, EmpiricalNormalization  ## StateHistoryEncoder is another thing which is not being used here but maybe used later 
from configs.config import Go2Config



'''
This was being used in the previous version of the code (the one Shaohang gave us)

def mlp_batchnorm_factory(activation, input_dims, out_dims, hidden_dims,last_act=False,bias=True):
    layers = []
    layers.append(nn.Linear(input_dims, hidden_dims[0],bias=bias))
    layers.append(nn.BatchNorm1d(hidden_dims[0]))
    layers.append(activation)
    for l in range(len(hidden_dims)-1):
        layers.append(nn.Linear(hidden_dims[l], hidden_dims[l + 1],bias=bias))
        layers.append(nn.BatchNorm1d(hidden_dims[l + 1]))
        layers.append(activation)

    if out_dims:
        layers.append(nn.Linear(hidden_dims[-1], out_dims,bias=bias))
    if last_act:
        layers.append(activation)

    return layers



'''

class HighLevelActor(nn.Module):
    '''
    High level actor for generating output commands velocity for each robot.
    obs_dim: high level observation dimension
    num_robots: number of robots in an environment
    num_actiions: number of action dimensions
    actor_hidden_dims: list of hidden layer dimensions for the actor network
    activation: activation function for hidden layers
    device: torch device 'cuda' or 'cpu'
    '''
    super(HighLevelActor, self).__init__()


    self.obs_dim = obs_dim
    self.num_robots = num_robots
    self.num_actions = num_actions
    self.device = device
    activation_fn = get_activation(activation)

    ## Tota; input dimension
    total_input_dim = obs_dim*num_robots + 3

    ## Simple MLP architecture
    layers = []
    prev_dim = total_input_dim

    for hidden_dim in actor_hidden_dims:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(activation_fn)
        layers.append(nn.LayerNorm(hidden_dim))
        prev_dim = hidden_dim

    layers.append(nn.Linear(prev_dim, num_actions*num_robots))
    self.network = nn.Sequential(*layers).to(device)

    ## Normalizer for observations
    self.normalizer = EmpiricalNormalization(shape = total_input_dim, device=self.device)

    # Action standard deviation (learnable)
    self.log_std = nn.Parameter(torch.zeros(num_actions*num_robots, device=self.device))


    def normalize(self, obs_dict, payload_state=None):
        """
        Combine and normalize observations from both robots.
        
        Args:
            obs_dict: {robot_id: [batch_size, obs_dim]}
            payload_state: [batch_size, 3] (optional)
        """
        batch_size = list(obs_dict.values())[0].shape[0]
        
        # Combine robot observations
        combined = torch.cat([obs_dict[0], obs_dict[1]], dim=-1)
        
        # Add payload state if provided
        if payload_state is not None:
            combined = torch.cat([combined, payload_state], dim=-1)
        
        # Normalize
        normalized = self.normalizer(combined)
        return normalized
    

    def forward(self, obs_dict, payload_state=None):
        """
        Forward pass: returns action distribution parameters.
        
        Returns:
            mean: [batch_size, num_robots * num_actions]
            std: [batch_size, num_robots * num_actions]
        """
        # Normalize input
        normalized_input = self.normalize(obs_dict, payload_state)
        
        # Get mean from network
        mean = self.network(normalized_input)
        
        # Standard deviation (exp to ensure positivity)
        std = torch.exp(self.log_std).unsqueeze(0).expand(mean.shape[0], -1)
        
        return mean, std




