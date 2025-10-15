import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import math 
'''
Some notes:
        1) PyTorch 的 nn.Linear 层本质上只对输入的​​最后一个维度​​进行计算，前面的所有维度都被视为“批量维度”。具体规则如下：
            ​​定义时的 input_size​​：只指定最后一个维度的大小（即特征维度）。
            ​​实际输入​​：可以是任意形状 (..., input_size)，其中 ... 表示任意数量的额外维度。
'''




class Config:
    def __init__(self):
        self.n_obs = 45
        self.block_size = 9
        self.n_action = 45+3
        self.n_layer: int = 4
        self.n_head: int = 4
        self.n_embd: int = 32
        self.dropout: float = 0.0
        self.bias: bool = True


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 2 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(2 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x
                
class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Arguments:
            x: Tensor, shape ``[seq_len, batch_size, embedding_dim]``
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)
            
class StateCausalClsTransformer(nn.Module):
    '''
    数据流动过程
        输入形状：(batch_size, num_hist=5, num_prop=45)
        通过嵌入层扩展维度：45 -> 32
        添加CLS Token（从最后帧提取3个特征）
        经过4层Transformer Block
        取CLS位置的特征作为输出
    '''
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        # obs embedding
        self.embedding = nn.Sequential(
            nn.Linear(config.n_obs, config.n_embd),
            nn.GELU(),
            nn.Linear(config.n_embd, config.n_embd)
        )
        # transformer 
        self.transformer = nn.ModuleDict(dict(
            wpe = PositionalEncoding(config.n_embd,dropout=0.0),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        # mlp
        self.mlp_head = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd),
            nn.GELU(),
            nn.Linear(config.n_embd, config.n_action)
        )

        # cls token
        self.cls_embedding = nn.Linear(3,config.n_embd)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, obs_history):

        # get embedding 
        tok_emb = self.embedding(obs_history)
        # get cls token
        cls_token = self.cls_embedding(obs_history[:,-1,6:9])
        # combine token emb 
        tok_emb = torch.cat([
                tok_emb,
                cls_token.unsqueeze(1)
            ], dim=1)

        x = self.transformer.wpe(tok_emb.permute(1,0,2))
        x = x.permute(1,0,2)
        x = self.transformer.drop(tok_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        x = self.mlp_head(x[:,-1,:])

        return x


                
class TransMlpBarlowTwinsActor(nn.Module):
    '''
    这个模型是一个结合了Transformer和Barlow Twins自监督学习的动作生成器，主要用于强化学习场景。主要包含三大模块：
        ​​Transformer编码器​​：处理历史观测序列
        ​​MLP编码器​​：处理当前观测
        ​​Actor网络​​：综合潜在特征生成动作
    输入：
        num_prop		        单帧观测数据的维度
        num_hist		        使用的历史帧数
        num_actions		        输出动作的维度
        actor_dims		        动作生成网络的隐藏层结构
        mlp_encoder_dims		Transformer后接MLP的结构
        latent_dim	        	潜在空间的维度
        obs_encoder_dims		当前观测编码器的结构
    '''
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 mlp_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(TransMlpBarlowTwinsActor,self).__init__()

        # Transformer配置
        self.transformer_config = Config()
        self.transformer_config.n_layer = 2
        self.transformer_config.n_action = latent_dim + 7  # 这是actor的输入维度 - num_prop
        # 核心组件 
        # 1 历史编码器
        self.trans_encoder = StateCausalClsTransformer(self.transformer_config) 
        # 2 当前观测编码
        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop + 7,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
        
        self.obs_encoder = nn.Sequential(*mlp_layernorm_factory(activation=activation,
                                 input_dims=num_prop,
                                 out_dims=latent_dim,
                                 hidden_dims=obs_encoder_dims))
        
        self.bn = nn.BatchNorm1d(latent_dim,affine=False)

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        
        # 构建完整历史序列
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        
        # 取最近5帧历史
        b,_,_ = obs_hist_full.size()
        obs_hist_full = obs_hist_full[:,5:,:]
        
        # # Transformer编码历史
        with torch.no_grad():
            latents = self.trans_encoder(obs_hist_full)
        
        # 生成动作
        mean  = self.actor(torch.cat([latents.detach(),obs],dim=-1))
        return mean
    
    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        
        # Gets the batch size (b) from the first dimension of the obs tensor.
        # The batch size is used to normalize the cross-correlation matrix later.
        b = obs.size()[0]
        
        # Selects the most recent 5 frames from the historical observations.
        # 注意，这里和forward不同，forward要把最新的obs拼接到历史序列中，而这里直接用的历史序列
        obs_hist = obs_hist[:,5:,:]
        predicted = self.trans_encoder(obs_hist)
        hist_latent = predicted[:,7:]
        priv_latent = predicted[:,:7]

        # Passes the current observation obs (shape (batch_size, num_prop)) 
        # through the obs_encoder (an MLP with layer normalization).
        # 这里才有最新的observation
        obs_latent = self.obs_encoder(obs)

        # self.bn is a nn.BatchNorm1d(latent_dim, affine=False) layer, 
        # normalizing hist_latent and obs_latent (both shape (batch_size, 16)) across the batch dimension.
        # For each dimension (of the 16), it subtracts the batch mean and divides by the batch standard deviation, 
        # resulting in zero-mean, unit-variance embeddings.
        # Output shapes remain (batch_size, 16).
        c = self.bn(hist_latent).T @ self.bn(obs_latent) # Cross-Correlation Matrix
        c.div_(b) # Normalization

        
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum() # On-Diagonal Loss
        off_diag = off_diagonal(c).pow_(2).sum() # Off-Diagonal Loss

        # Computes the Mean Squared Error (MSE) between priv_latent (shape (batch_size, 7)) and priv (shape (batch_size, 7)).
        priv_loss = F.mse_loss(priv_latent,priv) # Privileged Loss
        loss = on_diag + weight*off_diag + 0.01*priv_loss
        return loss

# Sets up the base class for the actor-critic model.    
class ActorCriticTransBarlowTwins(nn.Module):
    
    # Signals that the policy is feedforward, not using RNNs (e.g., LSTM) for temporal dependencies.
    is_recurrent = False
    
    # Initializes the network with architecture parameters and components.
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticTransBarlowTwins, self).__init__()

        # Extracts and stores key parameters.
        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims'] # Hidden layer sizes for privileged encoder (from kwargs).
        cost_dims = kwargs['num_costs'] # Number of cost outputs (e.g., for safety constraints).
        activation = get_activation(activation) # Converts string (e.g., 'elu') to PyTorch activation (e.g., nn.ELU).
        # Stores input dimensions (num_prop, num_scan, etc.) for observation processing.
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with teacher actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        
        if len(priv_encoder_dims) > 0: # 当 priv_encoder_dims 非空时​
            '''
            # 1 调用 mlp_factory​​：生成 MLP 层列表。
                    # activation：激活函数（如 nn.ReLU()）。
                    # num_priv_latent：输入维度（特权信息的原始维度）。
                    # None：输出维度（此处不指定，由 hidden_dims[-1] 决定）。
                    # priv_encoder_dims：隐藏层维度列表（如 [64, 32] 表示两层，维度分别为 64 和 32）。
                    # last_act=True：最后一层是否添加激活函数。
            '''
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            '''
            # 构建 nn.Sequential​​：将层列表转换为可执行的神经网络模块。
            '''
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else: # 当 priv_encoder_dims 为空时​
            self.priv_encoder = nn.Identity() # 编码器退化为​​恒等映射​​（输入直接输出，不进行变换）。
            priv_encoder_output_dim = num_priv_latent # 输出维度与输入维度 num_priv_latent 相同。

        
        # scan dots的处理 同上
        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16) # output size: 16

        # TransBarlowTwinsActor
        self.actor_teacher_backbone = TransMlpBarlowTwinsActor(num_prop=num_prop,
                                      num_hist=5,
                                      num_actions=num_actions,
                                      actor_dims=[256,128],
                                      mlp_encoder_dims=[512,256,128],
                                      activation=activation,
                                      latent_dim=16,
                                      obs_encoder_dims=[256,128])
        

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
        # return torch.clamp(self.std,0,1)
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        mean = self.act_teacher(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        mean = self.actor_teacher_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        # hist.view(-1, self.num_hist, self.num_prop): 调整形状为时序格式​,将历史数据重塑为 (n_envs, num_hist, num_prop)，明确时间步和状态维度
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 7]

        loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist,priv,5e-3)
        return loss
    
    def imitation_mode(self):
        pass
    
    def save_torch_jit_policy(self,path,device):
        obs_demo_input = torch.randn(1,self.num_prop).to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).to(device)
        model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
        model_jit.save(path)