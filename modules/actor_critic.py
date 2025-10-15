import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import math 
from modules.utils import get_activation, mlp_factory, StateHistoryEncoder,EmpiricalNormalization, mlp_batchnorm_factory, off_diagonal
from configs.config import Go2Config
'''
Some notes:
        1) PyTorch 的 nn.Linear 层本质上只对输入的​​最后一个维度​​进行计算，前面的所有维度都被视为“批量维度”。具体规则如下：
            ​​定义时的 input_size​​：只指定最后一个维度的大小（即特征维度）。
            ​​实际输入​​：可以是任意形状 (..., input_size)，其中 ... 表示任意数量的额外维度。
'''


# actor
class MlpBarlowTwinsActor(nn.Module):
    """[Gui] I think this class(actor) is not task specific 
    (Could set num_actions to 6 * number of robots and reshape some layers including the input dimension for our task)
    Maybe we could stop at vel = self.vel_layer(latent)
    Max's forward: Observation -> encoder -> vel prediction & latent representation -> action
    """
    def __init__(self,
                 num_prop, # proprioceptive feature
                 num_prop_hist, #
                 num_hist, # *** Should ask max for clarity but I guess it is either number of historic actions or num of robots in a hunting group
                 obs_encoder_dims,
                 mlp_encoder_dims, # Dimensions of hidden layers and output layer of the mlp encoder
                 actor_dims, # actor's hidden layer dim
                 latent_dim, # latent's dimension
                 num_actions, # Size of the action vector (6 * number of robots for our task)
                 activation) -> None:
        super(MlpBarlowTwinsActor,self).__init__()
        self.cnt = 0
        self.num_prop = num_prop #  proprioceptive feature
        self.num_hist = num_hist
        self.num_prop_hist = num_prop_hist

        self.normalizer = EmpiricalNormalization(shape=num_prop)
        # print('num_prop is when init normalizer is',num_prop)
        self.obs_normalizer = EmpiricalNormalization(shape=num_prop)
        self.obs_hist_normalizer = EmpiricalNormalization(shape=num_prop_hist)
        
        self.mlp_encoder = nn.Sequential(*mlp_batchnorm_factory(activation=activation,
                                 input_dims=num_prop*num_hist,
                                 out_dims=None,
                                 hidden_dims=mlp_encoder_dims))
        
        
        self.latent_layer = nn.Sequential(nn.Linear(mlp_encoder_dims[-1],32),
                                          nn.BatchNorm1d(32),
                                          nn.ELU(),
                                          nn.Linear(32,latent_dim))
        self.vel_layer = nn.Linear(mlp_encoder_dims[-1],3)

        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop + 3,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))

        
        
        self.projector = nn.Sequential(*mlp_batchnorm_factory(activation=activation,
                                 input_dims=latent_dim,
                                 out_dims=64,
                                 hidden_dims=[64],
                                 bias=False))
        
        # self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)
        
        self.bn = nn.BatchNorm1d(64,affine=False)

    def normalize(self,obs,obs_hist):
        obs = self.obs_normalizer(obs)
        # print('the cnt is', self.cnt)
        # self.cnt +=1
        # print('obs shape in normalize is ',obs.shape)
        # print('obs_hist shape in normalize is ',obs_hist.shape)
        obs_hist = self.obs_hist_normalizer(obs_hist.reshape(-1,self.num_prop_hist)).reshape(-1,10,self.num_prop_hist)
        # print('obs_hist is returned successfully')
        return obs,obs_hist

    def forward(self,obs,obs_hist):
        
        # 这里使用的是历史4个+当前作为的mlp_encoder输入
        obs,obs_hist = self.normalize(obs,obs_hist)
        # with torch.no_grad():
        # combine hist and current obs
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size() # Batch size, history length, feature dim
        
        with torch.no_grad():
            latent = self.mlp_encoder(obs_hist_full[:,5:,:].reshape(b,-1))
            z = self.latent_layer(latent) # Latent representation
            vel = self.vel_layer(latent) # Velocity prediction

            # vel = self.history_encoder(obs_hist_full).detach()
            # #z = F.normalize(latents[:,3:],dim=-1,p=2).detach()
            # z = latents[:,3:].detach()
            # vel = latents[:,:3].detach()
        actor_input = torch.cat([vel.detach(),z.detach(),obs.detach()],dim=-1) # concat for action input
        mean  = self.actor(actor_input)
        # mean = self.actor(torch.cat([vel.detach(),z.detach()],dim=-1),obs.detach())
        return mean #used for action distribution
    

    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        obs,obs_hist = self.normalize(obs,obs_hist) 
        

        obs = obs.detach()
        obs_hist = obs_hist.detach()

        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b = obs.size()[0]

        # obs_hist = obs_hist[:,5:,:].reshape(b,-1)

        z1 = self.mlp_encoder(obs_hist_full[:,5:,:].reshape(b,-1))
        z2 = self.mlp_encoder(obs_hist[:,5:,:].reshape(b,-1))

        z1_l = self.latent_layer(z1)
        z1_v = self.vel_layer(z1)

        z2_l = self.latent_layer(z2)
        # z2_v = z2[:,:3]

        # z1_l = F.normalize(z1_l,dim=-1,p=2)
        # z2_l = F.normalize(z2_l,dim=-1,p=2)

        z1_l = self.projector(z1_l) 
        z2_l = self.projector(z2_l)

        c = self.bn(z1_l).T @ self.bn(z2_l)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        priv_loss = F.mse_loss(z1_v,priv)  # 这个实际在预测速度，因为机器人deploy的时候没有速度值可以直接用（或者很不准）

        loss = on_diag + weight*off_diag + priv_loss
        
        return loss


# critic
class ActorCriticBarlowTwins(nn.Module):
    """Need to edit the value function calculation"""
    is_recurrent = False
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
        super(ActorCriticBarlowTwins, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        # n_proprio + n_scan + history_len*n_proprio + n_priv_latent
        self.num_obs = num_prop + num_scan + num_hist * (num_prop + num_scan) + num_priv_latent
        self.obs_normalize = EmpiricalNormalization(num_prop + num_scan + num_priv_latent)

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo without teacher actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            # scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            # self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            # self.scan_encoder_output_dim = scan_encoder_dims[-1]
            scan_encoder_layers = mlp_factory(activation,num_scan,scan_encoder_dims[-1],scan_encoder_dims[:-1],last_act=False)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            print("not using scan encoder")
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

        # #MlpBarlowTwinsActor
        #self.actor_teacher_backbone = MlpBarlowTwinsActor(num_prop=num_prop-3,
                                    #   num_hist=5,
                                    #   num_actions=num_actions,
                                    #   actor_dims=[512,256,128],
                                    #   mlp_encoder_dims=[128,64],
                                    #   activation=activation,
                                    #   latent_dim=16,
                                    #   obs_encoder_dims=[128,64])

        self.actor_teacher_backbone = MlpBarlowTwinsActor(num_prop=num_prop-3+num_scan,
                                      num_hist=5,
                                      num_prop_hist=num_prop-3+num_scan,
                                      num_actions=num_actions,
                                      actor_dims=[512,256,128],
                                      mlp_encoder_dims=[128,64],
                                      activation=activation,
                                      latent_dim=16,
                                      obs_encoder_dims=[128,64])

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,cost_dims,critic_hidden_dims,last_act=False)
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
        # obs_prop = obs[:, :self.num_prop]
        # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        
        # 和上面相比，除去了linear velocity，因为linear velocity在deploy的时候其实是不知道的
        #obs_prop = obs[:, 3:self.num_prop] #didnt include terrain height,only first 45
        obs_prop = obs[:, 3:self.num_prop+self.num_scan]
        # obs_hist only get the obs_history_buf part, also doesnt include height 
        # print('num_prop:',self.num_prop)
        obs_hist = obs[:, -self.num_hist*(self.num_prop+self.num_scan):].view(-1, self.num_hist, (self.num_prop+self.num_scan))[:,:,3:]
        #print('obs_hist shape in act_teacher:',obs_hist.shape)
        mean = self.actor_teacher_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs = self.obs_normalize(obs) # the x 

        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        #history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        # print('now running evaluate_cost')
        obs = self.obs_normalize(obs)

        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        #history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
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
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs,imi_weight=1):
        # obs_prop = obs[:, :self.num_prop]
        # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        if Go2Config.terrain.measure_heights:
            obs_prop = obs[:, 3:self.num_prop + self.num_scan] #height
        else:
            obs_prop = obs[:, 3:self.num_prop]

        obs_hist = obs[:, -self.num_hist* (self.num_prop+self.num_scan) :].view(-1, self.num_hist, self.num_prop+self.num_scan)
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        # contact = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 4]
        # vel = obs_hist[:,-1,:3]

        # priv = torch.cat([contact,vel],dim=-1)
        priv = obs_hist[:,-1,:3]

        loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist[:,:,3:],priv,5e-3)
        # loss = self.actor_teacher_backbone.SimSiamLoss(obs_prop,obs_hist[:,:,3:],priv,scan)
        # loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv,scan)
        # loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv)
        #loss = self.actor_teacher_backbone.maeLoss(obs_prop,obs_hist,priv)
        # loss = recon_loss + kl_loss + mseloss
        return loss
    
    def imitation_mode(self):
        pass
    
    def save_torch_jit_policy(self,path,device):
        self.actor_teacher_backbone.eval()

        obs_demo_input = torch.randn(1,self.num_prop-3+self.num_scan).half().to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop-3+self.num_scan).half().to(device)
        model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
        model_jit.save(path)
    
    def save_torch_onnx_policy(self,path):
        self.actor_teacher_backbone.eval()

        obs_demo_input = torch.randn(1,self.num_prop-3)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop-3)
        # onnx_program = torch.onnx.dynamo_export(self.actor_teacher_backbone, (obs_demo_input,hist_demo_input))
        # onnx_program.save(path)
        torch.onnx.export(
        self.actor_teacher_backbone,
        (obs_demo_input,hist_demo_input),
        path,
        verbose=False,
        input_names=['obs','hist'],
        output_names=['act'],
    )



