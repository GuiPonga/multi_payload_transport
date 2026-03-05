# print(checkpoint.keys())
# print(checkpoint['model_state_dict'].keys())
'''
dict_keys(['model_state_dict', 'optimizer_state_dict', 'iter', 'infos'])
odict_keys(['std', 'obs_normalize._mean', 'obs_normalize._var', 'obs_normalize._std', 'history_encoder.encoder.0.weight', 'history_encoder.encoder.0.bias', 'history_encoder.conv_layers.0.weight', 
'history_encoder.conv_layers.0.bias', 'history_encoder.conv_layers.2.weight', 'history_encoder.conv_layers.2.bias', 'history_encoder.linear_output.0.weight', 'history_encoder.linear_output.0.bias', 
'actor_teacher_backbone.obs_normalizer._mean', 'actor_teacher_backbone.obs_normalizer._var', 'actor_teacher_backbone.obs_normalizer._std', 'actor_teacher_backbone.mlp_encoder.0.weight', 'actor_teacher_backbone.mlp_encoder.0.bias',
 'actor_teacher_backbone.mlp_encoder.1.weight', 'actor_teacher_backbone.mlp_encoder.1.bias', 'actor_teacher_backbone.mlp_encoder.1.running_mean', 'actor_teacher_backbone.mlp_encoder.1.running_var', 'actor_teacher_backbone.mlp_encoder.1.num_batches_tracked',
   'actor_teacher_backbone.mlp_encoder.3.weight', 'actor_teacher_backbone.mlp_encoder.3.bias', 'actor_teacher_backbone.mlp_encoder.4.weight', 'actor_teacher_backbone.mlp_encoder.4.bias', 'actor_teacher_backbone.mlp_encoder.4.running_mean', 'actor_teacher_backbone.mlp_encoder.4.running_var',
     'actor_teacher_backbone.mlp_encoder.4.num_batches_tracked', 'actor_teacher_backbone.latent_layer.0.weight', 'actor_teacher_backbone.latent_layer.0.bias', 'actor_teacher_backbone.latent_layer.1.weight', 'actor_teacher_backbone.latent_layer.1.bias', 'actor_teacher_backbone.latent_layer.1.running_mean', 
     'actor_teacher_backbone.latent_layer.1.running_var', 'actor_teacher_backbone.latent_layer.1.num_batches_tracked', 'actor_teacher_backbone.latent_layer.3.weight', 'actor_teacher_backbone.latent_layer.3.bias', 'actor_teacher_backbone.vel_layer.weight',
       'actor_teacher_backbone.vel_layer.bias', 'actor_teacher_backbone.actor.0.weight', 
     'actor_teacher_backbone.actor.0.bias', 'actor_teacher_backbone.actor.2.weight', 'actor_teacher_backbone.actor.2.bias', 'actor_teacher_backbone.actor.4.weight', 'actor_teacher_backbone.actor.4.bias', 'actor_teacher_backbone.actor.6.weight', 'actor_teacher_backbone.actor.6.bias',
       'actor_teacher_backbone.projector.0.weight', 'actor_teacher_backbone.projector.1.weight', 'actor_teacher_backbone.projector.1.bias', 'actor_teacher_backbone.projector.1.running_mean', 'actor_teacher_backbone.projector.1.running_var', 
       'actor_teacher_backbone.projector.1.num_batches_tracked', 'actor_teacher_backbone.projector.3.weight', 'actor_teacher_backbone.bn.running_mean',
 'actor_teacher_backbone.bn.running_var', 'actor_teacher_backbone.bn.num_batches_tracked', 'critic.0.weight', 'critic.0.bias', 'critic.2.weight', 'critic.2.bias',
'critic.4.weight', 'critic.4.bias', 'critic.6.weight', 'critic.6.bias', 'cost.0.weight', 'cost.0.bias', 'cost.2.weight', 'cost.2.bias', 'cost.4.weight', 'cost.4.bias',
 'cost.6.weight', 'cost.6.bias'])

'''

import sys
import os
import isaacgym

sys.path.append('/home/kkharel2/legged_hunt2-master/multi_payload_transport')  ## adding to project path

from modules.actor_critic import ActorCriticBarlowTwins  ## Model class definition
from configs.config import Go2Config, Go2PPOCfg
from utils.helpers import get_args, class_to_dict, parse_sim_params
import torch



train_cfg = class_to_dict(Go2PPOCfg)
env_cfg = Go2Config

num_highobs = env_cfg.env.num_highobs
# checkpoint = torch.load('/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb19_00-27-29_go2_barlowtwins/model_5250.pt')

def convert_checkpoint(checkpoint_path, output_path='high_level_policy.pt'):
    """
    Converting the training checkpoint to deployable TorchScript model
    Loading checkpoint, extracting the actor, and saving as TorchScript for deployment.
    """
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # # Print what's in the checkpoint to verify
    # print(f"Checkpoint keys: {checkpoint.keys()}")
    
    model = ActorCriticBarlowTwins( env_cfg.env.num_highobs, # self.env.cfg.env.num_high_obs
                                    0, # n_scan
                                    env_cfg.env.num_totalhighobs, # 21 (num_obs)
                                    0, # num_priv_latent or self.env.cfg.env.n_priv_latent
                                    env_cfg.env.history_len,
                                    env_cfg.env.num_high_actions, # 3 (Command velocity)
                                    **train_cfg['policy'])
    
    # Load the weights
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Model weights loaded successfully!")
    print(f"Saving TorchScript model to: {output_path}")
    model.save_torch_jit_policy(output_path, device='cpu')
    verify_saved_model(output_path)
    return output_path


def verify_saved_model(model_path):
    """
    Testing if the save model worked or not
    """
    print("\nVerifying saved model...")
    
    # Loading the TorchScript model
    loaded_model = torch.jit.load(model_path)
    loaded_model.eval()
    
    
    dummy_obs = torch.randn(1, num_highobs)  # dummy inputs for a run ## 22 changed from 21
    dummy_hist = torch.randn(1, 10, num_highobs)
    
    with torch.no_grad():
        output = loaded_model(dummy_obs, dummy_hist)
    
    print(f"Model loaded successfully!")
    print(f"Input shapes: obs={dummy_obs.shape}, hist={dummy_hist.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample output: {output[0].tolist()}")
    print("\nModel is ready for deployment!")

if __name__ == '__main__':
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb19_00-27-29_go2_barlowtwins/model_5250.pt'
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb19_21-07-29_go2_barlowtwins/model_5000.pt'
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb20_16-03-22_go2_barlowtwins/model_9000.pt'
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb22_16-15-17_go2_barlowtwins/model_1000.pt'

    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb25_21-02-09_go2_barlowtwins/model_250.pt'  ## Feb 24 checkpoint with periodic only high level observations
    # checkpoint_path = r'/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb27_01-18-51_go2_barlowtwins/model_6250.pt'
    # checkpoint_path = r'/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb27_11-42-58_go2_barlowtwins/model_1250.pt'

    # checkpoint_path = r'/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb28_08-45-31_go2_barlowtwins/model_2500.pt'
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb28_15-50-14_go2_barlowtwins/model_500.pt'
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb28_16-52-40_go2_barlowtwins/model_1000.pt'  ## Best plane target reaching checkpoint


    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb28_16-52-40_go2_barlowtwins/model_3500.pt'


    ## March 1
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar01_08-10-19_go2_barlowtwins/model_1500.pt'
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar01_10-52-03_go2_barlowtwins/model_2000.pt'


    ## Temporary check 
    checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar05_12-37-17_go2_barlowtwins/model_750.pt'
    convert_checkpoint(checkpoint_path, 'Mar5_firseRestart_ GUI_high_level_policy_reward_feb26.pt')
    # checkpoint = torch.load(checkpoint_path, map_location='cpu')
    # print(checkpoint['model_state_dict'])