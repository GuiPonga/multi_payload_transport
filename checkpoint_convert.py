# import torch
# checkpoint = torch.load('/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar17_09-17-48_go2_barlowtwins/model_750.pt')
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

sys.path.append('/home/kkharel2/legged_hunt2-master/multi_payload_transport')

from modules.actor_critic import ActorCriticBarlowTwins
from configs.config import Go2Config, Go2PPOCfg
from utils.helpers import get_args, class_to_dict, parse_sim_params
import torch.nn as nn
import torch

train_cfg = class_to_dict(Go2PPOCfg)
env_cfg = Go2Config

num_prop = env_cfg.env.num_highobs - env_cfg.env.n_scan  # 22
n_scan = env_cfg.env.n_scan                              # 35
history_len = env_cfg.env.history_len                    # 10


def convert_checkpoint(checkpoint_path, output_path='high_level_policy.pt'):
    """
    Converting training checkpoint to deployable TorchScript model.
    New architecture includes actor_scan_encoder — wrapper handles full pipeline:
        inputs: obs(22), hist(10,22), scan(35)
        output: action(3) — vx, vy, wz
    """
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    model = ActorCriticBarlowTwins(
        num_prop,                        
        n_scan,                          # 35 — scan dims
        env_cfg.env.num_totalhighobs,    # full obs dim
        0,                               # num_priv_latent
        history_len,                     # 10
        env_cfg.env.num_high_actions,    # 3
        **train_cfg['policy'])

    # Load weights — strict=False handles any missing keys
    missing, unexpected = model.load_state_dict(
        checkpoint['model_state_dict'], strict=False)
    
    if missing:
        print(f"Missing keys: {missing}")
    if unexpected:
        print(f"Unexpected keys: {unexpected}")
    print("Model weights loaded successfully!")

    print(f"Saving TorchScript model to: {output_path}")
    model.save_torch_jit_policy(output_path, device='cpu')
    verify_saved_model(output_path)
    return output_path


def verify_saved_model(model_path):
    """
    Verify saved model works with correct input shapes
    """
    print("\nVerifying saved model...")

    loaded_model = torch.jit.load(model_path)
    loaded_model.eval()

    # New inputs — prop, hist, scan separately 
    dummy_obs  = torch.randn(1, num_prop).half()           # [1, 22]
    dummy_hist = torch.randn(1, history_len, num_prop).half()  # [1, 10, 22]
    dummy_scan = torch.randn(1, n_scan).half()             # [1, 35]

    with torch.no_grad():
        output = loaded_model(dummy_obs, dummy_hist, dummy_scan)

    print(f"Input shapes:")
    print(f"  obs:  {dummy_obs.shape}")
    print(f"  hist: {dummy_hist.shape}")
    print(f"  scan: {dummy_scan.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample output (vx, vy, wz): {output[0].tolist()}")
    print("\nModel is ready for deployment!")


if __name__ == '__main__':

    ##mar17 One with the n_scan
    # checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar18_09-46-16_go2_barlowtwins/model_500.pt'
    ## With obstacles in environment 
    checkpoint_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar18_14-55-36_go2_barlowtwins/model_500.pt'
    convert_checkpoint(
        checkpoint_path,
        'Mar17_high_level_policy_with_scan.pt')
