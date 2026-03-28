import sys
sys.path.append('/home/ptrakarnk2/multitransport')

from configs.config import Go2Config, Go2PPOCfg
import cv2
import os
from isaacgym import gymapi
from envs.go3_env import MultiRobotGo2Env
from utils.helpers import get_args, class_to_dict, parse_sim_params
import numpy as np
import torch
from global_config import ROOT_DIR


# Main script
if __name__ == '__main__':
    RECORD_FRAMES = True
    args = get_args()
    
    # Setup config
    env_cfg = Go2Config
    train_cfg = Go2PPOCfg
    
    # Simplified for testing
    env_cfg.env.num_envs = 1
    env_cfg.terrain.mesh_type =  'trimesh' #'trimesh'#'plane' #'trimesh' #'plane'  
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.targetpos.range = 5.0
    env_cfg.terrain.num_rows = 1
    env_cfg.targetpos.max_curriculum = 5.0
    env_cfg.targetpos.curriculum = False


    
    sim_params = {"sim": class_to_dict(env_cfg.sim)}
    sim_params = parse_sim_params(args, sim_params)

    
    env = MultiRobotGo2Env(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device='cuda:1',
        headless=args.headless
    )

    env.reset()
    
 
    print("Loading pretrained low-level policy...")   # Lower policy
    low_policy = torch.jit.load(os.path.join(ROOT_DIR, 'model.pt'))
    low_policy.half()
    low_policy.eval()
    low_policy = low_policy.to(env.device)
    print("Low-level policy loaded successfully!\n")


    print("Loading pretrained high-level actor backbone...")  ## Loading higher policy
    # single_robot_actor = torch.jit.load(os.path.join(ROOT_DIR, '/home/kkharel2/legged_hunt2-master/multi_payload_transport/high_level_policy2.pt')).to(env.device)
    single_robot_actor = torch.jit.load(os.path.join(ROOT_DIR, 'converted_models/10000_withsquashedgaussian_tanh.pt')).to(env.device)
    # single_robot_actor = torch.jit.load('/home/kkharel2/legged_hunt2-master/multi_payload_transport/high_level_policy_periodic.pt').to(env.device)
    # single_robot_actor = torch.jit.load('high_level_policy_periodic_phased.pt').to(env.device)
    # single_robot_actor = torch.jit.load('/home/kkharel2/legged_hunt2-master/multi_payload_transport/high_level_policy_periodic_phased_reward_feb21.pt').to(env.device)
    # single_robot_actor = torch.jit.load(r'/home/kkharel2/legged_hunt2-master/multi_payload_transport/high_level_policy_periodic_phased_reward_feb22.pt').to(env.device)
    single_robot_actor.eval()
    print("High-level actor backbone loaded successfully!\n")

    # Setup camera and video recording----------
    camera_local_transform = gymapi.Transform()
    camera_local_transform.p = gymapi.Vec3(0, -2.5, 0.5)
    camera_local_transform.r = gymapi.Quat.from_axis_angle(
        gymapi.Vec3(0, 0, 1), np.deg2rad(90))
    camera_props = gymapi.CameraProperties()
    camera_props.width = 1024
    camera_props.height = 768
    
    cam_handle = env.gym.create_camera_sensor(env.envs[0], camera_props)
    body_handle = env.gym.get_actor_rigid_body_handle(
        env.envs[0], env.actor_handles[0], 0)
    # Use FOLLOW_POSITION instead of FOLLOW_TRANSFORM so the camera offset
    # is applied in world-space and doesn't rotate with the body.
    # FOLLOW_TRANSFORM rotates the offset with the body orientation, so on
    # trimesh terrain when the payload tilts the camera ends up underground.
    env.gym.attach_camera_to_body(
        cam_handle, env.envs[0], body_handle, 
        camera_local_transform, gymapi.FOLLOW_POSITION)
    
    # Setup video recording
    video_duration = 60  # seconds
    num_frames = int(video_duration / env.dt)
    video = None

    #-------------------------------------------------
    
    print(f"\nStarting simulation for {num_frames} frames...")
    last_high_actions_r0 = None
    last_high_actions_r1 = None
    counter = 0
    for i in range(num_frames):

        # ===== HIGH-LEVEL POLICY =====
        '''
        1. Get observations
        2. Pass through high-level actor to get desired velocity commands
        3. Update env.robot_commands with high-level outputs
        '''
        high_obs_r0, current_high_r0, high_hist_r0 = env.get_high_observations(0)
        high_obs_r1, current_high_r1, high_hist_r1 = env.get_high_observations(1)
        

        with torch.no_grad():           # Get high-level actions for EACH ROBOT SEPARATELY

            # Somehow history shows empty at first
            if high_hist_r0.numel() == 0:  
                dummy_hist = current_high_r0.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)  # Use current observations duplicated to fill history
                flat_hist_r0 = dummy_hist.reshape(dummy_hist.shape[0], -1).half()
                
                dummy_hist_r1 = current_high_r1.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                flat_hist_r1 = dummy_hist_r1.reshape(dummy_hist_r1.shape[0], -1).half()
            else:
                flat_hist_r0 = high_hist_r0.reshape(high_hist_r0.shape[0], -1).half()
                flat_hist_r1 = high_hist_r1.reshape(high_hist_r1.shape[0], -1).half()
            
            # Passing the current obs and history to the model
            high_actions_r0 = single_robot_actor(
                current_high_r0.half(),  # [num_envs, 21]
                flat_hist_r0              # [num_envs, 210]
            )
            
            high_actions_r1 = single_robot_actor(
                current_high_r1.half(),  # [num_envs, 21]
                flat_hist_r1              # [num_envs, 210]
            )

            high_actions_r0 = torch.tanh(torch.clamp(high_actions_r0, min=-3.0, max=3.0))  # Squash outputs to [-1, 1]
            high_actions_r1 = torch.tanh(torch.clamp(high_actions_r1, min=-3.0, max=3.0))

        last_high_actions_r0 = high_actions_r0
        last_high_actions_r1 = high_actions_r1
        counter += 1
        
        # Updating robot commands
        env.robot_commands[0][:, :3] = last_high_actions_r0
        env.robot_commands[1][:, :3] = last_high_actions_r1

        print(f'last_high_actions_r0: {last_high_actions_r0}')
        print(f'last_high_actions_r1: {last_high_actions_r1}')
        
        # Print info periodically
        if i % 100 == 0:
            target_pos = env.command_target_world[0].cpu().numpy()
            print(f"\nStep {i}/{num_frames}")
            print(f"  Target: {target_pos}")
            print(f"  Robot0 cmd: vx={last_high_actions_r0[0,0]:.2f}, vy={last_high_actions_r0[0,1]:.2f}, wz={last_high_actions_r0[0,2]:.2f}")
            print(f"  Robot1 cmd: vx={last_high_actions_r1[0,0]:.2f}, vy={last_high_actions_r1[0,1]:.2f}, wz={last_high_actions_r1[0,2]:.2f}")
        

        # ===== LOW-LEVEL POLICY =====
        ## But the idea is to give the low-level policy actions every certain interval, not every step. For now, let's just do it every step to verify the pipeline works. We can add a timer later.
        ## Similar to high-level, but now we get low-level obs and pass through low-level policy to get motor commands
        
        _, obs_current_r0, low_hist_r0 = env.get_observations_for_robot(0)
        _, obs_current_r1, low_hist_r1 = env.get_observations_for_robot(1)
        
        # Handling low-level history similarly
        with torch.no_grad():
            if low_hist_r0.numel() == 0:
                dummy_low_hist = obs_current_r0.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                flat_low_hist_r0 = dummy_low_hist.reshape(dummy_low_hist.shape[0], -1).half()
                
                dummy_low_hist_r1 = obs_current_r1.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                flat_low_hist_r1 = dummy_low_hist_r1.reshape(dummy_low_hist_r1.shape[0], -1).half()
            else:
                flat_low_hist_r0 = low_hist_r0.reshape(low_hist_r0.shape[0], -1).half()
                flat_low_hist_r1 = low_hist_r1.reshape(low_hist_r1.shape[0], -1).half()
            
            # Get low-level actions
            actions_robot0 = low_policy(obs_current_r0.half(), flat_low_hist_r0)
            actions_robot1 = low_policy(obs_current_r1.half(), flat_low_hist_r1)
        
        # Step environment
        actions_dict = {0: actions_robot0, 1: actions_robot1}
        low_obs, _, rewards, costs, dones, infos, high_obs, high_rewards = env.step(actions_dict)
        
        if i % 50 == 0:
            payload_pos = env.root_states[0, 0:2].cpu().numpy()
            target_pos = env.command_target_world[0, 0:2].cpu().numpy()
            distance = np.linalg.norm(payload_pos - target_pos)
            print(f"  Distance to target: {distance:.2f}m")
            if distance < 0.2:
                print(f"  TARGET REACHED!")
        
        # Render and record
        env.gym.step_graphics(env.sim)
        env.gym.render_all_camera_sensors(env.sim)
        
        if RECORD_FRAMES:
            img = env.gym.get_camera_image(
                env.sim, env.envs[0], cam_handle, 
                gymapi.IMAGE_COLOR).reshape((768, 1024, 4))[:, :, :3]
            
            if video is None:
                video = cv2.VideoWriter(
                    '10000_tanh_5m_video.mp4',
                    cv2.VideoWriter_fourcc(*'MP4V'),
                    int(1 / env.dt), 
                    (img.shape[1], img.shape[0]))
            video.write(img)
        
    # Cleanup
    if RECORD_FRAMES:
        video.release()
        print("\nVideo saved to: 10000_tanh_5m_video.mp4")
    
    print("\nSimulation complete!")