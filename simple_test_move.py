from configs.config import Go2Config, Go2PPOCfg
import cv2
import os
from isaacgym import gymapi
from envs.go3_env import MultiRobotGo2Env
from utils.helpers import get_args, class_to_dict, parse_sim_params
import numpy as np
import torch
from global_config import ROOT_DIR

if __name__ == '__main__':
    RECORD_FRAMES = True
    args = get_args()
    
    # Setup config
    env_cfg = Go2Config
    train_cfg = Go2PPOCfg
    
    # Simplified for testing
    env_cfg.env.num_envs = 10 #min(env_cfg.env.num_envs, 10)
    env_cfg.terrain.mesh_type = 'plane'
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    
    # Create environment
    sim_params = {"sim": class_to_dict(env_cfg.sim)}
    sim_params = parse_sim_params(args, sim_params)
    
    env = MultiRobotGo2Env(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device=args.sim_device,
        headless=args.headless
    )
    
    # Load policy
    print("Loading pretrained policy...")
    policy = torch.jit.load(os.path.join(ROOT_DIR, 'model.pt'))
    policy.half()
    policy.eval()
    policy = policy.to(env.device)
    print("Policy loaded successfully!\n")


    # ## Root states understanding:
    print("++++++++++++++++++++++++++++++++++++++++++")
    print("Root states structure:", env.root_states)
    print("Root quat structure:", env.root_quat)
    print("++++++++++++++++++++++++++++++++++++++++++\n")
    
    # Initialize camera
    camera_local_transform = gymapi.Transform()
    camera_local_transform.p = gymapi.Vec3(0, -8, 4)
    camera_local_transform.r = gymapi.Quat.from_axis_angle(
        gymapi.Vec3(0, 0, 1), np.deg2rad(90))
    camera_props = gymapi.CameraProperties()
    camera_props.width = 1024
    camera_props.height = 768
    
    cam_handle = env.gym.create_camera_sensor(env.envs[0], camera_props)
    body_handle = env.gym.get_actor_rigid_body_handle(
        env.envs[0], env.actor_handles[0], 0)
    env.gym.attach_camera_to_body(
        cam_handle, env.envs[0], body_handle, 
        camera_local_transform, gymapi.FOLLOW_TRANSFORM)
    
    # Setup video recording
    img_idx = 0
    video_duration = 200
    num_frames = int(video_duration / env.dt)
    video = None
    
    # Initialize history buffers (since environment's history buffer has issues)
    obs_dim = 48  # From config but actually 45 used in policy
    num_hist = 10  # Number of history steps
    batch_size = env.num_envs
    
    history_buffers = {
        0: None,
        1: None
    }
    
    # Main control loop
    for i in range(num_frames):
        # Set commands
        env.robot_commands[0][:, 0] = 1.0
        env.robot_commands[0][:, 1] = 0.0
        env.robot_commands[0][:, 2] = 0.0
        
        env.robot_commands[1][:, 0] = 1.0
        env.robot_commands[1][:, 1] = 0.0
        env.robot_commands[1][:, 2] = 0.0

        print(env.robot_commands)
        
        # Get current observations
        obs_full_r0, obs_current_r0, _ = env.get_observations_for_robot(0)
        obs_full_r1, obs_current_r1, _ = env.get_observations_for_robot(1)
        
        print(f"Frame {i}: obs shape: {obs_current_r0.shape}")  # Should be [10, 45]
        #print(f"Frame {i}: high obs shape: {high_obs_r0.shape}")  # Should be [10, 21]


        """
        ### Observing high obs 
        print('++==++'*50)
        print(f"High obs robot 0 at frame {i}: ", high_obs_r0)
        print(f"High obs robot 1 at frame {i}: ", high_obs_r1)
        print('++==++'*50)
        """
        # Initialize history buffers on first frame
        if i == 0:
            for robot_id, obs in [(0, obs_current_r0), (1, obs_current_r1)]:
                history_buffers[robot_id] = torch.stack(
                    [obs.half()] * num_hist, dim=1  # [10, 10, 45]
                )
        
        # Update history buffers
        for robot_id, obs_current in [(0, obs_current_r0), (1, obs_current_r1)]:
            history_buffers[robot_id] = torch.roll(
                history_buffers[robot_id], shifts=-1, dims=1
            )
            history_buffers[robot_id][:, -1] = obs_current.half()  # [10, 45]
        
        print(f'hist: {history_buffers[0].shape}')
        print(f'cur_obs: {obs_current_r0.shape}')
        # Get actions from policy
        with torch.no_grad():
            actions_robot0 = policy(obs_current_r0.half(), history_buffers[0])
            actions_robot1 = policy(obs_current_r1.half(), history_buffers[1])
        
        print(f"  Actions shape: {actions_robot0.shape}")  # Should be [10, 12]
        
        # Step environment
        actions_dict = {0: actions_robot0, 1: actions_robot1}
        obs_dict, _, _, _, _, _, high_obs, high_rew = env.step(actions_dict)

        print(f'HighObs:{high_obs}')
        print(f'HighObs.shape: {high_obs[0].shape}')
        print(f'HighRew:{high_rew}')
        print(f'HighRew.shape: {high_rew.shape}')
        
        # Render and record
        env.gym.step_graphics(env.sim)
        env.gym.render_all_camera_sensors(env.sim)
        
        if RECORD_FRAMES:
            img = env.gym.get_camera_image(
                env.sim, env.envs[0], cam_handle, 
                gymapi.IMAGE_COLOR).reshape((768, 1024, 4))[:, :, :3]
            
            if video is None:
                video = cv2.VideoWriter(
                    'robot_movement_2.mp4', 
                    cv2.VideoWriter_fourcc(*'MP4V'),
                    int(1 / env.dt), 
                    (img.shape[1], img.shape[0]))
            video.write(img)
        
        # Print progress every 100 steps
        if i % 100 == 0:
            print(f"Step {i}/{num_frames}")
            print(f"  Robot 0 position: {env.robot_base_pos[0][0, :3].cpu().numpy()}")
            print(f"  Robot 1 position: {env.robot_base_pos[1][0, :3].cpu().numpy()}")
    
    # Cleanup
   
    video.release()
    print("Video saved to: robot_movement.mp4")
    
    print("Simulation complete!")