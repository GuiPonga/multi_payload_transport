from configs.config import Go2Config, Go2PPOCfg
import cv2
import os

from isaacgym import gymapi
from envs.go3_env import MultiRobotGo2Env  # Import the new multi-robot env
from utils.helpers import get_args, class_to_dict, parse_sim_params

import numpy as np
import torch
from global_config import ROOT_DIR
import datetime
from modules.actor_critic import ActorCriticBarlowTwins

from PIL import Image as im


if __name__ == '__main__':
    
    RECORD_FRAMES = True
    args = get_args()
    
    env_cfg = Go2Config
    train_cfg = Go2PPOCfg
    
    # Override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 10)  # Start with fewer envs for testing
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_motor = False
    env_cfg.domain_rand.randomize_lag_timesteps = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_restitution = False
    env_cfg.control.use_filter = True
    env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.randomize_kpkd = False
    env_cfg.commands.heading_command = False

    env_cfg.terrain.mesh_type = 'plane'
    
    # CRITICAL: Set the multi-robot URDF path
    env_cfg.asset.file = "{ROOT_DIR}/resources/go2/urdf/go2_payload2.urdf"
    
    # Prepare environment
    sim_params = {"sim": class_to_dict(Go2Config.sim)}
    sim_params = parse_sim_params(args, sim_params)
    
    # Create MULTI-ROBOT environment
    print("\n" + "="*70)
    print("CREATING MULTI-ROBOT ENVIRONMENT")
    print("="*70)
    env = MultiRobotGo2Env(
        cfg=Go2Config,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device=args.sim_device,
        headless=args.headless
    )
    
    # Verify indices (IMPORTANT for debugging)
    print("\n" + "="*70)
    print("VERIFYING ROBOT INDICES")
    print("="*70)
    for robot_id in range(env.num_robots_per_env):
        print(f"\nRobot {robot_id}:")
        print(f"  Base body index: {env.robot_base_indices[robot_id]}")
        print(f"  DOF indices: {env.robot_dof_indices[robot_id]}")
        print(f"  Feet indices: {env.feet_indices_per_robot[robot_id]}")
        print(f"  DOF pos shape: {env.robot_dof_pos[robot_id].shape}")
        print(f"  DOF pos sample: {env.robot_dof_pos[robot_id][0, :3]}")
        print(f"  Obs buf shape: {env.robot_low_obs_buf[robot_id].shape}")
    print("="*70 + "\n")
    
    # Load policy (shared by both robots)
    policy_cfg_dict = class_to_dict(train_cfg.policy)
    runner_cfg_dict = class_to_dict(train_cfg.runner)
    actor_critic_class = eval(runner_cfg_dict["policy_class_name"])
    
    # Load pretrained policy
    print("Loading pretrained policy...")
    policy = torch.jit.load(os.path.join(ROOT_DIR, 'model.pt'))
    policy.half()
    policy.eval()
    policy = policy.to(env.device)
    print("Policy loaded successfully!\n")
    
    # DEBUG: Check observation composition
    obs_robot0 = env.get_observations_for_robot(0)
    print(f"\nDEBUG - Observation breakdown for Robot 0:")
    print(f"  Observation dimension: {obs_robot0.shape[1]}")
    print(f"  First 10 elements: {obs_robot0[0, :10].cpu().numpy()}")
    print(f"  Last 10 elements: {obs_robot0[0, -10:].cpu().numpy()}")
    
    # Set up RGBA camera sensor for visualization
    camera_local_transform = gymapi.Transform()
    camera_local_transform.p = gymapi.Vec3(0, -2, 1.5)
    camera_local_transform.r = gymapi.Quat.from_axis_angle(
        gymapi.Vec3(0, 0, 1), np.deg2rad(90))
    camera_props = gymapi.CameraProperties()
    camera_props.width = 512
    camera_props.height = 512
    
    cam_handle = env.gym.create_camera_sensor(env.envs[0], camera_props)
    body_handle = env.gym.get_actor_rigid_body_handle(
        env.envs[0], env.actor_handles[0], 0)
    env.gym.attach_camera_to_body(
        cam_handle, env.envs[0], body_handle, 
        camera_local_transform, gymapi.FOLLOW_TRANSFORM)
    
    img_idx = 0
    video_duration = 200
    num_frames = int(video_duration / env.dt)
    print(f'Gathering {num_frames} frames for video\n')
    video = None
    
    # Metrics tracking
    action_rate = 0
    z_vel = 0
    xy_vel = 0
    
    # OBSERVATION PROCESSING - ADJUSTED FOR 45 DIMENSIONS
    obs_dim = env.robot_low_obs_buf[0].shape[1]
    print(f"\nOBSERVATION PROCESSING SETUP:")
    print(f"  Total observation dim: {obs_dim}")
    
    # Since we only have 45 dimensions, we can't use the full 48+history
    # Let's try different approaches:
    
    # Option 1: Use current observation only (no history)
    num_prop = min(obs_dim, 48)  # Use whatever fits
    num_hist = 10  # Policy expects this, but we'll provide zeros
    
    print(f"  Using num_prop: {num_prop}")
    print(f"  Using num_hist: {num_hist} (will provide zeros for history)")
    print(f"  Policy expects: 48 proprio + 10*48 history = 528 total")
    print(f"  We have: {obs_dim} total dimensions")
    
    # Test policy with our observation structure
    print(f"\nTesting policy compatibility...")
    try:
        # Create test inputs
        test_obs_prop = torch.zeros(1, num_prop, dtype=torch.float16, device=env.device)
        test_obs_hist = torch.zeros(1, num_hist, num_prop, dtype=torch.float16, device=env.device)
        
        test_actions = policy(test_obs_prop, test_obs_hist)
        print(f"  ✓ Policy test successful! Output shape: {test_actions.shape}")
    except Exception as e:
        print(f"  ✗ Policy test failed: {e}")
        # Try alternative approach
        print("  Trying alternative observation processing...")

    for i in range(num_frames):
        # Set commands for each robot
        env.robot_commands[0][:, 0] = 1.0  # Robot 0: 1.0 m/s forward
        env.robot_commands[0][:, 1] = 0.0
        env.robot_commands[0][:, 2] = 0.0
        
        env.robot_commands[1][:, 0] = 1.0  # Robot 1: 0.5 m/s forward  
        env.robot_commands[1][:, 1] = 0.0
        env.robot_commands[1][:, 2] = 0.0
        
        # Get observations for each robot
        obs_robot0 = env.get_observations_for_robot(0)
        obs_robot1 = env.get_observations_for_robot(1)

        print(obs_robot0.shape)
        
        # PROCESS OBSERVATIONS - WORKING VERSION
        try:
            # Method 1: Use available dimensions and pad if needed
            obs_prop_r0 = obs_robot0.half()[:, 3:num_prop]
            obs_prop_r1 = obs_robot1.half()[:, 3:num_prop]
            """
            if num_prop <= obs_dim:
                # We have enough for proprioceptive part
                obs_prop_r0 = obs_robot0.half()[:, 3:num_prop]
                obs_prop_r1 = obs_robot1.half()[:, 3:num_prop]
            else:
                # Pad with zeros if we need more dimensions
                obs_prop_r0 = torch.zeros(obs_robot0.shape[0], num_prop, 
                                         dtype=torch.float16, device=env.device)
                obs_prop_r1 = torch.zeros(obs_robot1.shape[0], num_prop,
                                         dtype=torch.float16, device=env.device)
                obs_prop_r0[:, :obs_dim] = obs_robot0.half()
                obs_prop_r1[:, :obs_dim] = obs_robot1.half()
            """
            
            # Create zero history (we don't have history dimensions)
            """
            obs_hist_r0 = torch.zeros(obs_robot0.shape[0], num_hist, num_prop - 3,
                                     dtype=torch.float16, device=env.device)
            obs_hist_r1 = torch.zeros(obs_robot1.shape[0], num_hist, num_prop - 3,
                                     dtype=torch.float16, device=env.device)
            """
            obs_hist_r0 = obs_robot0.half()[:, -num_hist*num_prop:].view(-1, num_hist, num_prop)[:,:,3:]
            obs_hist_r1 = obs_robot0.half()[:, -num_hist*num_prop:].view(-1, num_hist, num_prop)[:,:,3:]

            # Get actions from policy
            actions_robot0 = policy(obs_prop_r0, obs_hist_r0)
            actions_robot1 = policy(obs_prop_r1, obs_hist_r1)

            print(f'robot0 action:{actions_robot0}')
            print(f'robot1 action:{actions_robot1}')
            
        except Exception as e:
            print(f"Error in observation processing: {e}")
            # Fallback: use zero actions
            actions_robot0 = torch.zeros(obs_robot0.shape[0], 12, 
                                       dtype=torch.float16, device=env.device)
            actions_robot1 = torch.zeros(obs_robot1.shape[0], 12,
                                       dtype=torch.float16, device=env.device)
        
        # Create actions dictionary
        actions_dict = {
            0: actions_robot0,
            1: actions_robot1
        }
        
        # Step environment
        obs_dict, privileged_obs, rewards, costs, dones, infos = env.step(actions_dict)
        
        # Track metrics (using robot 0)
        action_rate += torch.sum(torch.abs(
            env.robot_last_actions[0] - env.robot_actions[0]), dim=1)
        z_vel += torch.square(env.robot_base_lin_vel[0][:, 2])
        xy_vel += torch.sum(torch.square(env.robot_base_ang_vel[0][:, :2]), dim=1)
        
        # Render and record
        env.gym.step_graphics(env.sim)
        env.gym.render_all_camera_sensors(env.sim)
        
        if RECORD_FRAMES:
            img = env.gym.get_camera_image(
                env.sim, env.envs[0], cam_handle, 
                gymapi.IMAGE_COLOR).reshape((512, 512, 4))[:, :, :3]
            
            if video is None:
                video = cv2.VideoWriter(
                    'rotate_record.mp4', 
                    cv2.VideoWriter_fourcc(*'MP4V'),
                    int(1 / env.dt), 
                    (img.shape[1], img.shape[0]))
            
            video.write(img)
            img_idx += 1
        
        # Print progress
        if i % 100 == 0:
            print(f"Step {i}/{num_frames}")
            print(f"  Robot 0 pos: {env.robot_base_pos[0][0, :3].cpu().numpy()}")
            print(f"  Robot 1 pos: {env.robot_base_pos[1][0, :3].cpu().numpy()}")
            print(f"  Robot 0 actions norm: {torch.norm(actions_robot0[0]).item():.3f}")
            print(f"  Robot 1 actions norm: {torch.norm(actions_robot1[0]).item():.3f}")
    
    # Print metrics
    print("\n" + "="*70)
    print("SIMULATION METRICS")
    print("="*70)
    print(f"Action rate: {action_rate / num_frames}")
    print(f"Z velocity: {z_vel / num_frames}")
    print(f"XY angular velocity: {xy_vel / num_frames}")
    print("="*70 + "\n")
    
    if RECORD_FRAMES:
        video.release()
        print("Video saved to: record_multi_robot.mp4\n")
    
    print("Simulation complete!")
    
    # Optional: Test model profiling
    print("\nProfiling policy inference...")
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA
        ]
    ) as prof:
        for i in range(100):
            with torch.no_grad():
                obs_r0 = env.get_observations_for_robot(0)
                obs_prop = torch.zeros(obs_r0.shape[0], 48, dtype=torch.float16, device=env.device)
                obs_prop[:, :min(48, obs_r0.shape[1])] = obs_r0.half()[:, :min(48, obs_r0.shape[1])]
                obs_hist = torch.zeros(obs_r0.shape[0], 10, 48, dtype=torch.float16, device=env.device)
                actions = policy(obs_prop, obs_hist)
    
    print(prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=10))