"""
Success rate testing for MultiRobotGo2Env across different terrains
Based on your original go3_env.py
"""

import sys
sys.path.append('/home/jmahmud2/multi_payload_transport')

from isaacgym import gymapi
from isaacgym import gymtorch

import torch
import cv2
import os
import numpy as np
from datetime import datetime
import json
import traceback

from configs.config import Go2Config, Go2PPOCfg
from envs.go3_env import MultiRobotGo2Env
from utils.helpers import get_args, class_to_dict, parse_sim_params
from global_config import ROOT_DIR


# ========== TERRAIN CONFIGURATIONS ==========
terrain_configs = {
    'plane': {
        'mesh_type': 'plane',
        'description': 'Flat plane',
        'terrain_proportions': [0, 0, 0, 0, 0],
    },
    'slope_gentle': {
        'mesh_type': 'trimesh',
        'description': 'Gentle slope',
        'terrain_proportions': [1.0, 0, 0, 0, 0],
    },
    'slope_moderate': {
        'mesh_type': 'trimesh',
        'description': 'Moderate slope',
        'terrain_proportions': [1.0, 0, 0, 0, 0],
    },
    'slope_steep': {
        'mesh_type': 'trimesh',
        'description': 'Steep slope',
        'terrain_proportions': [1.0, 0, 0, 0, 0],
    },
    'rough_light': {
        'mesh_type': 'trimesh',
        'description': 'Light roughness',
        'terrain_proportions': [0, 1.0, 0, 0, 0],
    },
    'rough_medium': {
        'mesh_type': 'trimesh',
        'description': 'Medium roughness',
        'terrain_proportions': [0, 1.0, 0, 0, 0],
    },
    'rough_heavy': {
        'mesh_type': 'trimesh',
        'description': 'Heavy roughness',
        'terrain_proportions': [0, 1.0, 0, 0, 0],
    },
    'rough_slope_gentle': {
        'mesh_type': 'trimesh',
        'description': 'Gentle slope + light roughness',
        'terrain_proportions': [0.5, 0.5, 0, 0, 0],
    },
}

quick_test_terrains = ['plane', 'slope_gentle', 'rough_light']
full_experiment_terrains = list(terrain_configs.keys())


# ========== EXPERIMENT CONFIGURATION (EDIT THESE) ==========
# Choose experiment mode:
#   'quick' - test only plane, slope_gentle, rough_light
#   'full'  - test all terrains
#   'single' - test a specific terrain (set terrain_name below)
EXPERIMENT_MODE = 'quick'  # Options: 'quick', 'full', 'single'

# If EXPERIMENT_MODE = 'single', set which terrain to test:
SINGLE_TERRAIN = 'plane'  # e.g., 'plane', 'slope_gentle', 'rough_light', etc.

# Number of episodes per terrain
NUM_EPISODES = 5

# Max steps per episode (3000 steps = 60 seconds at 50Hz)
MAX_STEPS = 3000

# Whether to record videos
RECORD_VIDEOS = False

# CUDA device
DEVICE = 'cuda:1'

# Run headless (no viewer)
HEADLESS = True
# ===========================================================


class SuccessRateTester:
    def __init__(self, num_episodes=10, max_steps=3000, device='cuda:1', record_videos=False, headless=True):
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.device = device
        self.record_videos = record_videos
        self.headless = headless
        self.results = []
    
    def create_environment(self, terrain_name, terrain_config):
        """Create environment with specified terrain"""
        try:
            args = get_args()
            
            env_cfg = Go2Config
            env_cfg.env.num_envs = 1
            env_cfg.terrain.mesh_type = terrain_config['mesh_type']
            env_cfg.terrain.curriculum = False
            env_cfg.terrain.num_rows = 1
            env_cfg.terrain.num_cols = 1
            env_cfg.terrain.terrain_proportions = terrain_config['terrain_proportions']
            env_cfg.noise.add_noise = False
            env_cfg.domain_rand.push_robots = False
            env_cfg.targetpos.range = 5.0
            
            if terrain_config['mesh_type'] == 'trimesh':
                env_cfg.terrain.terrain_length = 8.0
                env_cfg.terrain.terrain_width = 8.0
            
            sim_params = {"sim": class_to_dict(env_cfg.sim)}
            sim_params = parse_sim_params(args, sim_params)
            
            env = MultiRobotGo2Env(
                cfg=env_cfg,
                sim_params=sim_params,
                physics_engine=args.physics_engine,
                sim_device=self.device,
                headless=self.headless
            )
            
            return env
            
        except Exception as e:
            print(f"  ERROR creating environment: {e}")
            traceback.print_exc()
            return None
    
    def load_policies(self):
        """Load low-level and high-level policies"""
        try:
            print("  Loading low-level policy...")
            low_policy_path = os.path.join(ROOT_DIR, 'model.pt')
            low_policy = torch.jit.load(low_policy_path)
            low_policy.half()
            low_policy.eval()
            low_policy = low_policy.to(self.device)
            
            print("  Loading high-level policy...")
            high_policy_path = os.path.join(ROOT_DIR, 'converted_models/10000_withsquashedgaussian_tanh.pt')
            high_policy = torch.jit.load(high_policy_path)
            high_policy.eval()
            high_policy = high_policy.to(self.device)
            
            return low_policy, high_policy
            
        except Exception as e:
            print(f"  ERROR loading policies: {e}")
            traceback.print_exc()
            return None, None
    
    def run_single_episode(self, env, low_policy, high_policy, episode_id, terrain_name):
        """Run one episode and return success status"""
        
        try:
            env.reset()
            
            steps = 0
            success = False
            fell = False
            timeout = False
            distance_travelled = 0.0
            last_payload_pos = None
            
            payload_pos = env.root_states[0, 0:2].cpu().numpy()
            target_pos = env.command_target_world[0, 0:2].cpu().numpy()
            initial_distance = float(np.linalg.norm(target_pos - payload_pos))
            min_distance = initial_distance
            final_distance = initial_distance
            
            # Video setup
            video = None
            cam_handle = None
            if self.record_videos:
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
                env.gym.attach_camera_to_body(
                    cam_handle, env.envs[0], body_handle, 
                    camera_local_transform, gymapi.FOLLOW_POSITION)
            
            for step in range(self.max_steps):
                # Get high-level observations
                high_obs_r0, current_high_r0, high_hist_r0 = env.get_high_observations(0)
                high_obs_r1, current_high_r1, high_hist_r1 = env.get_high_observations(1)
                
                # Get high-level actions
                with torch.no_grad():
                    if high_hist_r0.numel() == 0:
                        dummy_hist = current_high_r0.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                        flat_hist_r0 = dummy_hist.reshape(dummy_hist.shape[0], -1).half()
                        dummy_hist_r1 = current_high_r1.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                        flat_hist_r1 = dummy_hist_r1.reshape(dummy_hist_r1.shape[0], -1).half()
                    else:
                        flat_hist_r0 = high_hist_r0.reshape(high_hist_r0.shape[0], -1).half()
                        flat_hist_r1 = high_hist_r1.reshape(high_hist_r1.shape[0], -1).half()
                    
                    high_actions_r0 = high_policy(current_high_r0.half(), flat_hist_r0)
                    high_actions_r1 = high_policy(current_high_r1.half(), flat_hist_r1)
                    
                    high_actions_r0 = torch.tanh(torch.clamp(high_actions_r0, min=-3.0, max=3.0))
                    high_actions_r1 = torch.tanh(torch.clamp(high_actions_r1, min=-3.0, max=3.0))
                
                env.robot_commands[0][:, :3] = high_actions_r0
                env.robot_commands[1][:, :3] = high_actions_r1
                
                # Get low-level observations and actions
                _, obs_current_r0, low_hist_r0 = env.get_observations_for_robot(0)
                _, obs_current_r1, low_hist_r1 = env.get_observations_for_robot(1)
                
                with torch.no_grad():
                    if low_hist_r0.numel() == 0:
                        dummy_low = obs_current_r0.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                        flat_low_r0 = dummy_low.reshape(dummy_low.shape[0], -1).half()
                        dummy_low_r1 = obs_current_r1.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                        flat_low_r1 = dummy_low_r1.reshape(dummy_low_r1.shape[0], -1).half()
                    else:
                        flat_low_r0 = low_hist_r0.reshape(low_hist_r0.shape[0], -1).half()
                        flat_low_r1 = low_hist_r1.reshape(low_hist_r1.shape[0], -1).half()
                    
                    actions_r0 = low_policy(obs_current_r0.half(), flat_low_r0)
                    actions_r1 = low_policy(obs_current_r1.half(), flat_low_r1)
                
                actions_dict = {0: actions_r0, 1: actions_r1}
                low_obs, _, rewards, costs, dones, infos, high_obs, high_rewards = env.step(actions_dict)
                
                steps += 1
                
                # Track distance travelled
                current_payload_pos = env.root_states[0, 0:2].cpu().numpy()
                if last_payload_pos is not None:
                    distance_travelled += float(np.linalg.norm(current_payload_pos - last_payload_pos))
                last_payload_pos = current_payload_pos
                
                # Track distance to target
                current_target_pos = env.command_target_world[0, 0:2].cpu().numpy()
                current_dist = float(np.linalg.norm(current_target_pos - current_payload_pos))
                min_distance = min(min_distance, current_dist)
                final_distance = current_dist
                
                # Print progress every 200 steps
                if step % 200 == 0 and step > 0:
                    print(f"    Step {step}: dist={current_dist:.3f}m, min={min_distance:.3f}m")
                
                # Check success using env's success_buf
                if env.success_buf[0].item():
                    success = True
                    print(f"    SUCCESS at step {step}! Final dist: {current_dist:.3f}m")
                    break
                
                # Check fall (termination without timeout)
                if env.reset_buf[0].item() and not env.time_out_buf[0].item():
                    fell = True
                    print(f"    FELL at step {step}!")
                    break
                
                # Check timeout
                if step >= self.max_steps - 1:
                    timeout = True
                    print(f"    TIMEOUT at step {step}!")
                    break
                
                # Record video
                if self.record_videos and cam_handle is not None and step % 20 == 0:
                    env.gym.step_graphics(env.sim)
                    env.gym.render_all_camera_sensors(env.sim)
                    img = env.gym.get_camera_image(
                        env.sim, env.envs[0], cam_handle, 
                        gymapi.IMAGE_COLOR).reshape((768, 1024, 4))[:, :, :3]
                    
                    if video is None:
                        os.makedirs('videos', exist_ok=True)
                        video = cv2.VideoWriter(
                            f'videos/{terrain_name}_ep_{episode_id}.mp4',
                            cv2.VideoWriter_fourcc(*'MP4V'),
                            int(1 / env.dt), 
                            (img.shape[1], img.shape[0]))
                    if video is not None:
                        video.write(img)
            
            if video is not None:
                video.release()
            
            return {
                'success': success,
                'fell': fell,
                'timeout': timeout,
                'steps': steps,
                'final_distance': float(final_distance),
                'min_distance': float(min_distance),
                'distance_travelled': float(distance_travelled),
                'initial_distance': float(initial_distance)
            }
            
        except Exception as e:
            print(f"  ERROR in episode: {e}")
            traceback.print_exc()
            return {
                'success': False,
                'fell': True,
                'timeout': False,
                'steps': 0,
                'final_distance': 10.0,
                'min_distance': 10.0,
                'distance_travelled': 0.0,
                'initial_distance': 10.0
            }
    
    def run_terrain(self, terrain_name, terrain_config):
        """Run all episodes for a terrain"""
        print(f"\n{'='*60}")
        print(f"Testing: {terrain_name} - {terrain_config['description']}")
        print(f"{'='*60}")
        
        # Create environment
        env = self.create_environment(terrain_name, terrain_config)
        if env is None:
            print(f"  SKIPPING {terrain_name} - environment creation failed")
            return None
        
        # Load policies
        low_policy, high_policy = self.load_policies()
        if low_policy is None or high_policy is None:
            print(f"  SKIPPING {terrain_name} - policy loading failed")
            env.gym.destroy_sim(env.sim)
            return None
        
        # Run episodes
        successes = 0
        falls = 0
        timeouts = 0
        episode_data = []
        
        for ep in range(self.num_episodes):
            print(f"\n  Episode {ep+1}/{self.num_episodes}")
            
            result = self.run_single_episode(env, low_policy, high_policy, ep, terrain_name)
            episode_data.append(result)
            
            if result['success']:
                successes += 1
            elif result['fell']:
                falls += 1
            elif result['timeout']:
                timeouts += 1
            
            print(f"    Result: {'SUCCESS' if result['success'] else 'FAILED'} - Final dist: {result['final_distance']:.2f}m, Min dist: {result['min_distance']:.2f}m")
        
        # Calculate statistics
        success_rate = successes / self.num_episodes * 100
        avg_final_dist = np.mean([d['final_distance'] for d in episode_data])
        avg_min_dist = np.mean([d['min_distance'] for d in episode_data])
        avg_dist_travelled = np.mean([d['distance_travelled'] for d in episode_data])
        avg_time = np.mean([d['steps'] * env.dt for d in episode_data if d['success']]) if successes > 0 else 0
        
        print(f"\n  Results for {terrain_name}:")
        print(f"    Success Rate: {success_rate:.1f}% ({successes}/{self.num_episodes})")
        print(f"    Falls: {falls}, Timeouts: {timeouts}")
        print(f"    Avg Final Distance: {avg_final_dist:.2f}m")
        print(f"    Avg Min Distance: {avg_min_dist:.2f}m")
        print(f"    Avg Distance Travelled: {avg_dist_travelled:.2f}m")
        print(f"    Avg Time to Success: {avg_time:.1f}s")
        
        # Cleanup
        env.gym.destroy_sim(env.sim)
        
        return {
            'terrain': terrain_name,
            'description': terrain_config['description'],
            'success_rate': float(success_rate),
            'successes': int(successes),
            'falls': int(falls),
            'timeouts': int(timeouts),
            'total': int(self.num_episodes),
            'avg_final_distance': float(avg_final_dist),
            'avg_min_distance': float(avg_min_dist),
            'avg_distance_travelled': float(avg_dist_travelled),
            'avg_success_time': float(avg_time)
        }
    
    def run_experiment(self, terrains):
        """Run experiment on multiple terrains"""
        all_results = []
        
        for terrain_name in terrains:
            if terrain_name not in terrain_configs:
                print(f"Skipping unknown terrain: {terrain_name}")
                continue
            
            result = self.run_terrain(terrain_name, terrain_configs[terrain_name])
            if result is not None:
                all_results.append(result)
        
        # Print summary
        print("\n" + "="*80)
        print("SUCCESS RATE SUMMARY")
        print("="*80)
        print(f"{'Terrain':<20} {'Success Rate':<15} {'Success/Fall/Time':<20} {'Final Dist':<12} {'Min Dist':<12}")
        print("-"*80)
        for r in all_results:
            print(f"{r['terrain']:<20} {r['success_rate']:>6.1f}%{'':<8} "
                  f"{r['successes']:>3}/{r['falls']:<2}/{r['timeouts']:<2} "
                  f"{r['avg_final_distance']:>6.2f}m{'':<5} "
                  f"{r['avg_min_distance']:>6.2f}m")
        
        # Save results (convert numpy types to Python native types)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'success_rate_results_{timestamp}.json'
        
        # Convert all numpy types to Python native types for JSON serialization
        serializable_results = []
        for r in all_results:
            serializable_result = {}
            for key, value in r.items():
                if isinstance(value, np.floating):
                    serializable_result[key] = float(value)
                elif isinstance(value, np.integer):
                    serializable_result[key] = int(value)
                else:
                    serializable_result[key] = value
            serializable_results.append(serializable_result)
        
        with open(filename, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        print(f"\nResults saved to: {filename}")
        
        return all_results


if __name__ == '__main__':
    # ========== CONFIGURE YOUR EXPERIMENT HERE ==========
    # Edit these variables at the top of the file to configure your experiment
    
    print("\n" + "="*60)
    print("SUCCESS RATE EXPERIMENT")
    print("="*60)
    print(f"Mode: {EXPERIMENT_MODE}")
    print(f"Episodes per terrain: {NUM_EPISODES}")
    print(f"Max steps per episode: {MAX_STEPS}")
    print(f"Record videos: {RECORD_VIDEOS}")
    print(f"Device: {DEVICE}")
    print(f"Headless: {HEADLESS}")
    print("="*60)
    
    # Select terrains based on mode
    if EXPERIMENT_MODE == 'quick':
        terrains = quick_test_terrains
        print(f"Testing terrains: {quick_test_terrains}")
    elif EXPERIMENT_MODE == 'full':
        terrains = full_experiment_terrains
        print(f"Testing ALL terrains: {len(terrains)} terrains")
    elif EXPERIMENT_MODE == 'single':
        if SINGLE_TERRAIN in terrain_configs:
            terrains = [SINGLE_TERRAIN]
            print(f"Testing single terrain: {SINGLE_TERRAIN}")
        else:
            print(f"Error: '{SINGLE_TERRAIN}' not found in terrain_configs")
            print(f"Available terrains: {list(terrain_configs.keys())}")
            sys.exit(1)
    else:
        print(f"Error: Unknown EXPERIMENT_MODE '{EXPERIMENT_MODE}'")
        print("Options: 'quick', 'full', 'single'")
        sys.exit(1)
    
    # Create tester and run
    tester = SuccessRateTester(
        num_episodes=NUM_EPISODES,
        max_steps=MAX_STEPS,
        device=DEVICE,
        record_videos=RECORD_VIDEOS,
        headless=HEADLESS
    )
    
    results = tester.run_experiment(terrains)
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE!")
    print("="*60)