"""
Payload mass experiment for MultiRobotGo2Env across all terrains
Tests policy performance with different payload masses on multiple terrains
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

# ========== PAYLOAD MASS CONFIGURATIONS ==========
payload_mass_configs = {
    'light': {
        'mass': 2.0,
        'description': 'Light payload (2 kg)',
    },
    'normal': {
        'mass': 5.0,
        'description': 'Normal payload (5 kg)',
    },
    'medium': {
        'mass': 10.0,
        'description': 'Medium payload (10 kg)',
    },
    'heavy': {
        'mass': 15.0,
        'description': 'Heavy payload (15 kg)',
    },
    'very_heavy': {
        'mass': 20.0,
        'description': 'Very heavy payload (20 kg)',
    },
    'extreme': {
        'mass': 30.0,
        'description': 'Extreme payload (30 kg)',
    },
}

quick_test_masses = ['light', 'normal', 'heavy']
quick_test_terrains = ['plane', 'slope_gentle', 'rough_light']
full_experiment_masses = list(payload_mass_configs.keys())
full_experiment_terrains = list(terrain_configs.keys())


# ========== EXPERIMENT CONFIGURATION (EDIT THESE) ==========
# Choose which masses to test: 'quick', 'full', 'single'
MASS_EXPERIMENT_MODE = 'quick'  # Options: 'quick', 'full', 'single'

# If MASS_EXPERIMENT_MODE = 'single', set which mass to test:
SINGLE_MASS = 'normal'

# Choose which terrains to test: 'quick', 'full', 'single'
TERRAIN_EXPERIMENT_MODE = 'quick'  # Options: 'quick', 'full', 'single'

# If TERRAIN_EXPERIMENT_MODE = 'single', set which terrain to test:
SINGLE_TERRAIN = 'plane'

# Number of episodes per configuration
NUM_EPISODES = 3

# Max steps per episode (3000 steps = 60 seconds at 50Hz)
MAX_STEPS = 3000

# Whether to record videos
RECORD_VIDEOS = False

# CUDA device
DEVICE = 'cuda:1'

# Run headless (no viewer)
HEADLESS = True
# ===========================================================


class PayloadMassTester:
    def __init__(self, num_episodes=10, max_steps=3000, device='cuda:1', record_videos=False, headless=True):
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.device = device
        self.record_videos = record_videos
        self.headless = headless
        self.results = []
    
    def create_environment(self, mass_name, mass_config, terrain_type, terrain_config):
        """Create environment with specific payload mass and terrain"""
        try:
            args = get_args()
            
            env_cfg = Go2Config
            env_cfg.env.num_envs = 1
            
            # Set terrain
            env_cfg.terrain.mesh_type = terrain_config['mesh_type']
            env_cfg.terrain.curriculum = False
            env_cfg.terrain.num_rows = 1
            env_cfg.terrain.num_cols = 1
            env_cfg.terrain.terrain_proportions = terrain_config['terrain_proportions']
            
            env_cfg.noise.add_noise = False
            env_cfg.domain_rand.push_robots = False
            env_cfg.targetpos.range = 5.0
            
            # Set payload mass - use domain randomization with fixed mass
            env_cfg.domain_rand.randomize_base_mass = True
            env_cfg.domain_rand.added_mass_range = [mass_config['mass'], mass_config['mass']]  # Fixed mass
            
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
    
    def run_single_episode(self, env, low_policy, high_policy, episode_id, mass_name, terrain_name):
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
            
            # Track payload speed
            max_payload_speed = 0.0
            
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
                
                # Track payload speed
                payload_vel = env.root_states[0, 7:9].cpu().numpy()
                payload_speed = float(np.linalg.norm(payload_vel))
                max_payload_speed = max(max_payload_speed, payload_speed)
                
                # Print progress every 200 steps
                if step % 200 == 0 and step > 0:
                    print(f"    Step {step}: dist={current_dist:.3f}m, min={min_distance:.3f}m, speed={payload_speed:.2f}m/s")
                
                # Check success using env's success_buf
                if env.success_buf[0].item():
                    success = True
                    print(f"    SUCCESS at step {step}! Final dist: {current_dist:.3f}m, max_speed={max_payload_speed:.2f}m/s")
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
                            f'videos/{terrain_name}_{mass_name}_ep_{episode_id}.mp4',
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
                'initial_distance': float(initial_distance),
                'max_payload_speed': float(max_payload_speed)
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
                'initial_distance': 10.0,
                'max_payload_speed': 0.0
            }
    
    def run_mass_on_terrain(self, mass_name, mass_config, terrain_name, terrain_config):
        """Run all episodes for a specific mass on a specific terrain"""
        print(f"\n  {'-'*50}")
        print(f"  Mass: {mass_name} ({mass_config['mass']} kg) on {terrain_name}")
        print(f"  {'-'*50}")
        
        # Create environment
        env = self.create_environment(mass_name, mass_config, terrain_name, terrain_config)
        if env is None:
            print(f"    SKIPPING - environment creation failed")
            return None
        
        # Load policies
        low_policy, high_policy = self.load_policies()
        if low_policy is None or high_policy is None:
            print(f"    SKIPPING - policy loading failed")
            env.gym.destroy_sim(env.sim)
            return None
        
        # Run episodes
        successes = 0
        falls = 0
        timeouts = 0
        episode_data = []
        
        for ep in range(self.num_episodes):
            print(f"\n    Episode {ep+1}/{self.num_episodes}")
            
            result = self.run_single_episode(env, low_policy, high_policy, ep, mass_name, terrain_name)
            episode_data.append(result)
            
            if result['success']:
                successes += 1
            elif result['fell']:
                falls += 1
            elif result['timeout']:
                timeouts += 1
            
            print(f"    Result: {'SUCCESS' if result['success'] else 'FAILED'} - Min dist: {result['min_distance']:.2f}m, Max speed: {result['max_payload_speed']:.2f}m/s")
        
        # Calculate statistics
        success_rate = successes / self.num_episodes * 100
        avg_min_dist = np.mean([d['min_distance'] for d in episode_data])
        avg_max_speed = np.mean([d['max_payload_speed'] for d in episode_data])
        avg_dist_travelled = np.mean([d['distance_travelled'] for d in episode_data])
        
        print(f"\n    Results for {mass_name} ({mass_config['mass']} kg) on {terrain_name}:")
        print(f"      Success Rate: {success_rate:.1f}% ({successes}/{self.num_episodes})")
        print(f"      Falls: {falls}, Timeouts: {timeouts}")
        print(f"      Avg Min Distance: {avg_min_dist:.2f}m")
        print(f"      Avg Max Speed: {avg_max_speed:.2f}m/s")
        print(f"      Avg Distance Travelled: {avg_dist_travelled:.2f}m")
        
        # Cleanup
        env.gym.destroy_sim(env.sim)
        
        return {
            'mass_name': mass_name,
            'mass_kg': mass_config['mass'],
            'terrain': terrain_name,
            'terrain_desc': terrain_config['description'],
            'success_rate': float(success_rate),
            'successes': int(successes),
            'falls': int(falls),
            'timeouts': int(timeouts),
            'total': int(self.num_episodes),
            'avg_min_distance': float(avg_min_dist),
            'avg_max_payload_speed': float(avg_max_speed),
            'avg_distance_travelled': float(avg_dist_travelled)
        }
    
    def run_experiment(self, masses_to_test, terrains_to_test):
        """Run experiment across multiple masses and terrains"""
        all_results = []
        
        for terrain_name in terrains_to_test:
            if terrain_name not in terrain_configs:
                print(f"Skipping unknown terrain: {terrain_name}")
                continue
            
            print(f"\n{'='*60}")
            print(f"Testing on terrain: {terrain_name} - {terrain_configs[terrain_name]['description']}")
            print(f"{'='*60}")
            
            for mass_name in masses_to_test:
                if mass_name not in payload_mass_configs:
                    print(f"  Skipping unknown mass: {mass_name}")
                    continue
                
                result = self.run_mass_on_terrain(
                    mass_name, 
                    payload_mass_configs[mass_name],
                    terrain_name,
                    terrain_configs[terrain_name]
                )
                if result is not None:
                    all_results.append(result)
        
        # Print summary
        print("\n" + "="*110)
        print("PAYLOAD MASS EXPERIMENT SUMMARY (ALL TERRAINS)")
        print("="*110)
        print(f"{'Mass (kg)':<12} {'Terrain':<18} {'Success%':<10} {'S/F/T':<12} {'Min Dist':<10} {'Max Speed':<12}")
        print("-"*110)
        for r in all_results:
            print(f"{r['mass_kg']:<12.1f} {r['terrain']:<18} {r['success_rate']:>6.1f}%{'':<3} "
                  f"{r['successes']:>2}/{r['falls']:<1}/{r['timeouts']:<1} "
                  f"{r['avg_min_distance']:>6.2f}m{'':<2} "
                  f"{r['avg_max_payload_speed']:>6.2f}m/s")
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'payload_mass_results_all_terrains_{timestamp}.json'
        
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
    print("\n" + "="*70)
    print("PAYLOAD MASS EXPERIMENT - ALL TERRAINS")
    print("="*70)
    print(f"Mass Mode: {MASS_EXPERIMENT_MODE}")
    print(f"Terrain Mode: {TERRAIN_EXPERIMENT_MODE}")
    print(f"Episodes per config: {NUM_EPISODES}")
    print(f"Max steps per episode: {MAX_STEPS}")
    print(f"Record videos: {RECORD_VIDEOS}")
    print(f"Device: {DEVICE}")
    print(f"Headless: {HEADLESS}")
    print("="*70)
    
    # Select masses
    if MASS_EXPERIMENT_MODE == 'quick':
        masses_to_test = quick_test_masses
    elif MASS_EXPERIMENT_MODE == 'full':
        masses_to_test = full_experiment_masses
    elif MASS_EXPERIMENT_MODE == 'single':
        if SINGLE_MASS in payload_mass_configs:
            masses_to_test = [SINGLE_MASS]
        else:
            print(f"\nError: Mass '{SINGLE_MASS}' not found")
            sys.exit(1)
    else:
        masses_to_test = quick_test_masses
    
    # Select terrains
    if TERRAIN_EXPERIMENT_MODE == 'quick':
        terrains_to_test = quick_test_terrains
    elif TERRAIN_EXPERIMENT_MODE == 'full':
        terrains_to_test = full_experiment_terrains
    elif TERRAIN_EXPERIMENT_MODE == 'single':
        if SINGLE_TERRAIN in terrain_configs:
            terrains_to_test = [SINGLE_TERRAIN]
        else:
            print(f"\nError: Terrain '{SINGLE_TERRAIN}' not found")
            sys.exit(1)
    else:
        terrains_to_test = quick_test_terrains
    
    print(f"\nTesting masses: {masses_to_test}")
    print(f"Testing terrains: {terrains_to_test}")
    print(f"Total configurations: {len(masses_to_test) * len(terrains_to_test)}")
    
    # Create tester and run
    tester = PayloadMassTester(
        num_episodes=NUM_EPISODES,
        max_steps=MAX_STEPS,
        device=DEVICE,
        record_videos=RECORD_VIDEOS,
        headless=HEADLESS
    )
    
    results = tester.run_experiment(masses_to_test, terrains_to_test)
    
    print("\n" + "="*70)
    print("PAYLOAD MASS EXPERIMENT COMPLETE!")
    print("="*70)