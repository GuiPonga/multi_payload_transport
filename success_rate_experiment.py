"""
Success rate testing for MultiRobotGo2Env across different terrains
"""

import sys
sys.path.append('/home/jmahmud2/multi_payload_transport')

# ========== IMPORT ISAACGYM FIRST (CRITICAL) ==========
from isaacgym import gymapi
from isaacgym import gymtorch

# ========== THEN IMPORT TORCH ==========
import torch

# ========== THEN OTHER LIBRARIES ==========
import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime
import json
from tqdm import tqdm

# ========== THEN PROJECT MODULES ==========
from configs.config import Go2Config, Go2PPOCfg
from envs.go3_env import MultiRobotGo2Env
from utils.helpers import get_args, class_to_dict, parse_sim_params
from global_config import ROOT_DIR
from terrain_configs import terrain_configs, quick_test_terrains, full_experiment_terrains

# Import policy modules
from modules.actor_critic import ActorCriticBarlowTwins
from modules.high_level_actor_critic import HighLevelActor


class SuccessRateTester:
    """Test success rate of policy across different terrain configurations"""
    
    def __init__(self, 
                 num_episodes=50, 
                 max_steps_per_episode=1000, 
                 device='cuda:1', 
                 record_videos=False,
                 low_policy_path=None,
                 high_policy_path=None):
        """
        Args:
            num_episodes: Number of episodes to run per terrain
            max_steps_per_episode: Maximum steps per episode (20 sec at 50Hz = 1000 steps)
            device: CUDA device to use
            record_videos: Whether to record videos of episodes
            low_policy_path: Path to low-level policy .pt file
            high_policy_path: Path to high-level policy .pt file
        """
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.device = device
        self.record_videos = record_videos
        self.results = []
        
        # Set policy paths
        if low_policy_path is None:
            self.low_policy_path = os.path.join(ROOT_DIR, 'model.pt')
        else:
            self.low_policy_path = low_policy_path
            
        if high_policy_path is None:
            self.high_policy_path = os.path.join(ROOT_DIR, 'converted_models/10000_withsquashedgaussian_tanh.pt')
        else:
            self.high_policy_path = high_policy_path
        
    def configure_terrain(self, env_cfg, terrain_name, terrain_config):
        """Configure environment for specific terrain"""
        env_cfg.terrain.mesh_type = terrain_config['mesh_type']
        
        # Set terrain proportions based on terrain type
        if terrain_config['mesh_type'] == 'trimesh':
            env_cfg.terrain.terrain_proportions = terrain_config['terrain_proportions']
        
        # Disable curriculum for consistent testing
        env_cfg.terrain.curriculum = False
        
        return env_cfg
    
    def load_policies(self, env):
        """Load low-level and high-level policies"""
        
        # Load low-level policy (ActorCriticBarlowTwins)
        print("Loading low-level policy...")
        low_policy = ActorCriticBarlowTwins(
            num_prop=env.cfg.env.n_proprio,
            num_scan=env.cfg.env.n_scan,
            num_critic_obs=env.cfg.env.num_observations,
            num_priv_latent=env.cfg.env.n_priv_latent,
            num_hist=env.cfg.env.history_len,
            num_actions=env.cfg.env.num_actions,
            activation='elu',
            priv_encoder_dims=[],
            teacher_act=False,
            imi_flag=False,
            num_costs=env.cfg.cost.num_costs
        )
        
        # Load weights
        checkpoint = torch.load(self.low_policy_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            low_policy.load_state_dict(checkpoint['model_state_dict'])
        else:
            low_policy.load_state_dict(checkpoint)
        
        low_policy = low_policy.to(self.device)
        low_policy.eval()
        print("Low-level policy loaded successfully!")
        
        # Load high-level policy (HighLevelActor)
        print("Loading high-level policy...")
        
        # Get observation dimension from environment
        obs_dim = env.num_highobs  # 26 from config
        num_robots = env.num_robots_per_env  # 2
        num_actions = env.cfg.env.num_high_actions  # 3 (vx, vy, wz)
        actor_hidden_dims = [512, 256, 128]
        
        high_policy = HighLevelActor(
            obs_dim=obs_dim,
            num_robots=num_robots,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            activation='elu',
            device=self.device
        )
        
        # Load weights
        high_checkpoint = torch.load(self.high_policy_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if isinstance(high_checkpoint, dict):
            if 'model_state_dict' in high_checkpoint:
                high_policy.load_state_dict(high_checkpoint['model_state_dict'])
            elif 'actor_state_dict' in high_checkpoint:
                high_policy.load_state_dict(high_checkpoint['actor_state_dict'])
            else:
                high_policy.load_state_dict(high_checkpoint)
        else:
            # If it's a traced JIT model
            high_policy = high_checkpoint
        
        high_policy = high_policy.to(self.device)
        high_policy.eval()
        print("High-level policy loaded successfully!")
        
        return low_policy, high_policy
    
    def run_single_episode(self, env, low_policy, high_policy, episode_id, terrain_name):
        """
        Run a single episode and return success status and metrics
        
        Returns:
            dict: Episode results
        """
        # Reset environment
        env.reset()
        
        # Initialize tracking
        steps_taken = 0
        success = False
        final_distance = None
        success_time = None
        fell = False
        distance_travelled = 0.0
        last_payload_pos = None
        
        # For distance tracking
        payload_pos = env.root_states[0, 0:2].cpu().numpy()
        target_pos = env.command_target_world[0, 0:2].cpu().numpy()
        initial_distance = np.linalg.norm(target_pos - payload_pos)
        min_distance = initial_distance
        
        # Setup video recording if enabled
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
        
        # Main episode loop
        for step in range(self.max_steps_per_episode):
            # Get high-level observations
            high_obs_r0, current_high_r0, high_hist_r0 = env.get_high_observations(0)
            high_obs_r1, current_high_r1, high_hist_r1 = env.get_high_observations(1)
            
            # Prepare observation dictionary for high-level policy
            obs_dict = {
                0: current_high_r0,
                1: current_high_r1
            }
            
            # Get payload state (for high-level policy)
            payload_state = env.root_states[:, 0:3]  # [batch_size, 3]
            
            # Get high-level actions
            with torch.no_grad():
                if isinstance(high_policy, HighLevelActor):
                    # Use the HighLevelActor forward method
                    mean, std = high_policy(obs_dict, payload_state)
                    # Sample from distribution
                    dist = torch.distributions.Normal(mean, std)
                    high_actions = dist.sample()
                    # Clamp to reasonable range
                    high_actions = torch.clamp(high_actions, -3.0, 3.0)
                    
                    # Split actions for each robot
                    actions_per_robot = high_actions.view(-1, env.num_robots_per_env, env.cfg.env.num_high_actions)
                    high_actions_r0 = actions_per_robot[:, 0, :]
                    high_actions_r1 = actions_per_robot[:, 1, :]
                    
                else:
                    # Handle JIT traced model (older format)
                    # Need to flatten observations for JIT model
                    obs_r0_flat = current_high_r0
                    obs_r1_flat = current_high_r1
                    # Combined input for JIT model (if it expects single input)
                    combined_obs = torch.cat([obs_r0_flat, obs_r1_flat, payload_state], dim=-1)
                    high_actions = high_policy(combined_obs)
                    high_actions = torch.clamp(high_actions, -3.0, 3.0)
                    actions_per_robot = high_actions.view(-1, env.num_robots_per_env, env.cfg.env.num_high_actions)
                    high_actions_r0 = actions_per_robot[:, 0, :]
                    high_actions_r1 = actions_per_robot[:, 1, :]
            
            # Update robot commands
            env.robot_commands[0][:, :3] = high_actions_r0
            env.robot_commands[1][:, :3] = high_actions_r1
            
            # Get low-level observations
            _, obs_current_r0, low_hist_r0 = env.get_observations_for_robot(0)
            _, obs_current_r1, low_hist_r1 = env.get_observations_for_robot(1)
            
            # Get low-level actions
            with torch.no_grad():
                # For low-level policy, we need to flatten history
                # The low-level policy expects: obs_current and flat_hist
                if low_hist_r0.numel() == 0:
                    dummy_low = obs_current_r0.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                    flat_low_r0 = dummy_low.reshape(dummy_low.shape[0], -1).half()
                    dummy_low_r1 = obs_current_r1.unsqueeze(1).repeat(1, env.cfg.env.history_len, 1)
                    flat_low_r1 = dummy_low_r1.reshape(dummy_low_r1.shape[0], -1).half()
                else:
                    flat_low_r0 = low_hist_r0.reshape(low_hist_r0.shape[0], -1).half()
                    flat_low_r1 = low_hist_r1.reshape(low_hist_r1.shape[0], -1).half()
                
                # Full observation for low-level policy
                full_obs_r0 = torch.cat([obs_current_r0.half(), flat_low_r0], dim=-1)
                full_obs_r1 = torch.cat([obs_current_r1.half(), flat_low_r1], dim=-1)
                
                actions_r0 = low_policy.act_teacher(full_obs_r0)
                actions_r1 = low_policy.act_teacher(full_obs_r1)
            
            # Step environment
            actions_dict = {0: actions_r0, 1: actions_r1}
            low_obs, _, rewards, costs, dones, infos, high_obs, high_rewards = env.step(actions_dict)
            
            steps_taken += 1
            
            # Track distance travelled
            current_payload_pos = env.root_states[0, 0:2].cpu().numpy()
            if last_payload_pos is not None:
                distance_travelled += np.linalg.norm(current_payload_pos - last_payload_pos)
            last_payload_pos = current_payload_pos
            
            # Track minimum distance to target
            current_target_pos = env.command_target_world[0, 0:2].cpu().numpy()
            current_dist = np.linalg.norm(current_target_pos - current_payload_pos)
            min_distance = min(min_distance, current_dist)
            
            # Check for success
            if env.success_buf[0].item():
                success = True
                success_time = step * env.dt
                final_distance = current_dist
                break
            
            # Check for termination (fall)
            if env.reset_buf[0].item() and not env.time_out_buf[0].item():
                fell = True
                final_distance = current_dist
                break
            
            # Record video frame
            if self.record_videos and cam_handle is not None:
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                
                img = env.gym.get_camera_image(
                    env.sim, env.envs[0], cam_handle, 
                    gymapi.IMAGE_COLOR).reshape((768, 1024, 4))[:, :, :3]
                
                if video is None:
                    video = cv2.VideoWriter(
                        f'videos/{terrain_name}_episode_{episode_id}.mp4',
                        cv2.VideoWriter_fourcc(*'MP4V'),
                        int(1 / env.dt), 
                        (img.shape[1], img.shape[0]))
                video.write(img)
        
        # Get final distance if not set
        if final_distance is None:
            final_payload_pos = env.root_states[0, 0:2].cpu().numpy()
            final_target_pos = env.command_target_world[0, 0:2].cpu().numpy()
            final_distance = np.linalg.norm(final_target_pos - final_payload_pos)
        
        # Clean up video
        if self.record_videos and video is not None:
            video.release()
            if not success:
                print(f"  Video saved: videos/{terrain_name}_episode_{episode_id}.mp4")
        
        return {
            'terrain': terrain_name,
            'episode': episode_id,
            'success': success,
            'steps': steps_taken,
            'time': steps_taken * env.dt,
            'final_distance': final_distance,
            'initial_distance': initial_distance,
            'min_distance': min_distance,
            'distance_travelled': distance_travelled,
            'fell': fell,
            'timeout': steps_taken >= self.max_steps_per_episode
        }
    
    def run_terrain_experiment(self, terrain_name, terrain_config, env_cfg, args):
        """Run all episodes for a single terrain"""
        print(f"\n{'='*60}")
        print(f"Testing terrain: {terrain_name} - {terrain_config['description']}")
        print(f"{'='*60}")
        
        # Configure terrain
        env_cfg = self.configure_terrain(env_cfg, terrain_name, terrain_config)
        
        # Create environment
        sim_params = {"sim": class_to_dict(env_cfg.sim)}
        sim_params = parse_sim_params(args, sim_params)
        
        env = MultiRobotGo2Env(
            cfg=env_cfg,
            sim_params=sim_params,
            physics_engine=args.physics_engine,
            sim_device=self.device,
            headless=args.headless
        )
        
        # Load policies
        low_policy, high_policy = self.load_policies(env)
        
        # Run episodes
        episode_results = []
        success_count = 0
        
        for ep in tqdm(range(self.num_episodes), desc=f"  Episodes"):
            result = self.run_single_episode(env, low_policy, high_policy, ep, terrain_name)
            episode_results.append(result)
            if result['success']:
                success_count += 1
        
        # Calculate statistics
        success_rate = success_count / self.num_episodes * 100
        
        # Calculate additional metrics
        avg_final_distance = np.mean([r['final_distance'] for r in episode_results])
        avg_time = np.mean([r['time'] for r in episode_results if r['success']]) if success_count > 0 else 0
        avg_distance_travelled = np.mean([r['distance_travelled'] for r in episode_results])
        
        print(f"\n  Results for {terrain_name}:")
        print(f"    Success Rate: {success_rate:.1f}% ({success_count}/{self.num_episodes})")
        print(f"    Avg Final Distance: {avg_final_distance:.2f}m")
        print(f"    Avg Time to Success: {avg_time:.2f}s")
        print(f"    Avg Distance Travelled: {avg_distance_travelled:.2f}m")
        
        # Clean up
        env.gym.destroy_sim(env.sim)
        
        return {
            'terrain': terrain_name,
            'description': terrain_config['description'],
            'num_episodes': self.num_episodes,
            'success_count': success_count,
            'success_rate': success_rate,
            'avg_final_distance': avg_final_distance,
            'avg_success_time': avg_time,
            'avg_distance_travelled': avg_distance_travelled,
            'episode_results': episode_results
        }
    
    def run_full_experiment(self, terrains_to_test=None):
        """Run experiments on all specified terrains"""
        
        # Use provided terrain list or default to all
        if terrains_to_test is None:
            terrains_to_test = full_experiment_terrains
        
        # Parse arguments
        args = get_args()
        
        # Setup base config
        env_cfg = Go2Config
        env_cfg.env.num_envs = 1  # Single environment for testing
        env_cfg.terrain.mesh_type = 'plane'  # Will be overridden per terrain
        env_cfg.terrain.curriculum = False
        env_cfg.noise.add_noise = False
        env_cfg.domain_rand.push_robots = False
        
        # Create videos directory if needed
        if self.record_videos:
            os.makedirs('videos', exist_ok=True)
        
        # Run experiments
        all_results = []
        
        for terrain_name in terrains_to_test:
            if terrain_name not in terrain_configs:
                print(f"Warning: Terrain '{terrain_name}' not found in configs. Skipping.")
                continue
            
            result = self.run_terrain_experiment(
                terrain_name, 
                terrain_configs[terrain_name], 
                env_cfg, 
                args
            )
            all_results.append(result)
        
        # Generate summary table
        self.generate_summary_table(all_results)
        
        # Save results to file
        self.save_results(all_results)
        
        return all_results
    
    def generate_summary_table(self, results):
        """Generate and print summary table"""
        print("\n" + "="*100)
        print("SUCCESS RATE SUMMARY")
        print("="*100)
        
        # Create DataFrame
        data = []
        for r in results:
            data.append({
                'Terrain': r['terrain'],
                'Description': r['description'],
                'Episodes': r['num_episodes'],
                'Success': r['success_count'],
                'Failures': r['num_episodes'] - r['success_count'],
                'Success Rate (%)': f"{r['success_rate']:.1f}%",
                'Avg Final Dist (m)': f"{r['avg_final_distance']:.2f}",
                'Avg Success Time (s)': f"{r['avg_success_time']:.2f}",
                'Avg Distance Travelled (m)': f"{r['avg_distance_travelled']:.2f}"
            })
        
        df = pd.DataFrame(data)
        
        # Print table
        print(df.to_string(index=False))
        
        # Also print formatted table for easy copy
        print("\n" + "-"*100)
        print("FORMATTED TABLE (for copying):")
        print("-"*100)
        print(f"{'Terrain':<20} {'Success Rate':<15} {'Success/Fail':<15} {'Final Dist':<12} {'Time to Success':<15}")
        print("-"*100)
        for r in results:
            print(f"{r['terrain']:<20} {r['success_rate']:>6.1f}%{'':<8} "
                  f"{r['success_count']:>3}/{r['num_episodes'] - r['success_count']:<3} "
                  f"{r['avg_final_distance']:>6.2f}m{'':<5} "
                  f"{r['avg_success_time']:>6.2f}s")
        
        # Create visualization
        self.plot_results(results)
    
    def plot_results(self, results):
        """Create bar charts of success rates"""
        import matplotlib.pyplot as plt
        
        terrains = [r['terrain'] for r in results]
        success_rates = [r['success_rate'] for r in results]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Bar chart
        colors = ['green' if sr >= 80 else 'orange' if sr >= 50 else 'red' for sr in success_rates]
        bars = axes[0].bar(terrains, success_rates, color=colors)
        axes[0].set_ylabel('Success Rate (%)')
        axes[0].set_title('Success Rate by Terrain Type')
        axes[0].set_ylim(0, 105)
        axes[0].axhline(y=80, color='green', linestyle='--', alpha=0.5, label='Good (80%)')
        axes[0].axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='Moderate (50%)')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # Rotate x labels if needed
        plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Scatter plot of final distance vs success rate
        final_distances = [r['avg_final_distance'] for r in results]
        axes[1].scatter(success_rates, final_distances, s=100, alpha=0.6)
        for i, terrain in enumerate(terrains):
            axes[1].annotate(terrain, (success_rates[i], final_distances[i]), 
                            fontsize=8, ha='center', va='bottom')
        axes[1].set_xlabel('Success Rate (%)')
        axes[1].set_ylabel('Avg Final Distance (m)')
        axes[1].set_title('Success Rate vs Final Distance')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('success_rate_results.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print("\nPlot saved to: success_rate_results.png")
    
    def save_results(self, results):
        """Save results to JSON file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'success_rate_results_{timestamp}.json'
        
        # Convert to serializable format
        serializable_results = []
        for r in results:
            serializable_results.append({
                'terrain': r['terrain'],
                'description': r['description'],
                'num_episodes': r['num_episodes'],
                'success_count': r['success_count'],
                'success_rate': r['success_rate'],
                'avg_final_distance': r['avg_final_distance'],
                'avg_success_time': r['avg_success_time'],
                'avg_distance_travelled': r['avg_distance_travelled']
            })
        
        with open(filename, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"\nResults saved to: {filename}")


if __name__ == '__main__':
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_episodes', type=int, default=50, help='Number of episodes per terrain')
    parser.add_argument('--terrain', type=str, default=None, help='Specific terrain to test (default: all)')
    parser.add_argument('--record', action='store_true', help='Record videos of episodes')
    parser.add_argument('--quick', action='store_true', help='Run quick test (only 4 terrains)')
    parser.add_argument('--device', type=str, default='cuda:1', help='CUDA device')
    parser.add_argument('--low_policy', type=str, default=None, help='Path to low-level policy')
    parser.add_argument('--high_policy', type=str, default=None, help='Path to high-level policy')
    args = parser.parse_args()
    
    # Select terrains to test
    if args.terrain:
        terrains = [args.terrain]
    elif args.quick:
        terrains = quick_test_terrains
    else:
        terrains = full_experiment_terrains
    
    # Create tester and run
    tester = SuccessRateTester(
        num_episodes=args.num_episodes,
        device=args.device,
        record_videos=args.record,
        low_policy_path=args.low_policy,
        high_policy_path=args.high_policy
    )
    
    results = tester.run_full_experiment(terrains_to_test=terrains)
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE!")
    print("="*60)