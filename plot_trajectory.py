"""
Plot trajectory data from a single episode
Run with: python plot_trajectory.py <terrain_name> <episode_number>
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

def plot_trajectory(trajectory_file):
    """Plot trajectory from saved numpy file"""
    
    if not os.path.exists(trajectory_file):
        print(f"File not found: {trajectory_file}")
        print("To save trajectories, add this to run_single_episode:")
        print("  # After episode, save trajectory")
        print("  np.save(f'trajectory_{terrain_name}_ep_{episode_id}.npy', trajectory_data)")
        return
    
    data = np.load(trajectory_file)
    
    # Assuming data contains: [timestep, x, y, dist_to_target, success_flag]
    timesteps = data[:, 0]
    x_pos = data[:, 1]
    y_pos = data[:, 2]
    distances = data[:, 3]
    success = data[-1, 4] > 0
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # XY Trajectory
    axes[0].plot(x_pos, y_pos, 'b-', linewidth=1, alpha=0.7)
    axes[0].scatter(x_pos[0], y_pos[0], color='green', s=100, label='Start', marker='o')
    axes[0].scatter(x_pos[-1], y_pos[-1], color='red' if not success else 'green', 
                   s=100, label='End', marker='x')
    axes[0].set_xlabel('X Position (m)')
    axes[0].set_ylabel('Y Position (m)')
    axes[0].set_title('Robot Trajectory')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].axis('equal')
    
    # Distance over time
    axes[1].plot(timesteps, distances, 'b-', linewidth=1.5)
    axes[1].axhline(y=0.2, color='red', linestyle='--', label='Success Threshold (0.2m)')
    axes[1].set_xlabel('Time (steps)')
    axes[1].set_ylabel('Distance to Target (m)')
    axes[1].set_title('Distance to Target Over Time')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Distance zoomed in near threshold
    close_indices = distances < 1.0
    if np.any(close_indices):
        axes[2].plot(timesteps[close_indices], distances[close_indices], 'b-', linewidth=1.5)
        axes[2].axhline(y=0.2, color='red', linestyle='--', label='Success Threshold')
        axes[2].set_xlabel('Time (steps)')
        axes[2].set_ylabel('Distance to Target (m)')
        axes[2].set_title('Close Approach (Zoomed)')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('trajectory_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Success: {success}")
    print(f"Min distance: {np.min(distances):.3f}m")
    print(f"Final distance: {distances[-1]:.3f}m")

if __name__ == '__main__':
    if len(sys.argv) > 1:
        plot_trajectory(sys.argv[1])
    else:
        print("Usage: python plot_trajectory.py <trajectory_file.npy>")