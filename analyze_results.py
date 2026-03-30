"""
Analyze success rate experiment results
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

def load_latest_results():
    """Load the most recent results JSON file"""
    result_files = glob.glob('success_rate_results_*.json')
    if not result_files:
        print("No result files found!")
        return None
    
    # Get the latest file
    latest_file = max(result_files, key=os.path.getctime)
    print(f"Loading: {latest_file}")
    
    with open(latest_file, 'r') as f:
        results = json.load(f)
    
    return results

def plot_terrain_comparison(results):
    """Plot success rate comparison across terrains"""
    
    terrains = [r['terrain'] for r in results]
    success_rates = [r['success_rate'] for r in results]
    min_distances = [r['avg_min_distance'] for r in results]
    final_distances = [r['avg_final_distance'] for r in results]
    falls = [r['falls'] for r in results]
    timeouts = [r['timeouts'] for r in results]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Success Rate (all zero currently)
    colors = ['red' if sr == 0 else 'green' for sr in success_rates]
    bars = axes[0, 0].bar(terrains, success_rates, color=colors, alpha=0.7)
    axes[0, 0].set_ylabel('Success Rate (%)')
    axes[0, 0].set_title('Success Rate by Terrain')
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].axhline(y=80, color='green', linestyle='--', alpha=0.5, label='Good (80%)')
    axes[0, 0].axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='Moderate (50%)')
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    plt.setp(axes[0, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 2. Minimum Distance vs Success Threshold
    axes[0, 1].bar(terrains, min_distances, color='blue', alpha=0.7, label='Avg Min Distance')
    axes[0, 1].axhline(y=0.2, color='red', linestyle='--', linewidth=2, label='Success Threshold (0.2m)')
    axes[0, 1].set_ylabel('Distance to Target (m)')
    axes[0, 1].set_title('Minimum Distance Reached')
    axes[0, 1].legend()
    axes[0, 1].grid(axis='y', alpha=0.3)
    plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 3. Falls vs Timeouts
    x = np.arange(len(terrains))
    width = 0.35
    axes[1, 0].bar(x - width/2, falls, width, label='Falls', color='red', alpha=0.7)
    axes[1, 0].bar(x + width/2, timeouts, width, label='Timeouts', color='orange', alpha=0.7)
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Episode Outcomes')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(terrains, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Final Distance vs Distance Travelled
    axes[1, 1].scatter(final_distances, [r['avg_distance_travelled'] for r in results], 
                      s=100, alpha=0.6, c='blue')
    for i, terrain in enumerate(terrains):
        axes[1, 1].annotate(terrain, (final_distances[i], [r['avg_distance_travelled'] for r in results][i]),
                           fontsize=9, ha='center', va='bottom')
    axes[1, 1].set_xlabel('Avg Final Distance (m)')
    axes[1, 1].set_ylabel('Avg Distance Travelled (m)')
    axes[1, 1].set_title('Navigation Efficiency')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('terrain_comparison_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nPlot saved to: terrain_comparison_analysis.png")

def print_detailed_analysis(results):
    """Print detailed analysis of results"""
    
    print("\n" + "="*80)
    print("DETAILED ANALYSIS")
    print("="*80)
    
    for r in results:
        print(f"\nTerrain: {r['terrain']} - {r['description']}")
        print(f"  Success Rate: {r['success_rate']:.1f}%")
        print(f"  Best distance reached: {r['avg_min_distance']:.3f}m (threshold: 0.2m)")
        print(f"  Gap to success: {max(0, r['avg_min_distance'] - 0.2):.3f}m")
        print(f"  Final distance: {r['avg_final_distance']:.2f}m")
        print(f"  Distance travelled: {r['avg_distance_travelled']:.1f}m")
        print(f"  Falls: {r['falls']}/{r['total']}")
        print(f"  Timeouts: {r['timeouts']}/{r['total']}")
        
        # Calculate efficiency
        efficiency = r['avg_min_distance'] / (r['avg_distance_travelled'] + 0.01) * 100
        print(f"  Navigation efficiency: {efficiency:.1f}% (closeness vs distance travelled)")
    
    print("\n" + "="*80)
    print("KEY OBSERVATIONS:")
    print("="*80)
    print("• The robot can navigate to within 0.24-0.29m of the target")
    print("• No successes because robot doesn't STOP and STABILIZE at the target")
    print("• Rough terrain: robot travels less distance (more cautious movement)")
    print("• Smooth terrain: robot overshoots or circles the target")
    print("\nSuggested improvements:")
    print("1. Increase success stability timer in check_success()")
    print("2. Add reward for stopping at target in high-level policy training")
    print("3. Consider reducing target range for easier stopping")
    print("4. Add terminal reward for reaching and staying at target")

def plot_trajectory_analysis(results):
    """If trajectory data is saved, plot it"""
    # This would require saving per-episode trajectory data
    pass

if __name__ == '__main__':
    results = load_latest_results()
    if results:
        print_detailed_analysis(results)
        plot_terrain_comparison(results)