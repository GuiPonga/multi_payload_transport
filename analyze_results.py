"""
Analyze success rate experiment results
Loads and visualizes results from success_rate_experiment and payload_mass_experiment
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from datetime import datetime


def load_latest_results(pattern):
    """Load the most recent results JSON file matching pattern"""
    result_files = glob.glob(pattern)
    if not result_files:
        print(f"No result files found matching: {pattern}")
        return None
    
    # Get the latest file
    latest_file = max(result_files, key=os.path.getctime)
    print(f"Loading: {latest_file}")
    
    with open(latest_file, 'r') as f:
        results = json.load(f)
    
    return results, latest_file


def analyze_success_rate_results(results):
    """Analyze success rate experiment results"""
    
    if not results:
        return
    
    print("\n" + "="*80)
    print("SUCCESS RATE EXPERIMENT ANALYSIS")
    print("="*80)
    
    # Extract data
    terrains = [r['terrain'] for r in results]
    success_rates = [r['success_rate'] for r in results]
    min_distances = [r.get('avg_min_distance', r.get('avg_min_dist', 0)) for r in results]
    zone_rates = [r.get('zone_rate', 0) for r in results]
    stability_timers = [r.get('avg_max_stability_timer', 0) for r in results]
    distances_travelled = [r.get('avg_distance_travelled', 0) for r in results]
    falls = [r.get('falls', 0) for r in results]
    timeouts = [r.get('timeouts', 0) for r in results]
    
    # Print detailed analysis
    print("\n" + "-"*80)
    print("PER-TERRAIN DETAILS")
    print("-"*80)
    print(f"{'Terrain':<20} {'Success%':<10} {'Zone%':<10} {'Min Dist':<12} {'Stability':<12} {'Distance':<12} {'F/T':<10}")
    print("-"*80)
    for i, terrain in enumerate(terrains):
        print(f"{terrain:<20} {success_rates[i]:>6.1f}%{'':<3} "
              f"{zone_rates[i]:>6.1f}%{'':<3} "
              f"{min_distances[i]:>6.2f}m{'':<3} "
              f"{stability_timers[i]:>6.3f}s{'':<3} "
              f"{distances_travelled[i]:>6.1f}m{'':<3} "
              f"{falls[i]:>2}/{timeouts[i]:<2}")
    
    # Key observations
    print("\n" + "="*80)
    print("KEY OBSERVATIONS")
    print("="*80)
    
    avg_min_dist = np.mean(min_distances)
    min_min_dist = np.min(min_distances)
    best_terrain = terrains[np.argmin(min_distances)]
    
    print(f"• Average minimum distance: {avg_min_dist:.3f}m")
    print(f"• Best minimum distance: {min_min_dist:.3f}m on {best_terrain}")
    print(f"• Success threshold: 0.25m")
    print(f"• {'✓' if min_min_dist < 0.25 else '✗'} Best terrain reaches threshold: {min_min_dist < 0.25}")
    
    if any(zone_rates):
        print(f"• Average zone entry rate: {np.mean(zone_rates):.1f}%")
    
    if any(stability_timers):
        stable_enough = [t for t in stability_timers if t > 0.1]
        print(f"• {'✓' if stable_enough else '✗'} Stability timer sufficient in {len(stable_enough)}/{len(stability_timers)} terrains")
    
    # Create plots
    plot_success_rate_analysis(terrains, success_rates, min_distances, zone_rates, stability_timers, "success_rate")


def analyze_payload_mass_results(results):
    """Analyze payload mass experiment results"""
    
    if not results:
        return
    
    print("\n" + "="*80)
    print("PAYLOAD MASS EXPERIMENT ANALYSIS")
    print("="*80)
    
    # Group by terrain
    terrains = list(set([r['terrain'] for r in results]))
    masses = sorted(list(set([r['mass_kg'] for r in results])))
    
    print(f"\nTerrains tested: {terrains}")
    print(f"Masses tested: {masses} kg")
    print(f"Total configurations: {len(results)}")
    
    # Print detailed table
    print("\n" + "-"*100)
    print("PER-CONFIGURATION DETAILS")
    print("-"*100)
    print(f"{'Mass (kg)':<12} {'Terrain':<18} {'Success%':<10} {'S/F/T':<12} {'Min Dist':<12} {'Max Speed':<12}")
    print("-"*100)
    
    for r in results:
        mass_kg = r['mass_kg']
        terrain = r['terrain']
        success_rate = r.get('success_rate', 0)
        successes = r.get('successes', 0)
        falls = r.get('falls', 0)
        timeouts = r.get('timeouts', 0)
        min_dist = r.get('avg_min_distance', r.get('avg_min_dist', 0))
        max_speed = r.get('avg_max_payload_speed', 0)
        
        print(f"{mass_kg:<12.1f} {terrain:<18} {success_rate:>6.1f}%{'':<3} "
              f"{successes:>2}/{falls:<1}/{timeouts:<1} "
              f"{min_dist:>6.2f}m{'':<3} "
              f"{max_speed:>6.2f}m/s")
    
    # Group by mass and analyze
    print("\n" + "="*80)
    print("MASS EFFECT ANALYSIS")
    print("="*80)
    
    for mass in masses:
        mass_results = [r for r in results if r['mass_kg'] == mass]
        if not mass_results:
            continue
        
        avg_success = np.mean([r['success_rate'] for r in mass_results])
        avg_min_dist = np.mean([r.get('avg_min_distance', r.get('avg_min_dist', 0)) for r in mass_results])
        avg_max_speed = np.mean([r.get('avg_max_payload_speed', 0) for r in mass_results])
        
        print(f"\nMass: {mass:.1f} kg (averaged across {len(mass_results)} terrains):")
        print(f"  Avg Success Rate: {avg_success:.1f}%")
        print(f"  Avg Min Distance: {avg_min_dist:.3f}m")
        print(f"  Avg Max Speed: {avg_max_speed:.2f}m/s")
    
    # Group by terrain and analyze
    print("\n" + "="*80)
    print("TERRAIN EFFECT ANALYSIS")
    print("="*80)
    
    for terrain in terrains:
        terrain_results = [r for r in results if r['terrain'] == terrain]
        if not terrain_results:
            continue
        
        avg_success = np.mean([r['success_rate'] for r in terrain_results])
        avg_min_dist = np.mean([r.get('avg_min_distance', r.get('avg_min_dist', 0)) for r in terrain_results])
        
        print(f"\nTerrain: {terrain}:")
        print(f"  Avg Success Rate across masses: {avg_success:.1f}%")
        print(f"  Avg Min Distance: {avg_min_dist:.3f}m")
    
    # Create plots
    plot_payload_mass_analysis(results, masses, terrains)


def plot_success_rate_analysis(terrains, success_rates, min_distances, zone_rates, stability_timers, title_prefix):
    """Create plots for success rate analysis"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Success Rate bar chart
    colors = ['green' if sr >= 80 else 'orange' if sr >= 50 else 'red' for sr in success_rates]
    axes[0, 0].bar(terrains, success_rates, color=colors, alpha=0.7)
    axes[0, 0].set_ylabel('Success Rate (%)')
    axes[0, 0].set_title('Success Rate by Terrain')
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].axhline(y=80, color='green', linestyle='--', alpha=0.5, label='Good (80%)')
    axes[0, 0].axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='Moderate (50%)')
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    plt.setp(axes[0, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 2. Min Distance vs Success Threshold
    axes[0, 1].bar(terrains, min_distances, color='blue', alpha=0.7, label='Avg Min Distance')
    axes[0, 1].axhline(y=0.25, color='red', linestyle='--', linewidth=2, label='Success Threshold (0.25m)')
    axes[0, 1].set_ylabel('Distance to Target (m)')
    axes[0, 1].set_title('Minimum Distance Reached')
    axes[0, 1].legend()
    axes[0, 1].grid(axis='y', alpha=0.3)
    plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 3. Zone Entry Rate (if available)
    if any(zone_rates):
        axes[1, 0].bar(terrains, zone_rates, color='green', alpha=0.7)
        axes[1, 0].set_ylabel('Zone Entry Rate (%)')
        axes[1, 0].set_title('Success Zone Entry Rate (Distance < 0.25m)')
        axes[1, 0].set_ylim(0, 105)
        axes[1, 0].grid(axis='y', alpha=0.3)
        plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=45, ha='right')
    else:
        axes[1, 0].text(0.5, 0.5, 'Zone entry data not available', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Success Zone Entry')
    
    # 4. Stability Timer vs Min Distance
    if any(stability_timers):
        scatter = axes[1, 1].scatter(min_distances, stability_timers, s=100, alpha=0.6, c=range(len(terrains)), cmap='viridis')
        for i, terrain in enumerate(terrains):
            axes[1, 1].annotate(terrain, (min_distances[i], stability_timers[i]), 
                               fontsize=8, ha='center', va='bottom')
        axes[1, 1].axhline(y=0.1, color='red', linestyle='--', label='Required Stability (0.1s)')
        axes[1, 1].axvline(x=0.25, color='green', linestyle='--', label='Success Threshold (0.25m)')
        axes[1, 1].set_xlabel('Min Distance (m)')
        axes[1, 1].set_ylabel('Max Stability Timer (s)')
        axes[1, 1].set_title('Stability vs Distance')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'Stability timer data not available', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Stability vs Distance')
    
    plt.tight_layout()
    plt.savefig(f'{title_prefix}_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nPlot saved to: {title_prefix}_analysis.png")


def plot_payload_mass_analysis(results, masses, terrains):
    """Create plots for payload mass analysis"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Success Rate vs Mass for each terrain
    for terrain in terrains:
        terrain_results = [r for r in results if r['terrain'] == terrain]
        if not terrain_results:
            continue
        terrain_masses = [r['mass_kg'] for r in terrain_results]
        terrain_success = [r['success_rate'] for r in terrain_results]
        axes[0, 0].plot(terrain_masses, terrain_success, 'o-', linewidth=2, markersize=6, label=terrain)
    axes[0, 0].set_xlabel('Payload Mass (kg)')
    axes[0, 0].set_ylabel('Success Rate (%)')
    axes[0, 0].set_title('Success Rate vs Payload Mass by Terrain')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 105)
    
    # 2. Min Distance vs Mass for each terrain
    for terrain in terrains:
        terrain_results = [r for r in results if r['terrain'] == terrain]
        if not terrain_results:
            continue
        terrain_masses = [r['mass_kg'] for r in terrain_results]
        terrain_min_dist = [r.get('avg_min_distance', r.get('avg_min_dist', 0)) for r in terrain_results]
        axes[0, 1].plot(terrain_masses, terrain_min_dist, 'o-', linewidth=2, markersize=6, label=terrain)
    axes[0, 1].axhline(y=0.25, color='red', linestyle='--', label='Success Threshold')
    axes[0, 1].set_xlabel('Payload Mass (kg)')
    axes[0, 1].set_ylabel('Avg Min Distance to Target (m)')
    axes[0, 1].set_title('Minimum Distance vs Payload Mass by Terrain')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Max Speed vs Mass for each terrain
    for terrain in terrains:
        terrain_results = [r for r in results if r['terrain'] == terrain]
        if not terrain_results:
            continue
        terrain_masses = [r['mass_kg'] for r in terrain_results]
        terrain_max_speed = [r.get('avg_max_payload_speed', 0) for r in terrain_results]
        axes[1, 0].plot(terrain_masses, terrain_max_speed, 'o-', linewidth=2, markersize=6, label=terrain)
    axes[1, 0].set_xlabel('Payload Mass (kg)')
    axes[1, 0].set_ylabel('Avg Max Payload Speed (m/s)')
    axes[1, 0].set_title('Maximum Speed vs Payload Mass by Terrain')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Distance Travelled vs Mass for each terrain
    for terrain in terrains:
        terrain_results = [r for r in results if r['terrain'] == terrain]
        if not terrain_results:
            continue
        terrain_masses = [r['mass_kg'] for r in terrain_results]
        terrain_dist_travelled = [r.get('avg_distance_travelled', 0) for r in terrain_results]
        axes[1, 1].plot(terrain_masses, terrain_dist_travelled, 'o-', linewidth=2, markersize=6, label=terrain)
    axes[1, 1].set_xlabel('Payload Mass (kg)')
    axes[1, 1].set_ylabel('Avg Distance Travelled (m)')
    axes[1, 1].set_title('Distance Travelled vs Payload Mass by Terrain')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('payload_mass_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nPlot saved to: payload_mass_analysis.png")


def plot_comparative_analysis(success_results, payload_results):
    """Create comparative analysis between the two experiments"""
    
    if not success_results or not payload_results:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Compare best performance across terrains
    terrains_success = [r['terrain'] for r in success_results]
    success_rates = [r['success_rate'] for r in success_results]
    
    # Get payload results for plane terrain (baseline)
    plane_payload = [r for r in payload_results if r['terrain'] == 'plane']
    if plane_payload:
        masses = [r['mass_kg'] for r in plane_payload]
        payload_success = [r['success_rate'] for r in plane_payload]
        
        axes[0].plot(masses, payload_success, 'o-', linewidth=2, markersize=8, color='blue', label='Payload Mass Experiment')
        axes[0].axhline(y=success_rates[terrains_success.index('plane')] if 'plane' in terrains_success else 0, 
                       color='red', linestyle='--', label='Baseline (Plane)')
        axes[0].set_xlabel('Payload Mass (kg)')
        axes[0].set_ylabel('Success Rate (%)')
        axes[0].set_title('Effect of Payload Mass on Success Rate')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(0, 105)
    
    # 2. Compare terrain difficulty (plane vs slope vs rough)
    terrain_names = []
    terrain_success = []
    for t in ['plane', 'slope_gentle', 'rough_light']:
        if t in terrains_success:
            terrain_names.append(t)
            terrain_success.append(success_rates[terrains_success.index(t)])
    
    if terrain_names:
        axes[1].bar(terrain_names, terrain_success, color=['green', 'orange', 'red'], alpha=0.7)
        axes[1].set_ylabel('Success Rate (%)')
        axes[1].set_title('Terrain Difficulty Impact')
        axes[1].set_ylim(0, 105)
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add annotations
        for i, (name, rate) in enumerate(zip(terrain_names, terrain_success)):
            axes[1].text(i, rate + 2, f'{rate:.1f}%', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('comparative_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nPlot saved to: comparative_analysis.png")


def generate_summary_report(success_results, payload_results, success_file, payload_file):
    """Generate a comprehensive summary report"""
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'analysis_report_{timestamp}.txt'
    
    with open(filename, 'w') as f:
        f.write("="*80 + "\n")
        f.write("EXPERIMENT ANALYSIS REPORT\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*80 + "\n\n")
        
        # Success Rate Experiment
        f.write("1. SUCCESS RATE EXPERIMENT\n")
        f.write("-"*40 + "\n")
        if success_results:
            f.write(f"File: {success_file}\n")
            f.write(f"Terrains tested: {len(success_results)}\n\n")
            
            f.write("Terrain Performance:\n")
            for r in success_results:
                f.write(f"  {r['terrain']}: {r['success_rate']:.1f}% success, "
                       f"min distance {r.get('avg_min_distance', r.get('avg_min_dist', 0)):.3f}m\n")
            
            min_dist = min([r.get('avg_min_distance', r.get('avg_min_dist', 10)) for r in success_results])
            f.write(f"\nBest minimum distance: {min_dist:.3f}m\n")
            f.write(f"Success threshold: 0.25m\n")
            f.write(f"Reached threshold: {'YES' if min_dist < 0.25 else 'NO'}\n")
        else:
            f.write("No success rate experiment results found.\n")
        
        f.write("\n" + "="*80 + "\n\n")
        
        # Payload Mass Experiment
        f.write("2. PAYLOAD MASS EXPERIMENT\n")
        f.write("-"*40 + "\n")
        if payload_results:
            f.write(f"File: {payload_file}\n")
            f.write(f"Configurations tested: {len(payload_results)}\n\n")
            
            # Group by mass
            masses = sorted(list(set([r['mass_kg'] for r in payload_results])))
            f.write("Effect of Mass (averaged across terrains):\n")
            for mass in masses:
                mass_results = [r for r in payload_results if r['mass_kg'] == mass]
                avg_success = np.mean([r['success_rate'] for r in mass_results])
                f.write(f"  {mass:.1f} kg: {avg_success:.1f}% success rate\n")
            
            f.write("\nEffect of Terrain (averaged across masses):\n")
            terrains = list(set([r['terrain'] for r in payload_results]))
            for terrain in terrains:
                terrain_results = [r for r in payload_results if r['terrain'] == terrain]
                avg_success = np.mean([r['success_rate'] for r in terrain_results])
                f.write(f"  {terrain}: {avg_success:.1f}% success rate\n")
        else:
            f.write("No payload mass experiment results found.\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")
    
    print(f"\nReport saved to: {filename}")


if __name__ == '__main__':
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS ANALYZER")
    print("="*80)
    
    # Load success rate experiment results
    success_results, success_file = load_latest_results('success_rate_results_*.json')
    if success_results:
        analyze_success_rate_results(success_results)
    
    # Load payload mass experiment results
    payload_results, payload_file = load_latest_results('payload_mass_results_*.json')
    if payload_results:
        analyze_payload_mass_results(payload_results)
    
    # Comparative analysis if both exist
    if success_results and payload_results:
        print("\n" + "="*80)
        print("COMPARATIVE ANALYSIS")
        print("="*80)
        plot_comparative_analysis(success_results, payload_results)
    
    # Generate summary report
    generate_summary_report(success_results, payload_results, 
                           success_file if success_results else None,
                           payload_file if payload_results else None)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)