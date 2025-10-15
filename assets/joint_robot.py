import isaacgym
from isaacgym import gymapi
import os
import numpy as np

# Initialize Gym
gym = gymapi.acquire_gym()

# Create simulation parameters
sim_params = gymapi.SimParams()
sim_params.up_axis = gymapi.UP_AXIS_Z
sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
sim_params.physx.solver_type = 1
sim_params.physx.num_position_iterations = 4
sim_params.physx.num_velocity_iterations = 1
sim_params.physx.contact_offset = 0.02
sim_params.physx.rest_offset = 0.0

# Create simulation
sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
if sim is None:
    raise Exception("Failed to create sim")

# Add ground plane
plane_params = gymapi.PlaneParams()
plane_params.normal = gymapi.Vec3(0, 0, 1)
gym.add_ground(sim, plane_params)

# Create viewer
viewer = gym.create_viewer(sim, gymapi.CameraProperties())
if viewer is None:
    raise Exception("Failed to create viewer")
print("Viewer opened. Close the window to exit the simulation.")

# Load URDF asset (adjust paths)
asset_root = "../legged_hunt2-master/resources/go2/"  # Update this
asset_file = "urdf/go2.urdf"

# Validate paths
if not os.path.isdir(asset_root):
    raise Exception(f"Asset root directory '{asset_root}' does not exist or is inaccessible.")
full_path = os.path.join(asset_root, asset_file)
if not os.path.isfile(full_path):
    raise Exception(f"URDF file '{full_path}' does not exist. Check the path and file name.")
print(f"Attempting to load URDF from: {full_path}")

asset_options = gymapi.AssetOptions()
asset_options.fix_base_link = True  # Anchor the base link (optional; set False if base should move)
asset_options.flip_visual_attachments = False
asset_options.override_com = True
asset_options.override_inertia = True
asset_options.density = 1000.0

asset = gym.load_asset(sim, asset_root, asset_file, asset_options)
if asset is None:
    raise Exception(f"Failed to load asset from {full_path}. Check URDF syntax or mesh paths.")

# Create environment and actor
env = gym.create_env(sim, gymapi.Vec3(-2, -2, 0), gymapi.Vec3(2, 2, 2), 1)
pose = gymapi.Transform(p=gymapi.Vec3(0, 0, 0.5))
actor_handle = gym.create_actor(env, asset, pose, "robot", 0, 1)

# Get DOF information
dof_count = gym.get_asset_dof_count(asset)
print(f"Robot has {dof_count} DOFs")
dof_dict = gym.get_asset_dof_dict(asset)
print("DOF names and indices:", dof_dict)

# Set DOF properties for position control
dof_props = gym.get_actor_dof_properties(env, actor_handle)
dof_props["driveMode"].fill(gymapi.DOF_MODE_POS)  # Position control mode
dof_props["stiffness"].fill(1000.0)  # Stiffness for position control
dof_props["damping"].fill(100.0)  # Damping to stabilize
gym.set_actor_dof_properties(env, actor_handle, dof_props)

# Initialize DOF states
dof_states = gym.get_actor_dof_states(env, actor_handle, gymapi.STATE_POS)
dof_pos = np.array([state["pos"] for state in dof_states])  # Initial positions

# Set up camera
gym.viewer_camera_look_at(viewer, None, gymapi.Vec3(2, 2, 2), gymapi.Vec3(0, 0, 0.5))

# Simulation loop with animation
while not gym.query_viewer_has_closed(viewer):
    # Get current simulation time
    t = gym.get_sim_time(sim)

    # Animate DOFs with sinusoidal motion
    target_positions = np.zeros(dof_count, dtype=np.float32)
    for i in range(dof_count):
        amplitude = 0.5  # Max angle/position change (radians or meters)
        frequency = 0.5  # Oscillations per second
        target_positions[i] = amplitude * np.sin(2 * np.pi * frequency * t)

    # Apply target positions
    gym.set_actor_dof_position_targets(env, actor_handle, target_positions)

    # Step simulation
    gym.simulate(sim)
    gym.fetch_results(sim, True)
    gym.step_graphics(sim)
    gym.draw_viewer(viewer, sim, True)
    gym.sync_frame_time(sim)

# Cleanup
gym.destroy_viewer(viewer)
gym.destroy_env(env)
gym.destroy_sim(sim)