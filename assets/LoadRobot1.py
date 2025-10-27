import isaacgym
from isaacgym import gymapi
import os

# Initialize Gym
gym = gymapi.acquire_gym()

# Create simulation parameters
sim_params = gymapi.SimParams()
sim_params.up_axis = gymapi.UP_AXIS_Z  # Z-up convention
sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
sim_params.physx.solver_type = 1
sim_params.physx.num_position_iterations = 4
sim_params.physx.num_velocity_iterations = 0
sim_params.physx.contact_offset = 0.01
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
asset_root = "./urdf/"  # Update this
asset_file = "go2_payload2.urdf"

asset_options = gymapi.AssetOptions()
asset_options.fix_base_link = True  # Anchor the robot
asset_options.flip_visual_attachments = True  # Try flipping visuals to correct orientation
asset_options.override_com = True
asset_options.override_inertia = True
asset_options.density = 1000.0

asset = gym.load_asset(sim, asset_root, asset_file, asset_options)
if asset is None:
    raise Exception(f"Failed to load asset from {asset_file}. Check URDF syntax or mesh paths.")

# Create environment and actor
env = gym.create_env(sim, gymapi.Vec3(-2, -2, 0), gymapi.Vec3(2, 2, 2), 1)
pose = gymapi.Transform()
pose.p = gymapi.Vec3(0, 0, 2)  # Position
pose.r = gymapi.Quat.from_euler_zyx(0, 0, 0)  # Initial orientation (adjust if needed)
actor_handle = gym.create_actor(env, asset, pose, "robot", 0, 0)

# Set up camera
gym.viewer_camera_look_at(viewer, None, gymapi.Vec3(2, 2, 2), gymapi.Vec3(0, 0, 0.5))

# Get DOF properties
dof_count = gym.get_actor_dof_count(env, actor_handle)
print(f"Total DOFs: {dof_count}")
dof_names = gym.get_asset_dof_names(asset)
print(dof_names)

# Simulation loop
while not gym.query_viewer_has_closed(viewer):
    gym.simulate(sim)
    gym.fetch_results(sim, True)
    gym.step_graphics(sim)
    gym.draw_viewer(viewer, sim, True)
    gym.sync_frame_time(sim)

# Cleanup
gym.destroy_viewer(viewer)
gym.destroy_env(env)
gym.destroy_sim(sim)