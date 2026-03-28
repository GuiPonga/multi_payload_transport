import numpy as np
import os
from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
import torch
from typing import Dict
import random

# env related
from envs.base_env import BaseEnv

# utils
from utils.terrain import Terrain
from utils.helpers import quat_apply_yaw, wrap_to_pi, get_scale_shift, random_quat
from utils.helpers import class_to_dict
from utils.success_counter import SuccessMeter
import torchvision
import cv2
# config
from configs.config import Go2Config
from global_config import ROOT_DIR

class MultiRobotGo2Env(BaseEnv):
    """
    Multi-Robot Go2 Environment for 2 robots connected via payload
    
    Key differences from single-robot Go2Env:
    - Handles 2 robots per environment (from URDF with payload)
    - Per-robot state extraction and observation computation
    - Separate actions for each robot
    - Correct DOF/body indexing based on actual URDF structure
    """
    
    def __init__(self, cfg: Go2Config, sim_params, physics_engine, sim_device, headless):
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False
        self.init_done = False
        
        # Multi-robot specific configuration
        self.num_robots_per_env = 2
        
        # CRITICAL: DOF indices based on actual URDF structure
        # Total 30 DOFs: [0-2] payload_r0, [3-14] robot0, [15-17] payload_r1, [18-29] robot1
        self.robot_dof_indices = {
            0: (3, 15),   # Robot 0: DOFs 3-14 (12 DOFs)
            1: (18, 30)   # Robot 1: DOFs 18-29 (12 DOFs)
        }
        
        self.payload_dof_indices = {
            0: (0, 3),    # Robot 0's payload connection: DOFs 0-2
            1: (15, 18)   # Robot 1's payload connection: DOFs 15-17
        }
        
        # Base body indices from URDF structure
        # Total 65 bodies: [0-3] payload_r0, [4-32] robot0, [33-35] payload_r1, [36-64] robot1
        self.robot_base_indices = {
            0: 4,   # 'base' is at rigid body index 4
            1: 36   # 'base_r1' is at rigid body index 36
        }
        
        # Foot body names for finding indices
        self.foot_names = {
            0: ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'],
            1: ['FL_foot_r1', 'FR_foot_r1', 'RL_foot_r1', 'RR_foot_r1']
        }
        self.success_threshold = 0.2
        
        self._parse_cfg(self.cfg)
        
        # Call parent class initialization (creates sim, terrain, envs)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)
        
        # Resize transform for depth images
        self.resize_transform = torchvision.transforms.Resize(
            (self.cfg.depth.resized[1], self.cfg.depth.resized[0]),
            interpolation=torchvision.transforms.InterpolationMode.BICUBIC)
        
        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        
        self._init_buffers()
        self._prepare_reward_function()
        self._prepare_cost_function()
        self._prepare_high_reward_function()
        self.init_done = True
        self.global_counter = 0

    def _parse_cfg(self, cfg):
        """Parse configuration for multi-robot setup"""
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.highrew_scales = class_to_dict(self.cfg.highrew.scales)
        self.cost_scales = class_to_dict(self.cfg.costs.scales)
        self.cost_d_values = class_to_dict(self.cfg.costs.d_values)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        self.cfg.domain_rand.push_interval = np.ceil(
            self.cfg.domain_rand.push_interval_s / self.dt)

    def _create_envs(self):
        """Creates environments with multi-robot URDF"""
        
        # Load multi-robot URDF asset
        asset_path = self.cfg.asset.file.format(ROOT_DIR=ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)
        
        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints  ## This was making the issue with base not being found
        ### collapse_fixed_joints , when set to true merges the bodies connected by fixed joints as one bodies

        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

        # Get asset metadata
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        self.dof_props_asset = dof_props_asset
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)
        self.rigid_shape_props_asset = rigid_shape_props_asset
        
        # Get names
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        
        print(f"\nMulti-robot asset loaded:")
        print(f"  Total DOFs: {self.num_dof}")
        print(f"  DOF names: {self.dof_names}")
        print(f"  Total rigid bodies: {self.num_bodies}")
        print(f"  Total rigid bodies: {len(body_names)}")
        print(f"  Rigid body names: {body_names}")
        
        self.num_dofs = len(self.dof_names)
        self.num_bodies = len(body_names)
        # Attach force sensors to all feet (both robots)
        for robot_id in range(self.num_robots_per_env):
            for foot_name in self.foot_names[robot_id]:
                try:
                    feet_idx = self.gym.find_asset_rigid_body_index(robot_asset, foot_name)
                    sensor_pose = gymapi.Transform(gymapi.Vec3(0.0, 0.0, 0.0))
                    self.gym.create_asset_force_sensor(robot_asset, feet_idx, sensor_pose)
                    print(f"  Attached force sensor to {foot_name} (index {feet_idx})")
                except:
                    print(f"  WARNING: Could not find {foot_name}")
        
        # Find penalized and termination contact bodies
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])
        
        # Initial pose
        base_init_state_list = (self.cfg.init_state.pos + self.cfg.init_state.rot + 
                               self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel)
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])
        
        # Get environment origins
        self._get_env_origins()
        
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        
        # Storage
        self.actor_handles = []
        self.envs = []
        self.cam_handles = []
        self.cam_tensors = []
        self.mass_params_tensor = torch.zeros(self.num_envs, 4, dtype=torch.float, 
                                             device=self.device, requires_grad=False)
        
        print("\nCreating environments...")
        
        for i in range(self.num_envs):
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, 
                                            int(np.sqrt(self.num_envs)))
            
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2, 1), device=self.device).squeeze(1)
            pos[2] = self.cfg.init_state.pos[2]
            start_pose.p = gymapi.Vec3(*pos)
            
            # Process properties
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            
            # Create actor (contains payload + 2 robots)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose,
                                                 f"multi_robot_{i}", i,
                                                 self.cfg.asset.self_collisions, 0)
            
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            body_props, mass_params = self._process_rigid_body_props(body_props, i)
            self.mass_params_tensor[i, :] = torch.from_numpy(mass_params).to(self.device).to(torch.float)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, 
                                                     recomputeInertia=True)
            
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)
            self.attach_camera(i, env_handle, actor_handle)
        
        # Find foot indices for each robot
        print("\nFinding foot body indices...")
        self.feet_indices_per_robot = {}
        
        for robot_id in range(self.num_robots_per_env):
            feet_indices = []
            for foot_name in self.foot_names[robot_id]:
                try:
                    foot_idx = self.gym.find_actor_rigid_body_handle(
                        self.envs[0], self.actor_handles[0], foot_name)
                    feet_indices.append(foot_idx)
                    print(f"  Robot {robot_id} - {foot_name}: index {foot_idx}")
                except:
                    raise ValueError(f"Could not find foot: {foot_name}")
            
            if len(feet_indices) != 4:
                raise ValueError(f"Robot {robot_id}: Found {len(feet_indices)} feet, expected 4")
            
            self.feet_indices_per_robot[robot_id] = torch.tensor(
                feet_indices, dtype=torch.long, device=self.device)
        
        # Store penalized and termination contact indices
        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), 
                                                     dtype=torch.long, device=self.device)
        for i, name in enumerate(penalized_contact_names):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], name)
        
        self.termination_contact_indices = torch.zeros(len(termination_contact_names),
                                                       dtype=torch.long, device=self.device)
        for i, name in enumerate(termination_contact_names):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], name)
        
        # Friction and restitution tensors
        if self.cfg.domain_rand.randomize_friction:
            self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).to(torch.float).squeeze(-1)
        else:
            friction_coeffs_tensor = torch.ones(self.num_envs, 1) * rigid_shape_props_asset[0].friction
            self.friction_coeffs_tensor = friction_coeffs_tensor.to(self.device).to(torch.float)
        
        if self.cfg.domain_rand.randomize_restitution:
            self.restitution_coeffs_tensor = self.restitution_coeffs.to(self.device).to(torch.float).squeeze(-1)
        else:
            restitution_coeffs_tensor = torch.ones(self.num_envs, 1) * rigid_shape_props_asset[0].restitution
            self.restitution_coeffs_tensor = restitution_coeffs_tensor.to(self.device).to(torch.float)
        
        # Randomize lag
        if self.cfg.domain_rand.randomize_lag_timesteps:
            self.num_envs_indexes = list(range(0, self.num_envs))
            self.randomized_lag = [random.randint(0, self.cfg.domain_rand.lag_timesteps - 1) 
                                  for i in range(self.num_envs)]
            self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1, 1) / (
                self.cfg.domain_rand.lag_timesteps - 1)
            self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
            self.randomized_lag_tensor.requires_grad_ = False
        else:
            self.num_envs_indexes = list(range(0, self.num_envs))
            self.randomized_lag = [self.cfg.domain_rand.lag_timesteps - 1 for i in range(self.num_envs)]
            self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1, 1) / (
                self.cfg.domain_rand.lag_timesteps - 1)
            self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
            self.randomized_lag_tensor.requires_grad_ = False
        
        print(f"\nEnvironment creation complete. Total envs: {self.num_envs}")

    def _process_rigid_shape_props(self, props, env_id):
        """Process rigid shape properties with domain randomization"""
        if self.cfg.domain_rand.randomize_friction:
            if env_id == 0:
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(friction_range[0], friction_range[1], 
                                                  (num_buckets, 1), device='cpu')
                self.friction_coeffs = friction_buckets[bucket_ids]
            
            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        
        if self.cfg.domain_rand.randomize_restitution:
            if env_id == 0:
                restitution_range = self.cfg.domain_rand.restitution_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                restitution_buckets = torch_rand_float(restitution_range[0], restitution_range[1], 
                                                     (num_buckets, 1), device='cpu')
                self.restitution_coeffs = restitution_buckets[bucket_ids]
            
            for s in range(len(props)):
                props[s].restitution = self.restitution_coeffs[env_id]
        
        return props

    def _process_rigid_body_props(self, props, env_id):
        """Process rigid body properties with domain randomization"""
        rand_mass = np.zeros((1, ))
        rand_com = np.zeros(3)
        
        if self.cfg.domain_rand.randomize_base_mass:
            rng_mass = self.cfg.domain_rand.added_mass_range
            rand_mass = np.random.uniform(rng_mass[0], rng_mass[1], size=(1, ))
            props[0].mass += rand_mass
        
        if self.cfg.domain_rand.randomize_base_com:
            rng_com = self.cfg.domain_rand.added_com_range
            rand_com = np.random.uniform(rng_com[0], rng_com[1], size=(3, ))
            props[0].com += gymapi.Vec3(*rand_com)
        
        mass_params = np.concatenate([rand_mass, rand_com])
        return props, mass_params

    def _process_dof_props(self, props, env_id):
        """Process DOF properties"""
        if env_id == 0:
            self.dof_pos_limits = torch.zeros(12, 2, dtype=torch.float, device=self.device)
            self.dof_vel_limits = torch.zeros(12, dtype=torch.float, device=self.device)
            self.torque_limits = torch.zeros(12, dtype=torch.float, device=self.device)
            
            # Extract limits for robot 0's DOFs (indices 3-14)
            for i in range(12):
                dof_idx = i + 3
                self.dof_pos_limits[i, 0] = props["lower"][dof_idx].item()
                self.dof_pos_limits[i, 1] = props["upper"][dof_idx].item()
                self.dof_vel_limits[i] = props["velocity"][dof_idx].item()
                self.torque_limits[i] = props["effort"][dof_idx].item()
                
                # Soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        
        return props

    def _get_env_origins(self):
        """Sets environment origins for multi-robot setup"""
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum: 
                max_init_level = self.cfg.terrain.num_rows - 1
            
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), 
                                         (self.num_envs/self.cfg.terrain.num_cols), 
                                         rounding_mode='floor').to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.

    # ================ INIT BUFFERS - COMPLETE ================
    def _init_buffers(self):
        """Initialize buffers for multi-robot simulation"""
        # Get Isaac Gym tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        
        # Refresh
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)
        
        # Wrap in PyTorch tensors
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.root_quat = self.root_states[:, 3:7]
        
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state_tensor).view(
            self.num_envs, -1, 13)
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(
            self.num_envs, -1, 3)  ## Shape [num_envs, num_bodies, 3]
        
        # Force sensors: 4 feet * 2 robots = 8 sensors
        self.force_sensor_tensor = gymtorch.wrap_tensor(force_sensor_tensor).view(
            self.num_envs, 8, 6)
        
        # Full DOF states (30 DOFs per environment)
        self.dof_pos = self.dof_state.view(self.num_envs, -1, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, -1, 2)[..., 1]
        
        print(f"\nInitializing buffers...")
        print(f"  DOF shape: {self.dof_state.shape}")
        print(f"  DOF pos shape: {self.dof_pos.shape}")
        print(f"  Rigid body states shape: {self.rigid_body_states.shape}")

        # Target Position
        self.target_range = self.cfg.targetpos.range
        self.command_target_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.command_target_world[:, 0:2] = self.root_states[:, 0:2]
        target_offsets = torch_rand_float(-self.target_range, self.target_range, (self.command_target_world.shape[0], 2), device=self.device)  # (N, 2)
        self.command_target_world[:, 0:2] += target_offsets
        print(f'Initial command target (world): {self.command_target_world}')
        print(f'Initial root position: {self.root_states[:, 0:3]}')

        relative_vector = self.command_target_world.clone()
        relative_vector[:, :2] -= self.root_states[:, 0:2]
        self.target_pos_root = quat_rotate_inverse(
                self.root_quat, relative_vector) #Apply quaternion

        ## Something for distance tracking (like in terms of payload positions to the goal positions)
        self.last_payload_dist_nav = torch.zeros(self.num_envs, device=self.device)
        self.last_payload_dist_eff = torch.zeros(self.num_envs, device=self.device)

        self.distance_initialized = False ## To indicate in the rewards computation that distance needs to be initialized first before compiting the rewwards
        
        # ================ PER-ROBOT STATE BUFFERS ================
        self.robot_base_states = {}
        self.robot_base_quat = {}
        self.robot_base_pos = {}
        self.robot_base_lin_vel = {}
        self.robot_base_ang_vel = {}
        self.robot_projected_gravity = {}
        
        self.robot_dof_pos = {}
        self.robot_dof_vel = {}
        self.robot_torques = {}
        self.robot_last_dof_vel = {}
        self.robot_last_torques = {}
        
        self.robot_feet_pos = {}
        self.robot_feet_vel = {}
        self.robot_contact_filt = {}
        self.robot_last_contacts = {}
        self.robot_feet_air_time = {}
        
        self.robot_actions = {}
        self.robot_last_actions = {}
        self.robot_commands = {}

        self.robot_carrier_pos = {}
        self.robot_partner_pos = {}

        ## For target pos in robot frame
        self.target_pos_robot = {}
        for robot_id in range(self.num_robots_per_env):
            self.target_pos_robot[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
            self.robot_partner_pos[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
        
        # Domain randomization buffers (per robot)
        self.robot_motor_strength = {}
        self.robot_kp_factor = {}
        self.robot_kd_factor = {}
        self.robot_lag_buffer = {}

        self.payload_projected_gravity = torch.zeros(self.num_envs, 3, device=self.device)
        
        for robot_id in range(self.num_robots_per_env):
            # Extract base states using correct body index
            base_idx = self.robot_base_indices[robot_id]
            self.robot_base_states[robot_id] = self.rigid_body_states[:, base_idx, :]
            self.robot_base_pos[robot_id] = self.robot_base_states[robot_id][:, :3]
            print(f'robot_carrier_pos:{self.rigid_body_states[:, 0, :][:, :3]}')
            print(f'from the root: {self.root_states[:, 0:3]}')
            self.robot_base_quat[robot_id] = self.robot_base_states[robot_id][:, 3:7]
            
            # Initialize velocity tensors
            self.robot_base_lin_vel[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
            self.robot_base_ang_vel[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
            self.robot_projected_gravity[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)

            # Initialize vectors for high level observation
            self.robot_carrier_pos[robot_id] = quat_rotate_inverse(
                self.robot_base_quat[robot_id], self.root_states[:, 0:3] - self.robot_base_pos[robot_id])
            
            # Extract DOF states using CORRECT indices
            dof_start, dof_end = self.robot_dof_indices[robot_id]
            self.robot_dof_pos[robot_id] = self.dof_pos[:, dof_start:dof_end]
            self.robot_dof_vel[robot_id] = self.dof_vel[:, dof_start:dof_end]
            
            print(f"\n  Robot {robot_id}:")
            print(f"    Base body index: {base_idx}")
            print(f"    DOF slice: [{dof_start}:{dof_end}]")
            print(f"    DOF pos shape: {self.robot_dof_pos[robot_id].shape}")
            
            # Feet states (will be updated in post_physics_step)
            feet_indices = self.feet_indices_per_robot[robot_id]
            self.robot_feet_pos[robot_id] = self.rigid_body_states[:, feet_indices, 0:3]
            self.robot_feet_vel[robot_id] = self.rigid_body_states[:, feet_indices, 7:10]
            
            # Contact tracking
            self.robot_contact_filt[robot_id] = torch.zeros(self.num_envs, 4, 
                                                           dtype=torch.bool, device=self.device)
            self.robot_last_contacts[robot_id] = torch.zeros(self.num_envs, 4,
                                                            dtype=torch.bool, device=self.device)
            self.robot_feet_air_time[robot_id] = torch.zeros(self.num_envs, 4,
                                                             dtype=torch.float, device=self.device)
            
            # Action buffers
            self.robot_actions[robot_id] = torch.zeros(self.num_envs, 12,
                                                       dtype=torch.float, device=self.device)
            self.robot_last_actions[robot_id] = torch.zeros_like(self.robot_actions[robot_id])
            self.robot_torques[robot_id] = torch.zeros_like(self.robot_actions[robot_id])
            self.robot_last_torques[robot_id] = torch.zeros_like(self.robot_actions[robot_id])
            self.robot_last_dof_vel[robot_id] = torch.zeros_like(self.robot_dof_vel[robot_id])
            
            # Commands: [vx, vy, wz, heading]
            self.robot_commands[robot_id] = torch.zeros(self.num_envs, 4, device=self.device)
            
            # Domain randomization
            str_rng = self.cfg.domain_rand.motor_strength_range
            kp_str_rng = self.cfg.domain_rand.kp_range
            kd_str_rng = self.cfg.domain_rand.kd_range
            
            self.robot_motor_strength[robot_id] = ((str_rng[1] - str_rng[0]) * 
                torch.rand(self.num_envs, 12, dtype=torch.float, device=self.device) + str_rng[0])
            self.robot_kp_factor[robot_id] = ((kp_str_rng[1] - kp_str_rng[0]) * 
                torch.rand(self.num_envs, 12, dtype=torch.float, device=self.device) + kp_str_rng[0])
            self.robot_kd_factor[robot_id] = ((kd_str_rng[1] - kd_str_rng[0]) * 
                torch.rand(self.num_envs, 12, dtype=torch.float, device=self.device) + kd_str_rng[0])
            
            # Lag buffer:  This is used to store previous actions for simulating lag
            self.robot_lag_buffer[robot_id] = torch.zeros(
                self.num_envs, self.cfg.domain_rand.lag_timesteps, 12,
                device=self.device, requires_grad=False)
        
        # Observation buffers (per robot)
        self.robot_low_obs_buf = {}
        self.robot_low_obs_history_buf = {}
        
        self.robot_low_action_history_buf = {}
        self.robot_contact_buf = {}

        self.robot_high_obs_buf = {}
        self.robot_high_obs_history_buf = {}
        self.robot_high_action_history_buf = {}
        
        # obs_size should replace 45???
        for robot_id in range(self.num_robots_per_env):
            obs_size = self.cfg.env.n_proprio  ## set to 45
            high_obs_size = 39 # 3D vectors pointed to the target and carrier
            self.robot_low_obs_buf[robot_id] = torch.zeros(self.num_envs, 45, device=self.device)
            self.robot_high_obs_buf[robot_id] = torch.zeros(self.num_envs, self.num_highobs, device=self.device)
            
            if self.cfg.env.history_encoding:
                self.robot_low_obs_history_buf[robot_id] = torch.zeros(
                    self.num_envs, self.cfg.env.history_len, 45,
                    device=self.device)
                
                self.robot_high_obs_history_buf[robot_id] = torch.zeros(
                    self.num_envs, self.cfg.env.history_len, self.num_highobs,
                    device=self.device)
                
            
            self.robot_low_action_history_buf[robot_id] = torch.zeros(
                self.num_envs, self.cfg.env.history_len, 12, device=self.device)
            
            self.robot_high_action_history_buf[robot_id] = torch.zeros(
                self.num_envs, self.cfg.env.history_len, 3, device=self.device)
            
            self.robot_contact_buf[robot_id] = torch.zeros(
                self.num_envs, self.cfg.env.contact_buf_len, 4, device=self.device)

        #initialize robots rewards and costs buffer dict like obs
        self.robot_rew_buf = {}
        self.robot_cost_buf = {}
        
        # Common buffers
        self.common_step_counter = 0
        self.extras = {}
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), 
                                    device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        
        # Torques (flat for all DOFs)
        self.torques = torch.zeros(self.num_envs, 30, dtype=torch.float, 
                                   device=self.device, requires_grad=False)
        
        # PD gains (for 12 DOFs per robot)
        self.p_gains = torch.zeros(12, dtype=torch.float, device=self.device)
        self.d_gains = torch.zeros(12, dtype=torch.float, device=self.device)
        
        # Default joint positions (12 per robot)
        self.default_dof_pos = torch.zeros(12, dtype=torch.float, device=self.device)
        self.default_start_pos = torch.zeros(12, dtype=torch.float, device=self.device)
        
        # Set PD gains and default positions from config
        robot0_dof_names = [
            'FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint',
            'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint',
            'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint',
            'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint'
        ]
        
        for i, joint_name in enumerate(robot0_dof_names):
            if joint_name in self.cfg.init_state.default_joint_angles:
                self.default_dof_pos[i] = self.cfg.init_state.default_joint_angles[joint_name]
            if joint_name in self.cfg.init_state.start_joint_angles:
                self.default_start_pos[i] = self.cfg.init_state.start_joint_angles[joint_name]
            
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in joint_name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
        
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
        self.default_start_pos = self.default_start_pos.unsqueeze(0)
        
        # Torque and DOF limits (from URDF)
        self.dof_pos_limits = torch.zeros(12, 2, dtype=torch.float, device=self.device)
        self.dof_vel_limits = torch.zeros(12, dtype=torch.float, device=self.device)
        self.torque_limits = torch.zeros(12, dtype=torch.float, device=self.device)
        
        # Extract limits from robot 0's DOFs (indices 3-14)
        for i in range(12):
            dof_idx = i + 3  # Robot 0 DOFs start at index 3
            self.dof_pos_limits[i, 0] = self.dof_props_asset["lower"][dof_idx].item()
            self.dof_pos_limits[i, 1] = self.dof_props_asset["upper"][dof_idx].item()
            self.dof_vel_limits[i] = self.dof_props_asset["velocity"][dof_idx].item()
            self.torque_limits[i] = self.dof_props_asset["effort"][dof_idx].item()

            # Soft limits
            m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
            r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
            self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
            self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        
        # Depth camera buffer
        if self.cfg.depth.use_camera:
            self.depth_buffer = torch.zeros(
                self.num_envs, self.cfg.depth.buffer_len,
                self.cfg.depth.resized[1], self.cfg.depth.resized[0]).to(self.device)
        
        # Disturbance
        self.disturbance = torch.zeros(self.num_envs, self.num_bodies, 3,
                                      dtype=torch.float, device=self.device)
        
        ## Stability Timer
        self.stability_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # Height points
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.base_height_points = self._init_base_height_points()
        
        self.measured_heights = 0
        self.feet_heights = 0
        
        # Commands scale
        self.commands_scale = torch.tensor(
            [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
            device=self.device, requires_grad=False)
        
        # Phase tracking (for gait rewards)
        self.robot_phase = {}
        self.robot_phase_time = {}
        for robot_id in range(self.num_robots_per_env):
            self.robot_phase[robot_id] = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
            self.robot_phase_time[robot_id] = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
        
        self.frequency = 2.0
        self.trot_gait = torch.zeros(1, 4, dtype=torch.float, device=self.device)
        self.trot_gait[:, 0] = torch.pi
        self.trot_gait[:, -1] = torch.pi

        self.success_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) #Success Boolean Tensor buf
        # self.success_count_buf = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device) #Success Count Tensor buf
        self.success_counter = SuccessMeter(n_envs=self.num_envs, window=100, device=self.device)
        
        print("\nBuffer initialization complete!")



    def _init_height_points(self):
        """Initialize height points for terrain sampling"""
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)
        
        self.num_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    def _init_base_height_points(self):
        """Initialize base height points"""
        y = torch.tensor([-0.2, -0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15, 0.2], device=self.device, requires_grad=False)
        x = torch.tensor([-0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_base_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points

    # ================ CORE SIMULATION FUNCTIONS ================
    def step(self, actions_dict: dict):
        """Step the environment with actions for each robot"""
        
        # Update action history and store actions
        for robot_id in range(self.num_robots_per_env):
            if robot_id in actions_dict:
                actions = actions_dict[robot_id].to(self.device)
                
                # Update action history
                self.robot_low_action_history_buf[robot_id] = torch.cat([
                    self.robot_low_action_history_buf[robot_id][:, 1:].clone(),
                    actions[:, None, :].clone()
                ], dim=1)
                
                # Reindex and clip
                actions = self.reindex(actions)
                clip_actions = self.cfg.normalization.clip_actions
                self.robot_actions[robot_id] = torch.clip(actions, -clip_actions, clip_actions)
                
                # Update high action history
                high_actions = self.robot_commands[robot_id][:, :3].clone()  # [num_envs, 3] — vx, vy, wz only

                self.robot_high_action_history_buf[robot_id] = torch.roll(
                    self.robot_high_action_history_buf[robot_id], shifts=-1, dims=1
                )
                self.robot_high_action_history_buf[robot_id][:, -1, :] = high_actions
                
        self.global_counter += 1
        self.render()
        
        # Physics sub-steps
        for _ in range(self.cfg.control.decimation):
            # Compute torques for each robot
            robot_torques = {}
            for robot_id in range(self.num_robots_per_env):
                robot_torques[robot_id] = self._compute_torques_for_robot(robot_id)
            
            # Assemble full torque tensor (30 DOFs)
            all_torques = torch.zeros(self.num_envs, 30, device=self.device)
            
            # Robot 0 torques at DOF indices 3-14
            dof_start_0, dof_end_0 = self.robot_dof_indices[0]
            all_torques[:, dof_start_0:dof_end_0] = robot_torques[0]
            
            # Robot 1 torques at DOF indices 18-29
            dof_start_1, dof_end_1 = self.robot_dof_indices[1]
            all_torques[:, dof_start_1:dof_end_1] = robot_torques[1]
            
            # Payload joints remain zero (passive)
            
            # Apply to simulation
            self.gym.set_dof_actuation_force_tensor(
                self.sim, gymtorch.unwrap_tensor(all_torques))
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        
        # Post-physics
        self.post_physics_step()
        
        # Clip observations
        clip_obs = self.cfg.normalization.clip_observations
        for robot_id in range(self.num_robots_per_env):
            self.robot_low_obs_buf[robot_id] = torch.clip(
                self.robot_low_obs_buf[robot_id], -clip_obs, clip_obs)
            self.robot_high_obs_buf[robot_id] = torch.clip(
                self.robot_high_obs_buf[robot_id], -clip_obs, clip_obs)
        
        # Update depth buffer if enabled
        if self.cfg.depth.use_camera and self.global_counter % self.cfg.depth.update_interval == 0:
            self.extras["depth"] = self.depth_buffer[:, -2]
        else:
            self.extras["depth"] = None
        
        # Return observations as dictionary
        
        ## Rolling the observation history buffer, keeping the new in the oldest slot
        """
        for robot_id in range(self.num_robots_per_env):
            self.robot_low_obs_history_buf[robot_id] = torch.cat([
                self.robot_low_obs_history_buf[robot_id][:, 1:].clone(),
                self.robot_low_obs_buf[robot_id][:, None, :].clone()
            ], dim=1)   
        """
        """
        obs_dict = {robot_id: self.robot_low_obs_buf[robot_id] 
                   for robot_id in range(self.num_robots_per_env)}
        """
        
        return self.robot_low_obs_buf, None, self.rew_buf, self.cost_buf, self.reset_buf, self.extras, self.robot_high_obs_buf, self.highrew_buf
        

    def _compute_torques_for_robot(self, robot_id: int) -> torch.Tensor:
        """Compute PD control torques for a specific robot"""
        actions = self.robot_actions[robot_id]
        
        # Low-pass filter if enabled
        if self.cfg.control.use_filter:
            actions = self._low_pass_action_filter(actions, robot_id)
        
        # Scale actions
        actions_scaled = actions * self.cfg.control.action_scale
        actions_scaled[:, [0, 3, 6, 9]] *= self.cfg.control.hip_scale_reduction
        
        # Apply lag if enabled
        ## Caution:if this is implemented then rewards and obs need to be adjusted accordingly
        if self.cfg.domain_rand.randomize_lag_timesteps:
            self.robot_lag_buffer[robot_id] = torch.cat([
                self.robot_lag_buffer[robot_id][:, 1:, :].clone(),
                actions_scaled.unsqueeze(1).clone()
            ], dim=1)
            joint_pos_target = self.robot_lag_buffer[robot_id][
                self.num_envs_indexes, self.randomized_lag, :] + self.default_dof_pos
        else:
            joint_pos_target = actions_scaled + self.default_dof_pos
        
        # PD control
        control_type = self.cfg.control.control_type
        if control_type == "P":
            if not self.cfg.domain_rand.randomize_kpkd:
                torques = (self.p_gains * (joint_pos_target - self.robot_dof_pos[robot_id]) - 
                          self.d_gains * self.robot_dof_vel[robot_id])
            else:
                torques = (self.robot_kp_factor[robot_id] * self.p_gains * 
                          (joint_pos_target - self.robot_dof_pos[robot_id]) - 
                          self.robot_kd_factor[robot_id] * self.d_gains * 
                          self.robot_dof_vel[robot_id])
        elif control_type == "V":
            torques = (self.p_gains * (actions_scaled - self.robot_dof_vel[robot_id]) - 
                      self.d_gains * (self.robot_dof_vel[robot_id] - 
                                     self.robot_last_dof_vel[robot_id]) / self.sim_params.dt)
        elif control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        
        # Apply motor strength randomization
        torques = torques * self.robot_motor_strength[robot_id]
        
        # Store for next step
        self.robot_torques[robot_id] = torques.clone()
        
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _low_pass_action_filter(self, actions, robot_id):
        """Low-pass filter for actions"""
        return self.robot_last_actions[robot_id] * 0.2 + actions * 0.8

    def post_physics_step(self):
        """Main post-physics step function"""
        
        # Refresh tensors
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)
        
        # Update episode counters
        self.episode_length_buf += 1
        self.common_step_counter += 1

        # Update target position
        self.target_pos_root = quat_rotate_inverse(
                self.root_quat, self.command_target_world - self.root_states[:, 0:3])
        
        # Update per-robot states
        self._post_physics_step_callback()

        # Check success
        self.check_success()
        
        # Check termination and compute rewards
        self.check_termination()
        self.compute_reward()
        self.compute_cost()
        self.compute_high_reward()   ## Just seperated high level reward computation
        
        #TODO: use success_buf in check_termination and reset success_buf to zeros tensor in reset_idx
        # Reset environments
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        
        # Update depth buffer
        self.update_depth_buffer()
        
        # Compute observations
        self.compute_observations()
        
        # Update last values
        for robot_id in range(self.num_robots_per_env):
            self.robot_last_actions[robot_id][:] = self.robot_actions[robot_id][:]
            self.robot_last_dof_vel[robot_id][:] = self.robot_dof_vel[robot_id][:]
            self.robot_last_torques[robot_id][:] = self.robot_torques[robot_id][:]
        
        # Debug visualization
        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def _post_physics_step_callback(self):
        """Update per-robot states after physics step"""

        self.payload_projected_gravity = quat_rotate_inverse(
                self.root_states[:, 3:7], self.gravity_vec)
        
        for robot_id in range(self.num_robots_per_env):
            # Get base body state
            base_idx = self.robot_base_indices[robot_id]
            base_state = self.rigid_body_states[:, base_idx, :]
            
            # Update base quaternion and position
            self.robot_base_quat[robot_id] = base_state[:, 3:7]
            self.robot_base_pos[robot_id] = base_state[:, :3]
            
            # Get world-frame velocities for each robots based on the state of base body
            base_lin_vel_world = base_state[:, 7:10]
            base_ang_vel_world = base_state[:, 10:13]
            
            # Transform to base frame
            self.robot_base_lin_vel[robot_id] = quat_rotate_inverse(
                self.robot_base_quat[robot_id], base_lin_vel_world)
            self.robot_base_ang_vel[robot_id] = quat_rotate_inverse(
                self.robot_base_quat[robot_id], base_ang_vel_world)
            self.robot_projected_gravity[robot_id] = quat_rotate_inverse(
                self.robot_base_quat[robot_id], self.gravity_vec)
            
            ## This tells me where the payload is relative to the robot
            self.robot_carrier_pos[robot_id] = quat_rotate_inverse(
                self.robot_base_quat[robot_id], self.root_states[:, 0:3] - self.robot_base_pos[robot_id])

            ## Target position in robot frame
            self.target_pos_robot[robot_id] = quat_rotate_inverse(
                self.robot_base_quat[robot_id], self.command_target_world - self.robot_base_pos[robot_id])
            
            # Neighbour robot position in robot frame
            partner_id = 1 - robot_id  # Since we for now have just 2 robots
            self.robot_partner_pos[robot_id] = quat_rotate_inverse(
                self.robot_base_quat[robot_id], 
                self.robot_base_pos[partner_id] - self.robot_base_pos[robot_id])
            
            # Update feet states
            feet_indices = self.feet_indices_per_robot[robot_id]
            self.robot_feet_pos[robot_id] = self.rigid_body_states[:, feet_indices, 0:3]
            self.robot_feet_vel[robot_id] = self.rigid_body_states[:, feet_indices, 7:10]
            
            # Contact detection
            contact = self.contact_forces[:, feet_indices, 2] > 1.0
            self.robot_contact_filt[robot_id] = torch.logical_or(
                contact, self.robot_last_contacts[robot_id])
            self.robot_last_contacts[robot_id] = contact
        
        # Resample commands
        # env_ids = (self.episode_length_buf % int(
        #     self.cfg.commands.resampling_time / self.dt) == 0).nonzero(
        #         as_tuple=False).flatten()
        # if len(env_ids) > 0:
        #     self._resample_commands(env_ids)
        
        # Update heading commands if enabled
        if self.cfg.commands.heading_command:
            for robot_id in range(self.num_robots_per_env):
                forward = quat_apply(self.robot_base_quat[robot_id], self.forward_vec)
                heading = torch.atan2(forward[:, 1], forward[:, 0])
                self.robot_commands[robot_id][:, 2] = torch.clip(
                    0.5 * wrap_to_pi(self.robot_commands[robot_id][:, 3] - heading), -1., 1.)
        
        # Measure heights if enabled
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        
        # Push robots (domain randomization)
        if self.cfg.domain_rand.push_robots and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()
        
        # Apply disturbances
        if self.cfg.domain_rand.disturbance and (self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
            self._disturbance_robots()
        
        # Update phase
        self._process_phase()

    def _process_phase(self):
        """Update gait phase for each robot"""
        for robot_id in range(self.num_robots_per_env):
            self.robot_phase_time[robot_id] = torch.fmod(
                self.frequency * self.dt + self.robot_phase_time[robot_id], 1.0)
            self.robot_phase[robot_id] = 2 * torch.pi * self.robot_phase_time[robot_id] + self.trot_gait

    # ================ OBSERVATION FUNCTIONS (changed) ================

    def compute_observations(self):
        """Compute observations for each robot independently 
        Privileged information are removed for testing purposes
        """
        
        for robot_id in range(self.num_robots_per_env):
        
            ## The dimension mentioned here are correct for each parts
            ## But since the observation buf for policy input had 45 dim requirement instead of 48, we have to remove 3 somewhere
            ## without base linear velocity the actions were able to be generated from the policy and seemed relatively stable (not so much but still the robot moved to some extent)   
            #  
            obs_buf = torch.cat((
                # self.robot_base_lin_vel[robot_id] * self.obs_scales.lin_vel,        # 3
                self.robot_base_ang_vel[robot_id] * self.obs_scales.ang_vel,       # 3
                self.robot_projected_gravity[robot_id],                            # 3
                self.robot_commands[robot_id][:, :3] * self.commands_scale,        # 3
                self.reindex((self.robot_dof_pos[robot_id] - self.default_dof_pos) * 
                        self.obs_scales.dof_pos),                               # 12
                self.reindex(self.robot_dof_vel[robot_id] * self.obs_scales.dof_vel), # 12
                self.robot_low_action_history_buf[robot_id][:, -1]                     # 12
            ), dim=-1)

            #print('obs_buf shape before obs history addition:', obs_buf.shape) 
            own_condition = self._get_robot_condition(robot_id)
            partner_condition = self._get_partner_summary(1 - robot_id)  # Partner robot condition

            # Heading — which way robot is facing in world frame (1 dim)
            forward_world = quat_apply(
                self.robot_base_quat[robot_id], self.forward_vec)[:, :2]  # [num_envs, 2]
            forward_norm = forward_world / (
                torch.norm(forward_world, dim=1, keepdim=True) + 1e-6)
            to_target = self.command_target_world[:, :2] - self.robot_base_pos[robot_id][:, :2]
            to_target_norm = to_target / (torch.norm(to_target, dim=1, keepdim=True) + 1e-6)
            heading_normalized = torch.sum(
                forward_norm * to_target_norm, dim=1, keepdim=True)  # [num_envs, 1], [-1,1]

            # Payload tilt — pitch and roll (2 dims)
            # payload_quat shape: [num_envs, 4]
            payload_quat = self.root_states[:, 3:7]  # [num_envs, 4]

            # gravity in world frame is always [0, 0, -1] — just create it directly
            gravity_world = torch.zeros(self.num_envs, 3, device=self.device)
            gravity_world[:, 2] = -1.0  # [num_envs, 3]

            # Apply payload rotation to get gravity in payload frame
            payload_gravity = quat_apply(payload_quat, gravity_world)  # [num_envs, 3]

            # Take x,y components — forward tilt (pitch) and sideways tilt (roll)
            payload_tilt = payload_gravity[:, :2]  # [num_envs, 2]
                        
            
            high_obs_buf = torch.cat((
                self.robot_base_lin_vel[robot_id] * self.obs_scales.lin_vel,        # 3
                self.robot_base_ang_vel[robot_id] * self.obs_scales.ang_vel,       # 3
                self.robot_projected_gravity[robot_id],                            # 3
                self.target_pos_robot[robot_id], # Pointing from the robot to the target position
                self.robot_carrier_pos[robot_id],
                self.robot_partner_pos[robot_id], # Pointing from the robot to the other robot position (the frame of reference is the robot)
                self.robot_high_action_history_buf[robot_id][:, -1] ,              # 3 command velocities
                #heading_normalized,  # 1
                #payload_tilt,       # 2
                own_condition,   # 5 new observations about the robot's own condition
                #partner_condition    # 10 new observations about the partner robot's condition (summarized one considering multiple partners)
            ), dim = -1)

            self.robot_high_obs_buf[robot_id] = high_obs_buf


            # Add noise if configured
            if self.cfg.noise.add_noise:
                noise_scales = self.cfg.noise.noise_scales
                noise_level = self.cfg.noise.noise_level
                noise_vec = torch.cat((
                    # torch.zeros(3), base velocity is not used
                    torch.ones(3) * noise_scales.ang_vel * noise_level,
                    torch.ones(3) * noise_scales.gravity * noise_level,
                    torch.zeros(3),
                    torch.ones(12) * noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos,
                    torch.ones(12) * noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel,
                    torch.zeros(12)
                ), dim=0).to(self.device)
                
                obs_buf += (2 * torch.rand_like(obs_buf) - 1) * noise_vec

            ## Printing all the observation dimensions for debugging
            ## To see if anything is off

            # print(f"Robot {robot_id} observation dimensions:")
            """
            print(f"  Base linear velocity: {self.robot_base_lin_vel[robot_id].shape[1]} dimensions,{self.robot_base_lin_vel[robot_id]}")
            print(f"  Base angular velocity: {self.robot_base_ang_vel[robot_id].shape[1]} dimensions, {self.robot_base_ang_vel[robot_id]}")
            print(f"  Projected gravity: {self.robot_projected_gravity[robot_id].shape[1]} dimensions", f"{self.robot_projected_gravity[robot_id]}")
            print(f"  Commands: {self.robot_commands[robot_id][:, :3].shape[1]} dimensions")
            print(f"  DOF positions: {self.reindex((self.robot_dof_pos[robot_id] - self.default_dof_pos) * self.obs_scales.dof_pos).shape[1]} dimensions", f"{self.reindex((self.robot_dof_pos[robot_id] - self.default_dof_pos) * self.obs_scales.dof_pos)}")
            print(f"  DOF velocities: {self.reindex(self.robot_dof_vel[robot_id] * self.obs_scales.dof_vel).shape[1]} dimensions", f"{self.reindex(self.robot_dof_vel[robot_id] * self.obs_scales.dof_vel)}")
            """
            # # Add privileged information
            # priv_latent = torch.cat((
            #     self.reindex_feet(self.robot_contact_filt[robot_id].float() - 0.5),  # 4
            #     self.randomized_lag_tensor,  # 1
            #     self.mass_params_tensor,     # 4
            # ), dim=-1)  # Total: 4+1+4 = 9 dimensions
            
            # self.robot_low_obs_buf[robot_id] = torch.cat(...) (Final observation) used to be here

            # Skip history for now to avoid dimension issues
            if self.cfg.env.history_encoding:
                # Initialize with current observation repeated
                # self.robot_low_obs_buf[robot_id] = obs_buf
                self.robot_low_obs_history_buf[robot_id] = torch.where(
                    (self.episode_length_buf <= 1)[:, None, None], 
                    torch.stack([obs_buf] * self.cfg.env.history_len, dim=1),
                    torch.cat([
                        self.robot_low_obs_history_buf[robot_id][:, 1:],
                        obs_buf.unsqueeze(1)
                    ], dim=1)
                )

                self.robot_high_obs_history_buf[robot_id] = torch.where(
                    (self.episode_length_buf <= 1)[:, None, None], 
                    torch.stack([high_obs_buf] * self.cfg.env.history_len, dim=1),
                    torch.cat([
                        self.robot_high_obs_history_buf[robot_id][:, 1:],
                        high_obs_buf.unsqueeze(1)
                    ], dim=1)
                )

            # Final observation
            self.robot_low_obs_buf[robot_id] = torch.cat([obs_buf, self.robot_low_obs_history_buf[robot_id].view(self.num_envs, -1)], dim=-1)
            self.robot_high_obs_buf[robot_id] = torch.cat([high_obs_buf, self.robot_high_obs_history_buf[robot_id].view(self.num_envs, -1)], dim=-1)

            #print(f'obs_buf: {self.robot_low_obs_buf[robot_id].shape}')
            #print(f'his_buf: {self.robot_high_obs_buf[robot_id].shape}')
            



    def get_observations_for_robot(self, robot_id: int) -> torch.Tensor:
        """Get observations for a specific robot"""
        # return self.robot_low_obs_buf[robot_id]

        obs_full = self.robot_low_obs_buf[robot_id]  # [10, 495]
    
        # Split
        obs_current = obs_full[:, :45]  # Current
        obs_hist_flat = obs_full[:, 45:]  # Flattened history
        obs_hist_3d = obs_hist_flat.view(-1, 10, 45)  # Reshape
        
        return obs_full, obs_current, obs_hist_3d
    
    def get_high_observations(self, robot_id):
        """returns high observations for a specific robot
        Returns:
            obs_full: Full high-level observations [num_envs, num_highobs + (history_len*num_highobs)]
            current_obs: Current high-level observations [num_envs, num_highobs]
            history_obs_3d: Historical high-level observations [num_envs, history_len, 21]

        """

        obs_full = self.robot_high_obs_buf[robot_id]  # [10, num_highobs + history]

        # Split
        current_obs = obs_full[:, :self.num_highobs]  # Current
        history_obs_flat = obs_full[:, self.num_highobs:]  # Flattened history
        history_obs_3d = history_obs_flat.view(-1, self.cfg.env.history_len, self.num_highobs)  # Reshape

            

        return obs_full, current_obs, history_obs_3d

    # Per robot condition signals: These includes things like vel_tracking errors, foot contact ratio, tilt severity, etc. that can be used for reward shaping or auxiliary tasks

    def _get_robot_condition(self, robot_id):
        # 1. Persistent velocity tracking error
        cmd_vel = self.robot_commands[robot_id][:, :2]
        actual_vel = self.robot_base_lin_vel[robot_id][:, :2]
        tracking_error = torch.norm(cmd_vel - actual_vel, dim=1) / (
            torch.norm(cmd_vel, dim=1) + 1e-6)
        tracking_error = torch.clamp(tracking_error, 0.0, 1.0)

        # 2. Foot contact ratio
        contact_ratio = self.robot_contact_filt[robot_id].float().mean(dim=1)

        # 3. Tilt severity — correct sign
        tilt = torch.clamp(
            (self.robot_projected_gravity[robot_id][:, 2] + 1.0) / 2.0, 0.0, 1.0)

        # 4. Angular instability
        ang_instability = torch.clamp(
            torch.norm(self.robot_base_ang_vel[robot_id][:, :2], dim=1) / 2.0, 0.0, 1.0)

        # 5. Terrain irregularity from foot air time variance
        air_time_std = self.robot_feet_air_time[robot_id].std(dim=1)
        terrain_irregularity = torch.clamp(air_time_std / 0.2, 0.0, 1.0)

        return torch.stack([
            tracking_error,
            contact_ratio,
            tilt,
            ang_instability,
            terrain_irregularity   # NEW
        ], dim=1)  # [num_envs, 5]
    
    def _get_partner_summary(self, robot_id):
        partner_conditions = []
        
        for other_id in range(self.num_robots_per_env):
            if other_id == robot_id:
                continue
            partner_conditions.append(self._get_robot_condition(other_id))
        
        if len(partner_conditions) == 0:
            return torch.zeros(self.num_envs, 10, device=self.device)
        
        partner_stack = torch.stack(partner_conditions, dim=0)  # [N-1, num_envs, 5]
        
        partner_mean = partner_stack.mean(dim=0)          # [num_envs, 5]
        partner_max = partner_stack.max(dim=0)[0]         # [num_envs, 5]
        
        return torch.cat([partner_mean, partner_max], dim=1)  # [num_envs, 10]

    # ================ REWARD & COST FUNCTIONS - COMPLETE ================
    def _prepare_reward_function(self):
        """Prepare reward functions for multi-robot setup"""
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
        
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            
            reward_func_name = '_reward_' + name
            
            # Check if the reward function exists
            if hasattr(self, reward_func_name):
                self.reward_names.append(name)
                self.reward_functions.append(getattr(self, reward_func_name))
            else:
                print(f"Warning: Reward function '{reward_func_name}' not found. Skipping.")
                # Create a dummy function that returns zeros
                setattr(self, reward_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
                self.reward_names.append(name)
                self.reward_functions.append(getattr(self, reward_func_name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                            for name in self.reward_scales.keys()}
    
    def _prepare_high_reward_function(self):
        """Prepare reward functions for multi-robot setup"""
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.highrew_scales.keys()):
            scale = self.highrew_scales[key]
            if scale == 0:
                self.highrew_scales.pop(key) 
            else:
                self.highrew_scales[key] *= self.dt
        
        # prepare list of functions
        self.highrew_functions = []
        self.highrew_names = []
        
        for name, scale in self.highrew_scales.items():
            if name == "termination":
                continue
            
            reward_func_name = '_highrew_' + name
            
            # Check if the reward function exists
            if hasattr(self, reward_func_name):
                self.highrew_names.append(name)
                self.highrew_functions.append(getattr(self, reward_func_name))
            else:
                print(f"Warning: Reward function '{reward_func_name}' not found. Skipping.")
                # Create a dummy function that returns zeros
                setattr(self, reward_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
                self.highrew_names.append(name)
                self.highrew_functions.append(getattr(self, reward_func_name))

        # reward episode sums
        self.high_episode_sums = {name: torch.zeros(self.num_envs*self.num_robots_per_env, dtype=torch.float, device=self.device, requires_grad=False)
                            for name in self.highrew_scales.keys()}

    def _prepare_cost_function(self):
        """Prepare cost functions for multi-robot setup"""
        # remove zero scales
        for key in list(self.cost_scales.keys()):
            scale = self.cost_scales[key]
            if scale == 0:
                self.cost_scales.pop(key) 

        self.cost_functions = []
        self.cost_names = []
        self.cost_k_values = []
        self.cost_d_values_tensor = []

        for name, scale in self.cost_scales.items():
            cost_func_name = '_cost_' + name
            
            # Check if the cost function exists
            if hasattr(self, cost_func_name):
                self.cost_names.append(name)
                self.cost_functions.append(getattr(self, cost_func_name))
                self.cost_k_values.append(float(scale))
                print(f"✓ Loaded cost function: {cost_func_name}")
            else:
                print(f"⚠ Warning: Cost function '{cost_func_name}' not found. Skipping.")
                # Create a dummy function that returns zeros
                setattr(self, cost_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
                self.cost_names.append(name)
                self.cost_functions.append(getattr(self, cost_func_name))
                self.cost_k_values.append(float(scale))

        # Handle cost d values
        for name, value in self.cost_d_values.items():
            cost_func_name = '_cost_' + name
            if hasattr(self, cost_func_name):
                self.cost_d_values_tensor.append(float(value))
                print(f"✓ Loaded cost d-value for: {cost_func_name}")
            else:
                print(f"⚠ Warning: Cost function '{cost_func_name}' for d-value not found. Using default.")
                self.cost_d_values_tensor.append(float(value))

        self.cost_k_values = torch.FloatTensor(self.cost_k_values).view(1,-1).to(self.device)
        self.cost_d_values_tensor = torch.FloatTensor(self.cost_d_values_tensor).view(1,1,-1).to(self.device)

        self.cost_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                                for name in self.cost_scales.keys()}

    def compute_reward(self):
        """Compute rewards for multi-robot system"""
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_high_reward(self):
        """Compute high-level rewards"""
        # highrew_buf is 1d tensor [num_robots_per_env * num_env], while highrew_functions are 2d tensor [num_robots_per_env, num_env]
        
        self.highrew_buf = torch.zeros(self.num_envs*self.num_robots_per_env, dtype=torch.float, device=self.device)
        for i in range(len(self.highrew_functions)):
            name = self.highrew_names[i]
            rew = self.highrew_functions[i]().flatten() * self.highrew_scales[name]
            if rew.device != self.device:   ## Got device mismatch here during addition
                rew = rew.to(self.device)
            self.highrew_buf[:] += rew
            self.high_episode_sums[name] += rew
            
        if self.cfg.rewards.only_positive_rewards:
            self.highrew_buf[:] = torch.clip(self.highrew_buf[:], min=0.)
            
        if "termination" in self.highrew_scales:
            rew = self._reward_termination().flatten() * self.highrew_scales["termination"]
            self.highrew_buf += rew
            self.high_episode_sums["termination"] += rew
            print(f'termination added to the reward')

    
    def compute_cost(self):
        """Compute costs for multi-robot system"""
        self.cost_buf[:] = 0
        for i in range(len(self.cost_functions)):
            name = self.cost_names[i]
            cost = self.cost_functions[i]() * self.dt
            self.cost_buf[:, i] += cost
            self.cost_episode_sums[name] += cost

    def check_termination(self):
        """Check termination conditions for multi-robot system"""
        #Check if termination parts touch the ground or not, if they touch then reset the environment
        self.reset_buf = torch.any(
            torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
            dim=1)
        #Check if the episode length exceeds the max episode length, if it exceeds then reset the environment
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf
        #Check if the payload is right side up or not, if it is upside down then reset the environment
        upright_0 = self.robot_projected_gravity[0][:, 2] < -0.5
        upright_1 = self.robot_projected_gravity[1][:, 2] < -0.5
        upright_payload = self.payload_projected_gravity[:, 2] < -0.5
        self.reset_buf |= ~(upright_0 & upright_1 & upright_payload)
        #if the task is successful then reset the environment
        self.reset_buf |= self.success_buf
        # Update success rate
        self.success_counter.update(term_mask=self.reset_buf, success_mask=self.success_buf)


    def check_success(self):
        """Check if the task is successful
           Adding to the previous conditions where we just checked the distance between payload and target for success condition

           New stuff added are:
           checking if both robots are stable or not i.e. if the projected gravity vectors' z component is close to 1 or not
        
        """
        payload_pos = self.root_states[:, 0:2]
        payload_vel = self.root_states[:, 7:9]
        payload_speed = torch.norm(payload_vel, dim=1)
        payload_angular_vel = self.root_states[:, 10:13]
        payload_angular_speed = torch.norm(payload_angular_vel, dim=1)
        payload_stopped = (payload_speed < 0.5) & (payload_angular_speed < 1.0)
        target_pos = self.command_target_world[:, 0:2]
        
        ## Position : is it closer to target
        current_dist = torch.norm(target_pos - payload_pos, dim=1)
        position_ok = current_dist < 0.25  # can be changed for now 0.2 is set which is close enough

        ## Stability: Are both robots stable (not fallen)
        ## When robots are standing upright then z compnent points down and is close to -1
        ## When they fall sideways then they are closer to 0, and when they are upside down they are close to +1. 
        # So we can set a threshold like -0.85 to allow for some small tilts but still consider it stable
        upright_0 = self.robot_projected_gravity[0][:, 2] < -0.7
        upright_1 = self.robot_projected_gravity[1][:, 2] < -0.7
        upright_payload = self.payload_projected_gravity[:, 2] < -0.7
        stability_ok = upright_0 & upright_1 & upright_payload

        # Motion: Not crashing/moving wildly # Angular velocity should be low
        ang_vel_0 = torch.norm(self.robot_base_ang_vel[0][:, :2], dim=1) < 1.0
        ang_vel_1 = torch.norm(self.robot_base_ang_vel[1][:, :2], dim=1) < 1.0
        stable_motion = ang_vel_0 & ang_vel_1
        
        # Not experiencing extreme forces (100 was in config as well used for rewards)
        max_contact = torch.max(self.contact_forces.view(self.num_envs, -1), dim=1)[0]
        no_crash = max_contact < 1000.0  # Not hitting too hard

        ## Updating stability timer
        all_ok = stability_ok & stable_motion & no_crash
        self.stability_timer = torch.where(
            all_ok,
            self.stability_timer + self.dt,
            torch.zeros_like(self.stability_timer)
        )
        ## This is to ensure that the robot is not just briefly touching the target while falling, but is actually stable at the target position
        stable_long_enough = self.stability_timer > 0.1  # Stable for 0.1 seconds

        #self.success_buf = position_ok & stable_long_enough  & payload_stopped
        self.success_buf = position_ok & stable_long_enough
        print(f'Current distance to target: {current_dist}')
        if torch.any(self.success_buf):
            print(f"Success achieved!")
        

    # ================ REWARD FUNCTIONS ================
    def _reward_tracking_lin_vel(self):
        """Track linear velocity commands - average across robots"""
        lin_vel_errors = []
        for robot_id in range(self.num_robots_per_env):
            if self.robot_commands[robot_id].device != self.robot_base_lin_vel[robot_id].device:
                self.robot_commands[robot_id] = self.robot_commands[robot_id].to(self.robot_base_lin_vel[robot_id].device)

            lin_vel_error = torch.sum(
                torch.square(self.robot_commands[robot_id][:, :2] - 
                            self.robot_base_lin_vel[robot_id][:, :2]), dim=1)
            lin_vel_errors.append(torch.exp(-lin_vel_error / self.cfg.rewards.tracking_sigma))
        
        return torch.mean(torch.stack(lin_vel_errors), dim=0)

    def _reward_tracking_ang_vel(self):
        """Track angular velocity commands - average across robots"""
        ang_vel_errors = []
        for robot_id in range(self.num_robots_per_env):
            if self.robot_commands[robot_id].device != self.robot_base_lin_vel[robot_id].device:
                self.robot_commands[robot_id] = self.robot_commands[robot_id].to(self.robot_base_lin_vel[robot_id].device)
            ang_vel_error = torch.square(
                self.robot_commands[robot_id][:, 2] - 
                self.robot_base_ang_vel[robot_id][:, 2])
            ang_vel_errors.append(torch.exp(-ang_vel_error / self.cfg.rewards.tracking_sigma))
        
        return torch.mean(torch.stack(ang_vel_errors), dim=0)

    def _reward_lin_vel_z(self):
        """Penalize z-axis base linear velocity - average across robots"""
        z_vels = []
        for robot_id in range(self.num_robots_per_env):
            z_vels.append(torch.square(self.robot_base_lin_vel[robot_id][:, 2]))
        
        return torch.mean(torch.stack(z_vels), dim=0)

    def _reward_ang_vel_xy(self):
        """Penalize xy-axes base angular velocity - average across robots"""
        ang_vels = []
        for robot_id in range(self.num_robots_per_env):
            if self.robot_commands[robot_id].device != self.robot_base_ang_vel[robot_id].device:
                self.robot_commands[robot_id] = self.robot_commands[robot_id].to(self.robot_base_ang_vel[robot_id].device)
            ang_vels.append(torch.sum(
                torch.square(self.robot_base_ang_vel[robot_id][:, :2]), dim=1))
        
        return torch.mean(torch.stack(ang_vels), dim=0)

    def _reward_orientation(self):
        """Penalize non-flat base orientation - average across robots"""
        orientations = []
        for robot_id in range(self.num_robots_per_env):
            orientations.append(torch.sum(
                torch.square(self.robot_projected_gravity[robot_id][:, :2]), dim=1))
        
        return torch.mean(torch.stack(orientations), dim=0)

    def _reward_torques(self):
        """Penalize high torques - average across robots"""
        torque_penalties = []
        for robot_id in range(self.num_robots_per_env):
            if self.robot_torques[robot_id].device != self.robot_torques[robot_id].device:
                self.robot_torques[robot_id] = self.robot_torques[robot_id].to(self.robot_torques[robot_id].device)
            torque_penalties.append(torch.sum(
                torch.square(self.robot_torques[robot_id]), dim=1))
        
        return torch.mean(torch.stack(torque_penalties), dim=0)

    def _reward_dof_vel(self):
        """Penalize high joint velocities - average across robots"""
        dof_vel_penalties = []
        for robot_id in range(self.num_robots_per_env):
            dof_vel_penalties.append(torch.sum(torch.square(self.robot_dof_vel[robot_id]), dim=1))
        
        return torch.mean(torch.stack(dof_vel_penalties), dim=0)

    def _reward_action_rate(self):
        """Penalize rapid action changes - average across robots"""
        action_rates = []
        for robot_id in range(self.num_robots_per_env):
            if self.robot_last_actions[robot_id].device != self.robot_actions[robot_id].device:
                self.robot_last_actions[robot_id] = self.robot_last_actions[robot_id].to(self.robot_actions[robot_id].device)   
            action_rates.append(torch.sum(
                torch.square(self.robot_last_actions[robot_id] - self.robot_actions[robot_id]), dim=1))
        
        return torch.mean(torch.stack(action_rates), dim=0)

    def _reward_feet_air_time(self):
        """Reward coordinated foot timing - average across robots"""
        air_time_rewards = []
        for robot_id in range(self.num_robots_per_env):
            contact = self.contact_forces[:, self.feet_indices_per_robot[robot_id], 2] > 1.
            contact_filt = torch.logical_or(contact, self.robot_last_contacts[robot_id])
            self.robot_last_contacts[robot_id] = contact
            
            first_contact = (self.robot_feet_air_time[robot_id] > 0.) * contact_filt
            self.robot_feet_air_time[robot_id] += self.dt
            
            rew_airTime = torch.sum(
                (self.robot_feet_air_time[robot_id] - 0.5) * first_contact, dim=1)
            rew_airTime *= torch.norm(self.robot_commands[robot_id][:, :2], dim=1) > 0.1
            self.robot_feet_air_time[robot_id] *= ~contact_filt
            air_time_rewards.append(rew_airTime)
        
        return torch.mean(torch.stack(air_time_rewards), dim=0)

    def _reward_termination(self):
        """Terminal reward/penalty"""
        #self.reset_buf * ~self.time_out_buf * ~self.success_buf (for the high level termination penalty reward)
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_pos_limits(self):
        """Penalize dof positions too close to the limit - average across robots"""
        limit_penalties = []
        for robot_id in range(self.num_robots_per_env):
            out_of_limits = -(self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 0]).clip(max=0.)
            out_of_limits += (self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 1]).clip(min=0.)
            limit_penalties.append(torch.sum(out_of_limits, dim=1))
        
        return torch.mean(torch.stack(limit_penalties), dim=0)
    
    def _highrew_time_penalty(self):
        """Time penalty to incentivise the robot to finish as fast as possible"""
        return torch.full((self.num_robots_per_env, self.num_envs), -1, dtype=torch.float)

    def _highrew_guided_navigation(self):
        """+1 if the distance decrease or distance is less than a threshold (0.25), -1 otherwise
        """
        success_threshold = 0.25

        payload_pos = self.root_states[:, 0:2]
        current_dist = torch.norm(self.command_target_world[:, 0:2] - payload_pos, dim=1)

        ## Handling the first time initialization.
        ## For the first step, we don't have last distance to compare to, so we just initialize and give zero reward
        if not self.distance_initialized:
            self.last_payload_dist_nav = current_dist.clone()
            self.distance_initialized = True
            return torch.zeros((self.num_robots_per_env, self.num_envs), dtype=torch.float, device=self.device)
        
        ## Comparing the distance based on last step
        progress = self.last_payload_dist_nav - current_dist

        reward = torch.where((progress > 0) | (current_dist < success_threshold), 
                        torch.tensor(1.0, device=self.device), 
                        torch.tensor(-1.0, device=self.device))   ## Reward for decreasing distance, penalty otherwise
        
        ## Expanding to have shape (num_robots_per_env, num_envs)
        robot_reward = reward.unsqueeze(0).repeat(self.num_robots_per_env, 1) / self.num_robots_per_env  ## Shape: (num_robots_per_env, num_envs) .. sharing the reward equally
        self.last_payload_dist_nav = current_dist.clone()
        return robot_reward
    
    def _highrew_goal_direction(self): # Reward velocity in the direction of the goal, with cosine similarity more then 0.5 (the direction is < 120 degree from the goal direction)
        goal_dir = self.command_target_world[:, :2] / (torch.norm(self.command_target_world[:, :2], dim=1, keepdim=True) + 1e-6) * (torch.norm(self.command_target_world[:, :2], dim=1, keepdim=True) > 0.25).float() # only consider direction when there is a command
        vel_dir = self.root_states[:, 7:9] / (torch.norm(self.root_states[:, 7:9], dim=1, keepdim=True) + 1e-6) * (torch.norm(self.root_states[:, 7:9], dim=1, keepdim=True) > 0.3).float() # only consider direction when there is significant velocity
        cos_sim = torch.sum(goal_dir * vel_dir, dim=1)
        return (cos_sim > 0.5).float().unsqueeze(0).repeat(self.num_robots_per_env, 1) / self.num_robots_per_env

    def _highrew_highspeed_penalty(self):
        """Penalize high speeds near the target to encourage careful approach"""
        payload_speed = torch.norm(self.root_states[:, 7:9], dim=1)
        payload_pos = self.root_states[:, 0:2]
        k = 0.25  # penalty scaling factor
        current_dist = torch.norm(self.command_target_world[:, 0:2] - payload_pos, dim=1)
        excess_speed = payload_speed**2 - k * current_dist
        alpha = 2  # controls how quickly the penalty ramps up
        penalty = torch.where(
            excess_speed > 0,
            1 - torch.exp(-alpha * excess_speed),
            torch.zeros_like(excess_speed)
            )
        return -penalty.unsqueeze(0).repeat(self.num_robots_per_env, 1) / self.num_robots_per_env
    
    def _highrew_navigation(self):
        #TODO: Should be 2D, instead so that robot climbing up stair before going down counts as progress
        """+15 if the distance decrease, -5 otherwise
        """

        payload_pos = self.root_states[:, 0:2]
        current_dist = torch.norm(self.command_target_world[:, 0:2] - payload_pos, dim=1)

        ## Handling the first time initialization.
        ## For the first step, we don't have last distance to compare to, so we just initialize and give zero reward
        if not self.distance_initialized:
            self.last_payload_dist_nav = current_dist.clone()
            self.distance_initialized = True
            return torch.zeros((self.num_robots_per_env, self.num_envs), dtype=torch.float, device=self.device)
        
        ## Comparing the distance based on last step
        progress = self.last_payload_dist_nav - current_dist

        # reward = torch.where(progress > 0, 
        #                 torch.tensor(15.0, device=self.device), 
        #                 torch.tensor(0.0, device=self.device))   ## Reward for decreasing distance, penalty otherwise

        #reward = torch.clamp(progress * 50.0, min=-5.0, max=15.0)
        reward = 15.0 * torch.tanh((progress * 50.0)/5)*5
        
        ## Expanding to have shape (num_robots_per_env, num_envs)
        robot_reward = reward.unsqueeze(0).repeat(self.num_robots_per_env, 1) / self.num_robots_per_env  ## Shape: (num_robots_per_env, num_envs) .. sharing the reward equally
        self.last_payload_dist_nav = current_dist.clone()
        return robot_reward

    def _highrew_lin_vel_z(self):
        # Penalize z axis base linear velocity
        vel_z_0 = torch.square(self.robot_base_lin_vel[0][:, 2])
        vel_z_1 = torch.square(self.robot_base_lin_vel[1][:, 2])
        return -torch.stack([vel_z_0, vel_z_1], dim=1)

    def _highrew_extreme_actions(self):
        # Penalize extreme actions that are close to the limits
        extreme_penalties = []
        for robot_id in range(self.num_robots_per_env):
            out_of_limits = -(self.robot_commands[robot_id] - self.action_limits[:, 0]).clip(max=0.)
            out_of_limits += (self.robot_commands[robot_id] - self.action_limits[:, 1]).clip(min=0.)
            extreme_penalties.append(torch.sum(out_of_limits, dim=1))
        
        return -torch.stack(extreme_penalties, dim=1)

    def _highrew_velocity_coordination(self):
        # Existing linear velocity coordination
        vel_0 = self.robot_base_lin_vel[0][:, :2]
        vel_1 = self.robot_base_lin_vel[1][:, :2]
        
        vel_0_world = quat_apply(self.robot_base_quat[0], 
                                torch.cat([vel_0, torch.zeros_like(vel_0[:,0:1])], dim=1))[:,:2]
        vel_1_world = quat_apply(self.robot_base_quat[1],
                                torch.cat([vel_1, torch.zeros_like(vel_1[:,0:1])], dim=1))[:,:2]

        vel_0_norm = vel_0_world / (torch.norm(vel_0_world, dim=1, keepdim=True) + 1e-6)
        vel_1_norm = vel_1_world / (torch.norm(vel_1_world, dim=1, keepdim=True) + 1e-6)
        linear_agreement = (torch.sum(vel_0_norm * vel_1_norm, dim=1) + 1.0) / 2.0

        # penalize large angular velocity difference
        wz_0 = self.robot_base_ang_vel[0][:, 2]  # yaw rate robot 0
        wz_1 = self.robot_base_ang_vel[1][:, 2]  # yaw rate robot 1
        wz_diff = torch.abs(wz_0 - wz_1)
        angular_agreement = torch.exp(-wz_diff**2 / 1.0)  # 1=same rate, 0=very different

        # Combined
        reward = linear_agreement * 0.7 + angular_agreement * 0.3
        return reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)
    
    def _highrew_contact_coordination(self):
        """Both robots should be in stance simultaneously when pushing hard"""
        
        contacts_0 = self.robot_contact_filt[0].float().mean(dim=1)  # stance ratio
        contacts_1 = self.robot_contact_filt[1].float().mean(dim=1)
        
        # Both robots should have similar stance ratios
        # Divergence means one robot is carrying all the load
        stance_balance = 1.0 - torch.abs(contacts_0 - contacts_1)  # [0,1]
        
        # Weight by how hard terrain is (tracking error as proxy)
        tracking_0 = self._get_robot_condition(0)[:, 0]
        tracking_1 = self._get_robot_condition(1)[:, 0]
        terrain_difficulty = (tracking_0 + tracking_1) / 2.0
        
        # More important to be balanced on hard terrain
        reward = stance_balance * (0.5 + terrain_difficulty * 0.5)
        
        return reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)

    def _highrew_success(self):
        """Reward only for QUALITY successes"""
        """+1 if the task complete.
        Also computed based on the payload position only for now.

        ## Since the reward is once again based on target reaching the destination, the rewards if computed per robots will have same value per env.
        ## Modifying to match the shape (num_robots_per_env, num_envs) for consistency with other high-level rewards
        """
        
        # Base success reward (only if properly successful)
        base_reward = torch.where(self.success_buf, 
                                torch.tensor(1.0, device=self.device), 
                                torch.tensor(0.0, device=self.device))
        """
        # Bonus for doing it quickly
        time_bonus = torch.where(
            self.success_buf,
            (self.max_episode_length - self.episode_length_buf).float() / self.max_episode_length * 500.0,
            torch.zeros_like(self.episode_length_buf).float()
        )
        
        # Penalty for flipping even if reached target
        payload_pos = self.root_states[:, 0:2]
        target_pos = self.command_target_world[:, 0:2]
        dist_to_target = torch.norm(target_pos - payload_pos, dim=1)
        position_ok = dist_to_target < self.success_threshold
        """
        # Total
        #total_reward = torch.clamp(base_reward + time_bonus, min=0.0)
        
        return base_reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)

    def _highrew_termination(self):
        """termination penalty"""
        return torch.full((self.num_robots_per_env, self.num_envs), 0, dtype=torch.float)
    
    def _highrew_direction(self):
        """Penalize the difference between direction of the 2 robots
        # Horizontal angle between 2 robots (angle between 2 robot's base on x, y plane)

        Question: Do we also need to consider the direction towards the target destination?
        For now, just the alignment between 2 robots is considered
        +-5 is set as range because the other rewards are in the range of 10s and 100s... small would mean this reward would be negligible
        """
        ## Self.forward_vec is already defined as [1, 0, 0]
        ## Transforming it from each robot's base frame to world frame
        forward_robot_0_world = quat_apply(self.robot_base_quat[0], self.forward_vec)
        forward_robot_1_world = quat_apply(self.robot_base_quat[1], self.forward_vec) 

        
        forward_robot_0 = forward_robot_0_world[:, :2]  # [num_envs, 2]  ## Only the x, y components are needed for horizontal angle calculation
        forward_robot_1 = forward_robot_1_world[:, :2]  

        ## Normalizing the vectors
        forward_robot_0 = forward_robot_0 / torch.norm(forward_robot_0, dim=1, keepdim=True)
        forward_robot_1 = forward_robot_1 / torch.norm(forward_robot_1, dim=1, keepdim=True)

        # Cosine similarity = dot product of normalized vectors
        alignment = torch.sum(forward_robot_0 * forward_robot_1, dim=1)   # 1.0 = same direction, 0.0 = perpendicular, -1.0 = opposite

        reward = torch.clamp(alignment * 5.0, min=-0.05, max=5.0)  # Scale to +-5
        robot_reward = reward.unsqueeze(0).repeat(self.num_robots_per_env, 1) / self.num_robots_per_env  ## Shape: (num_robots_per_env, num_envs) .. sharing the reward equally
        return robot_reward.to(self.device)

    def _highrew_direction_to_target(self):
        robot_pos_0 = self.robot_base_pos[0][:, :2]  # 2D only
        robot_pos_1 = self.robot_base_pos[1][:, :2]

        # 2D vector to target
        to_target_0 = self.command_target_world[:, :2] - robot_pos_0
        to_target_1 = self.command_target_world[:, :2] - robot_pos_1

        # 2D forward direction
        forward_0 = quat_apply(self.robot_base_quat[0], self.forward_vec)[:, :2]
        forward_1 = quat_apply(self.robot_base_quat[1], self.forward_vec)[:, :2]

        # Normalize in 2D
        to_target_0 = to_target_0 / (torch.norm(to_target_0, dim=1, keepdim=True) + 1e-6)
        to_target_1 = to_target_1 / (torch.norm(to_target_1, dim=1, keepdim=True) + 1e-6)
        forward_0 = forward_0 / (torch.norm(forward_0, dim=1, keepdim=True) + 1e-6)
        forward_1 = forward_1 / (torch.norm(forward_1, dim=1, keepdim=True) + 1e-6)

        # Cosine similarity in horizontal plane only
        alignment_0 = torch.sum(to_target_0 * forward_0, dim=1)  # [-1, 1]
        alignment_1 = torch.sum(to_target_1 * forward_1, dim=1)

        # Shift to [0,1] then scale — no negative rewards
        reward_0 = ((alignment_0 + 1.0) / 2.0) * 6.0  # [0, 6]
        reward_1 = ((alignment_1 + 1.0) / 2.0) * 6.0

        robot_reward = torch.stack([reward_0, reward_1], dim=0)
        return robot_reward.to(self.device)

    def _highrew_efficient_navigation(self):
        """Reward payload movement efficiency"""
        
        # === Payload movement ===
        payload_pos = self.root_states[:, 0:2]
        payload_vel = self.root_states[:, 7:9]
        payload_speed = torch.norm(payload_vel, dim=1)
        
        # Info about target
        target_pos = self.command_target_world[:, 0:2]
        to_target = target_pos - payload_pos
        dist_to_target = torch.norm(to_target, dim=1)
        dir_to_target = to_target / (dist_to_target.unsqueeze(-1) + 1e-6)
        
        
        # How much of total speed is toward target?
        speed_toward_target = torch.sum(payload_vel * dir_to_target, dim=1)
        efficiency = speed_toward_target / (payload_speed + 1e-6)  # 1 = perfect, 0 = wasted motion
        efficiency = torch.clamp(efficiency, min=0)  # Only positive
        
        ## If far,we want to move a bit faster faster. If close, want to slow down for precision.
        ## But keeping it in ranges like max speed is 1.0 and min speed is 0.4  
        desired_speed = torch.where(
            dist_to_target > 2.0,
            torch.clamp(dist_to_target * 0.15, min=0.2, max=0.5),  # smooth far field
            torch.ones_like(dist_to_target) * 0.3   # constant near target for stability
        )
        #speed_exceed_squared = torch.square(torch.clip(speed_toward_target - desired_speed, min=0.0))
        speed_exceed_squared = torch.square(torch.clip(payload_speed - desired_speed, min=0.0))
        speed_reward = torch.exp(-speed_exceed_squared / 4)
        
        # === Combined: Speed * Efficiency ===
        # This rewards:
        # - Moving at right speed
        # - Moving directly toward target (not sideways)
        #total_reward = speed_reward * efficiency
        total_reward = speed_reward
        
        #Small progress bonus
        if hasattr(self, 'last_payload_dist_eff'):
            progress = self.last_payload_dist_eff - dist_to_target
            progress_bonus = torch.clamp(progress * 2.0, min=0, max=0.2)
            total_reward = total_reward * (1.0 + progress_bonus)
            # total_reward *= (1.0 + torch.clamp(progress * 2.0, min=0))
        
        # Zero reward when already at target — removes conflict with stability timer
        at_target = (dist_to_target < 0.25).float()
        total_reward = total_reward * (1.0 - at_target)

        return total_reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)

    def _highrew_forward_locomotion(self):
        """Reward commanding velocity toward target in world frame"""
        
        # Target direction — same for both robots
        payload_pos = self.root_states[:, 0:2]                          # [num_envs, 2]
        to_target = self.command_target_world[:, :2] - payload_pos      # [num_envs, 2]
        dir_to_target = to_target / (
            torch.norm(to_target, dim=1, keepdim=True) + 1e-6)          # [num_envs, 2]
        
        rewards = []
        for robot_id in range(self.num_robots_per_env):
            # Robot forward and right vectors in world frame
            forward_world = quat_apply(
                self.robot_base_quat[robot_id], 
                self.forward_vec)[:, :2]                                 # [num_envs, 2]
            forward_world = forward_world / (
                torch.norm(forward_world, dim=1, keepdim=True) + 1e-6)  # [num_envs, 2]
            
            # Right vector = perpendicular to forward in 2D
            right_world = torch.stack([
                -forward_world[:, 1], 
                forward_world[:, 0]], dim=1)                            # [num_envs, 2]
            
            # Commanded velocity components
            cmd_vx = self.robot_commands[robot_id][:, 0]                 # [num_envs]
            cmd_vy = self.robot_commands[robot_id][:, 1]                 # [num_envs]
            
            # Convert to world frame
            cmd_world = (forward_world * cmd_vx.unsqueeze(1) + 
                        right_world  * cmd_vy.unsqueeze(1))             # [num_envs, 2]
            
            # How much commanded velocity is toward target
            cmd_speed = torch.norm(cmd_world, dim=1)                     # [num_envs]
            cmd_toward_target = torch.sum(
                cmd_world * dir_to_target, dim=1)                        # [num_envs]
            
            # Directional efficiency: [-1, 1] → shift to [0, 1]
            forward_efficiency = cmd_toward_target / (cmd_speed + 1e-6) # [num_envs]
            reward = (forward_efficiency + 1.0) / 2.0                   # [num_envs], [0,1]
            
            rewards.append(reward)
        
        return torch.stack(rewards, dim=0)                               # [num_robots, num_envs]
    

    def _highrew_angular_vel_smoothness(self):
        # Instead of negative penalty, reward LOW angular velocity
        # Range [0, 1] — 1=not spinning, 0=spinning fast
        
        wz_0 = self.robot_commands[0][:, 2]
        wz_1 = self.robot_commands[1][:, 2]
        
        # Gaussian centered at zero — reward small wz
        stillness_0 = torch.exp(-wz_0.pow(2) / 0.5)  # 1=no spin, ~0=fast spin
        stillness_1 = torch.exp(-wz_1.pow(2) / 0.5)
        
        # Weight by facing alignment — only reward stillness when already facing target
        robot_pos_0 = self.robot_base_pos[0][:, :2]
        robot_pos_1 = self.robot_base_pos[1][:, :2]
        
        to_target_0 = self.command_target_world[:, :2] - robot_pos_0
        to_target_1 = self.command_target_world[:, :2] - robot_pos_1
        to_target_0 = to_target_0 / (torch.norm(to_target_0, dim=1, keepdim=True) + 1e-6)
        to_target_1 = to_target_1 / (torch.norm(to_target_1, dim=1, keepdim=True) + 1e-6)
        
        forward_0 = quat_apply(self.robot_base_quat[0], self.forward_vec)[:, :2]
        forward_1 = quat_apply(self.robot_base_quat[1], self.forward_vec)[:, :2]
        forward_0 = forward_0 / (torch.norm(forward_0, dim=1, keepdim=True) + 1e-6)
        forward_1 = forward_1 / (torch.norm(forward_1, dim=1, keepdim=True) + 1e-6)
        
        facing_0 = torch.clamp((torch.sum(to_target_0 * forward_0, dim=1) + 1.0) / 2.0, 0.0, 1.0)
        facing_1 = torch.clamp((torch.sum(to_target_1 * forward_1, dim=1) + 1.0) / 2.0, 0.0, 1.0)
        
        # Reward: high when facing target AND not spinning
        reward_0 = stillness_0 * facing_0
        reward_1 = stillness_1 * facing_1
        
        reward = (reward_0 + reward_1) / 2.0  # [0, 1]
        return reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)



    def _highrew_payload_stability(self):
        """Penalize payload tilting — forces careful movement on terrain"""
        # payload orientation from root_states
        payload_quat = self.root_states[:, 3:7]
        payload_gravity = quat_apply(payload_quat, 
                                    self.gravity_vec)  # gravity in payload frame
        
        # z component close to -1 = upright payload
        tilt = 1.0 + payload_gravity[:, 2]  # 0=upright, 2=upside down
        
        stability_reward = torch.exp(-tilt.pow(2) / 0.1)  # [0,1]
        return stability_reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)

        
    # ================ COST FUNCTIONS ================
    def _cost_dof_pos_limits(self):
        ##Cost for joint position limits - average across robots##
        limit_costs = []
        for robot_id in range(self.num_robots_per_env):
            out_of_limits = -(self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 0]).clip(max=0.)
            out_of_limits += (self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 1]).clip(min=0.)
            limit_costs.append(torch.sum(out_of_limits, dim=1))
        
        return torch.mean(torch.stack(limit_costs), dim=0)

    def _cost_torque_limits(self):
        """Cost for torque limits - average across robots"""
        torque_costs = []
        for robot_id in range(self.num_robots_per_env):
            torque_costs.append(torch.sum(
                (torch.abs(self.robot_torques[robot_id]) - 
                 self.torque_limits * self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1))
        
        return torch.mean(torch.stack(torque_costs), dim=0)

    def _cost_collision(self):
        """Cost for collisions - use combined contact forces"""
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)

    # ================ RESET FUNCTIONS ================
    def reset_idx(self, env_ids):
        """Reset specified environments"""
        if len(env_ids) == 0:
            return
        
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length == 0):
            self._update_command_curriculum(env_ids)
        
        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        # self._resample_commands(env_ids)

        # reset the target position
        self._reset_target_position(env_ids)
        
        # reset buffers
        for robot_id in range(self.num_robots_per_env):
            self.robot_last_actions[robot_id][env_ids] = 0.
            self.robot_last_dof_vel[robot_id][env_ids] = 0.
            self.robot_last_torques[robot_id][env_ids] = 0.
            self.robot_feet_air_time[robot_id][env_ids] = 0.
            self.robot_low_obs_history_buf[robot_id][env_ids, :, :] = 0.
            
            self.robot_low_action_history_buf[robot_id][env_ids, :, :] = 0.
            self.robot_high_action_history_buf[robot_id][env_ids, :, :] = 0.

            self.robot_contact_buf[robot_id][env_ids, :, :] = 0.
            self.robot_lag_buffer[robot_id][env_ids, :, :] = 0.
            self.robot_phase[robot_id][env_ids, :] = 0.
            self.robot_phase_time[robot_id][env_ids, :] = 0.
        
        ## Update distance tracking for reset environments
        if len(env_ids) > 0:
            payload_pos = self.root_states[env_ids, 0:3]
            current_dist = torch.norm(self.command_target_world[env_ids] - payload_pos, dim=1)
            self.last_payload_dist_eff[env_ids] = current_dist.clone()
            self.last_payload_dist_nav[env_ids] = current_dist.clone()  

        # reset common buffers
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.success_buf[env_ids] = 0
        self.stability_timer[env_ids] = 0.0
        
        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(
                self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        
        for key in self.cost_episode_sums.keys():
            self.extras["episode"]['cost_' + key] = torch.mean(
                self.cost_episode_sums[key][env_ids]) / self.max_episode_length_s
            self.cost_episode_sums[key][env_ids] = 0.

        for key in self.high_episode_sums.keys():
            self.extras["episode"]['high_' + key] = torch.mean(
                self.high_episode_sums[key][env_ids]) / self.max_episode_length_s
            self.high_episode_sums[key][env_ids] = 0.
        
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf.repeat(self.num_robots_per_env) #Repeat the time out bufs for all the robots

    def _reset_dofs(self, env_ids):
        """Reset DOF states for specified environments"""
        for robot_id in range(self.num_robots_per_env):
            dof_start, dof_end = self.robot_dof_indices[robot_id]
            self.dof_pos[env_ids, dof_start:dof_end] = self.default_dof_pos * torch_rand_float(
                0.5, 1.5, (len(env_ids), 12), device=self.device)
            self.dof_vel[env_ids, dof_start:dof_end] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def _reset_root_states(self, env_ids):
        """Reset root states for specified environments"""
        #TODO: Make it a bit higher to avoid robots being stuck
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device)
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        
        # Randomize base velocities and orientation (only yaw, keep upright)
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device)
        # Create quaternions with only yaw rotation (roll=0, pitch=0), for upright standing
        roll = torch.zeros(len(env_ids), device=self.device)
        pitch = torch.zeros(len(env_ids), device=self.device)
        yaw = torch_rand_float(-np.pi, np.pi, (len(env_ids), 1), device=self.device).squeeze(-1)
        self.root_states[env_ids, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        self.root_states[env_ids, 2:3] += torch_rand_float(0, 0.2, (len(env_ids), 1), device=self.device)
        

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    # ================ COMMAND FUNCTIONS - COMPLETE ================
    def _resample_commands(self, env_ids):
        """Resample commands for both robots"""
        for robot_id in range(self.num_robots_per_env):
            self.robot_commands[robot_id][env_ids, 0] = torch_rand_float(
                self.command_ranges["lin_vel_x"][0], 
                self.command_ranges["lin_vel_x"][1],
                (len(env_ids), 1), device=self.device).squeeze(1)
            self.robot_commands[robot_id][env_ids, 1] = torch_rand_float(
                self.command_ranges["lin_vel_y"][0],
                self.command_ranges["lin_vel_y"][1],
                (len(env_ids), 1), device=self.device).squeeze(1)
            
            if self.cfg.commands.heading_command:
                self.robot_commands[robot_id][env_ids, 3] = torch_rand_float(
                    self.command_ranges["heading"][0],
                    self.command_ranges["heading"][1],
                    (len(env_ids), 1), device=self.device).squeeze(1)
            else:
                self.robot_commands[robot_id][env_ids, 2] = torch_rand_float(
                    self.command_ranges["ang_vel_yaw"][0],
                    self.command_ranges["ang_vel_yaw"][1],
                    (len(env_ids), 1), device=self.device).squeeze(1)
            
            # Set small commands to zero
            self.robot_commands[robot_id][env_ids, :2] *= (
                torch.norm(self.robot_commands[robot_id][env_ids, :2], dim=1) > 0.1).unsqueeze(1)
            
    def _reset_target_position(self, env_ids):
        """Reset target position for specified environments"""
        self.command_target_world[env_ids, 0:2] = self.root_states[env_ids, 0:2]
        target_offsets = torch_rand_float(-self.target_range, self.target_range, (len(env_ids), 2), device=self.device)  # (N, 2)
        self.command_target_world[env_ids, 0:2] += target_offsets

        relative_vector = self.command_target_world.clone()
        relative_vector[env_ids, :2] -= self.root_states[env_ids, 0:2]
        self.target_pos_root[env_ids, :] = quat_rotate_inverse(
                self.root_quat[env_ids, :], relative_vector[env_ids, :]) #Apply quaternion
        print(f"New target positions (world frame) for envs {env_ids}: {self.command_target_world[env_ids, 0:2]}")
        

    # ================ DOMAIN RANDOMIZATION - COMPLETE ================
    def _push_robots(self):
        """Apply random velocity perturbations to robot bases"""
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        # Apply to root state (affects whole actor including both robots)
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, 
                                                    (self.num_envs, 2), device=self.device)
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _disturbance_robots(self):
        """Apply random force disturbances"""
        disturbance = torch_rand_float(
            self.cfg.domain_rand.disturbance_range[0],
            self.cfg.domain_rand.disturbance_range[1],
            (self.num_envs, 3), device=self.device)
        
        # Apply to both robot bases
        for robot_id in range(self.num_robots_per_env):
            base_idx = self.robot_base_indices[robot_id]
            self.disturbance[:, base_idx, :] = disturbance
        
        self.gym.apply_rigid_body_force_tensors(
            self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance),
            space=gymapi.CoordinateSpace.LOCAL_SPACE)

    # ================ TERRAIN FUNCTIONS ================
    def _get_heights(self, env_ids=None):
        """Get terrain heights around robots (use robot 0 as reference)"""
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")
        
        if env_ids:
            points = quat_apply_yaw(
                self.robot_base_quat[0][env_ids].repeat(1, self.num_height_points), 
                self.height_points[env_ids]) + (self.robot_base_pos[0][env_ids]).unsqueeze(1)
        else:
            points = quat_apply_yaw(
                self.robot_base_quat[0].repeat(1, self.num_height_points), 
                self.height_points) + (self.robot_base_pos[0]).unsqueeze(1)
        
        points += self.terrain.cfg.border_size
        points = (points / self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)
        
        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)
        
        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    # ================ CAMERA FUNCTIONS ================
    def attach_camera(self, i, env_handle, actor_handle):
        """Attach camera to the multi-robot system"""
        if self.cfg.depth.use_camera:
            config = self.cfg.depth
            camera_props = gymapi.CameraProperties()
            camera_props.width = config.original[0]
            camera_props.height = config.original[1]
            camera_props.enable_tensors = True
            camera_props.horizontal_fov = config.horizontal_fov

            camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
            self.cam_handles.append(camera_handle)

            local_transform = gymapi.Transform()
            local_transform.p = gymapi.Vec3(*config.position)
            local_transform.r = gymapi.Quat.from_euler_zyx(0, np.radians(config.angle[0]), 0)
            
            # Attach to the main payload or robot 0
            root_handle = self.gym.get_actor_root_rigid_body_handle(env_handle, actor_handle)
            self.gym.attach_camera_to_body(camera_handle, env_handle, root_handle, 
                                         local_transform, gymapi.FOLLOW_TRANSFORM)

    def update_depth_buffer(self):
        """Update depth camera buffer"""
        if not self.cfg.depth.use_camera or self.global_counter % self.cfg.depth.update_interval != 0:
            return
        
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)

        for i in range(self.num_envs):
            depth_image_ = self.gym.get_camera_image_gpu_tensor(
                self.sim, self.envs[i], self.cam_handles[i], gymapi.IMAGE_DEPTH)
            depth_image = gymtorch.wrap_tensor(depth_image_)
            depth_image = self.process_depth_image(depth_image, i)

            if (self.episode_length_buf <= 1)[i]:
                self.depth_buffer[i] = torch.stack([depth_image] * self.cfg.depth.buffer_len, dim=0)
            else:
                self.depth_buffer[i] = torch.cat([
                    self.depth_buffer[i, 1:], depth_image.to(self.device).unsqueeze(0)], dim=0)
        
        self.gym.end_access_image_tensors(self.sim)

    def process_depth_image(self, depth_image, env_id):
        """Process depth image with noise and normalization"""
        depth_image = self.crop_depth_image(depth_image)
        depth_image += self.cfg.depth.dis_noise * 2 * (torch.rand(1)-0.5)[0]
        depth_image = torch.clip(depth_image, -self.cfg.depth.far_clip, -self.cfg.depth.near_clip)
        depth_image = self.resize_transform(depth_image[None, :]).squeeze()
        depth_image = self.normalize_depth_image(depth_image)
        return depth_image

    def crop_depth_image(self, depth_image):
        """Crop depth image"""
        return depth_image[:-2, 4:-4]

    def normalize_depth_image(self, depth_image):
        """Normalize depth image"""
        depth_image = depth_image * -1
        depth_image = (depth_image - self.cfg.depth.near_clip) / (self.cfg.depth.far_clip - self.cfg.depth.near_clip) - 0.5
        return depth_image

    def set_camera(self, position, lookat):
        """Set camera position and direction"""
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    # ================ CURRICULUM FUNCTIONS ================
    def _update_terrain_curriculum(self, env_ids):
        """Update terrain curriculum for multi-robot"""
        if not self.init_done:
            return
        
        # Use robot 0 for distance calculation
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        move_up = distance > self.terrain.env_length / 2
        move_down = (distance < torch.norm(self.robot_commands[0][env_ids, :2], dim=1) * 
                    self.max_episode_length_s * 0.5) * ~move_up
        
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        self.terrain_levels[env_ids] = torch.where(
            self.terrain_levels[env_ids] >= self.max_terrain_level,
            torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
            torch.clip(self.terrain_levels[env_ids], 0))
        
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]


    def _update_command_curriculum(self, env_ids):
        """Update command curriculum for multi-robot"""
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.1, 
                                                         -self.cfg.commands.max_backward_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.1, 
                                                         0., self.cfg.commands.max_forward_curriculum)
            self.command_ranges["lin_vel_y"][0] = np.clip(self.command_ranges["lin_vel_y"][0] - 0.1, 
                                                         -self.cfg.commands.max_lat_curriculum, 0.)
            self.command_ranges["lin_vel_y"][1] = np.clip(self.command_ranges["lin_vel_y"][1] + 0.1, 
                                                         0., self.cfg.commands.max_lat_curriculum)
            
    def _update_targetpos_curriculum(self):
        """Update target position curriculum based on success rate"""
        if self.target_range < self.cfg.targetpos.max_curriculum:
            self.target_range += 0.2
        return self.target_range #Updated target range is returned for logging purposes

    # ================ UTILITY FUNCTIONS ================
    def reindex(self,tensor):
        #sim2real purpose
        return tensor[:,[3,4,5,0,1,2,9,10,11,6,7,8]]
    
    def reindex_feet(self, tensor):
        """Reindex feet (FR, FL, RR, RL -> FL, FR, RL, RR)"""
        return tensor[:, [1, 0, 3, 2]]

    def _draw_debug_vis(self):
        """Draw debug visualizations"""
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        
        # Use robot 0 for debug visualization
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.robot_base_quat[0][i].repeat(heights.shape[0]), 
                                         self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
        
        # Draw depth image if enabled
        if self.cfg.depth.use_camera:
            window_name = "Depth Image"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image", self.depth_buffer[self.lookat_id, -1].cpu().numpy() + 0.5)
            cv2.waitKey(1)

    def reset(self):
        """Reset all environments"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs_dict, _, _, _, _, _, _, _ = self.step({
            0: torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False),
            1: torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False)
        })
        return obs_dict

    

    # ================ BASE CLASS OVERRIDES ================
    def create_sim(self):
        """Create simulation, terrain and environments"""
        self.up_axis_idx = 2
        if self.cfg.depth.use_camera:
            self.graphics_device_id = self.sim_device_id
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type == 'plane':
            self._create_ground_plane()
        elif mesh_type == 'heightfield':
            self._create_heightfield()
        elif mesh_type == 'trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        
        self._create_envs()

    def _create_ground_plane(self):
        """Create ground plane"""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_heightfield(self):
        """Create heightfield terrain"""
        hf_params = gymapi.HeightFieldProperties()
        hf_params.column_scale = self.terrain.horizontal_scale
        hf_params.row_scale = self.terrain.horizontal_scale
        hf_params.vertical_scale = self.terrain.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows
        hf_params.transform.p.x = -self.terrain.border_size
        hf_params.transform.p.y = -self.terrain.border_size
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _create_trimesh(self):
        """Create trimesh terrain"""
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]
        tm_params.transform.p.x = -self.terrain.cfg.border_size
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), 
                                 self.terrain.triangles.flatten(order='C'), tm_params)
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    # ================ ADDITIONAL REWARD/COST FUNCTIONS ================
    # Add any additional reward/cost functions from single-robot environment here
    # following the same multi-robot averaging pattern

    def _reward_base_height(self):
        """Penalize base height away from target - average across robots"""
        base_heights = []
        for robot_id in range(self.num_robots_per_env):
            base_height = self._get_base_heights_for_robot(robot_id)
            base_heights.append(torch.square(base_height - self.cfg.rewards.base_height_target))
        
        return torch.mean(torch.stack(base_heights), dim=0)

    def _get_base_heights_for_robot(self, robot_id):
        """Get base height for a specific robot relative to terrain"""
        if self.cfg.terrain.mesh_type == 'plane':
            return self.robot_base_pos[robot_id][:, 2].clone()
        
        # Simplified implementation - use robot's base position z-coordinate
        return self.robot_base_pos[robot_id][:, 2]

    def _reward_powers(self):
        """Penalize power consumption - average across robots"""
        powers = []
        for robot_id in range(self.num_robots_per_env):
            powers.append(torch.sum(torch.abs(self.robot_torques[robot_id]) * 
                                  torch.abs(self.robot_dof_vel[robot_id]), dim=1))
        
        return torch.mean(torch.stack(powers), dim=0)

    # Add more reward/cost functions as needed from single-robot environment...



    # ================ REWARD & COST FUNCTIONS ================

    def _prepare_reward_function(self):
        """Prepare reward functions for multi-robot setup"""

        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
        
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        self.highrew_functions = []
        self.highrew_names = []
        
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            
            reward_func_name = '_reward_' + name
            
            # Check if the reward function exists
            if hasattr(self, reward_func_name):
                self.reward_names.append(name)
                self.reward_functions.append(getattr(self, reward_func_name))

            else:  ## Just done for now so that the low level rewards runs during test... need to complete the missing reward functions later
                print(f"Warning: Reward function '{reward_func_name}' not found. Skipping.")  
                # Create a dummy function that returns zeros
                setattr(self, reward_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
                self.reward_names.append(name)
                self.reward_functions.append(getattr(self, reward_func_name))
        
        for name, scale in self.highrew_scales.items():
            highrew_func_name = '_highrew_'+ name
            self.highrew_names.append(name)
            self.highrew_functions.append(getattr(self, highrew_func_name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                            for name in self.reward_scales.keys()}

        ## Creating similar episode wise buffer for high level rewards 
        self.highrew_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                            for name in self.highrew_scales.keys()}


    ## Not used currently but keeping it just in case
    def _prepare_cost_function(self):
        """Prepare cost functions for multi-robot setup"""
        # remove zero scales
        for key in list(self.cost_scales.keys()):
            scale = self.cost_scales[key]
            if scale == 0:
                self.cost_scales.pop(key) 

        self.cost_functions = []
        self.cost_names = []
        self.cost_k_values = []
        self.cost_d_values_tensor = []

        for name, scale in self.cost_scales.items():
            cost_func_name = '_cost_' + name
            
            # Check if the cost function exists
            if hasattr(self, cost_func_name):
                self.cost_names.append(name)
                self.cost_functions.append(getattr(self, cost_func_name))
                self.cost_k_values.append(float(scale))
                print(f"✓ Loaded cost function: {cost_func_name}")
            else:
                print(f"⚠ Warning: Cost function '{cost_func_name}' not found. Skipping.")
                # Create a dummy function that returns zeros
                setattr(self, cost_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
                self.cost_names.append(name)
                self.cost_functions.append(getattr(self, cost_func_name))
                self.cost_k_values.append(float(scale))

        # Handle cost d values
        for name, value in self.cost_d_values.items():
            cost_func_name = '_cost_' + name
            if hasattr(self, cost_func_name):
                self.cost_d_values_tensor.append(float(value))
                print(f"✓ Loaded cost d-value for: {cost_func_name}")
            else:
                print(f"⚠ Warning: Cost function '{cost_func_name}' for d-value not found. Using default.")
                self.cost_d_values_tensor.append(float(value))

        self.cost_k_values = torch.FloatTensor(self.cost_k_values).view(1,-1).to(self.device)
        self.cost_d_values_tensor = torch.FloatTensor(self.cost_d_values_tensor).view(1,1,-1).to(self.device)

        self.cost_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                                for name in self.cost_scales.keys()}

    def compute_reward(self):
        """Compute rewards for multi-robot system"""
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew
    



    def compute_cost(self):
        """Compute costs for multi-robot system"""
        self.cost_buf[:] = 0
        for i in range(len(self.cost_functions)):
            name = self.cost_names[i]
            cost = self.cost_functions[i]() * self.dt
            self.cost_buf[:, i] += cost
            self.cost_episode_sums[name] += cost
    """
    def check_termination(self):
        #Check termination conditions for multi-robot system
        self.reset_buf = torch.any(
            torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
            dim=1)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf

    """


#===========================================================================================
#===========================================================================================

# import numpy as np
# import os
# from isaacgym.torch_utils import *
# from isaacgym import gymtorch, gymapi, gymutil
# import torch
# from typing import Dict
# import random

# # env related
# from envs.base_env import BaseEnv

# # utils
# from utils.terrain import Terrain
# from utils.helpers import quat_apply_yaw, wrap_to_pi, get_scale_shift, random_quat
# from utils.helpers import class_to_dict
# from utils.success_counter import SuccessMeter
# import torchvision
# import cv2
# # config
# from configs.config import Go2Config
# from global_config import ROOT_DIR

# class MultiRobotGo2Env(BaseEnv):
#     """
#     Multi-Robot Go2 Environment for 2 robots connected via payload
    
#     Key differences from single-robot Go2Env:
#     - Handles 2 robots per environment (from URDF with payload)
#     - Per-robot state extraction and observation computation
#     - Separate actions for each robot
#     - Correct DOF/body indexing based on actual URDF structure
#     """
    
#     def __init__(self, cfg: Go2Config, sim_params, physics_engine, sim_device, headless):
#         self.cfg = cfg
#         self.sim_params = sim_params
#         self.height_samples = None
#         self.debug_viz = False
#         self.init_done = False
        
#         # Multi-robot specific configuration
#         self.num_robots_per_env = 2
        
#         # CRITICAL: DOF indices based on actual URDF structure
#         # Total 30 DOFs: [0-2] payload_r0, [3-14] robot0, [15-17] payload_r1, [18-29] robot1
#         self.robot_dof_indices = {
#             0: (3, 15),   # Robot 0: DOFs 3-14 (12 DOFs)
#             1: (18, 30)   # Robot 1: DOFs 18-29 (12 DOFs)
#         }
        
#         self.payload_dof_indices = {
#             0: (0, 3),    # Robot 0's payload connection: DOFs 0-2
#             1: (15, 18)   # Robot 1's payload connection: DOFs 15-17
#         }
        
#         # Base body indices from URDF structure
#         # Total 65 bodies: [0-3] payload_r0, [4-32] robot0, [33-35] payload_r1, [36-64] robot1
#         self.robot_base_indices = {
#             0: 4,   # 'base' is at rigid body index 4
#             1: 36   # 'base_r1' is at rigid body index 36
#         }
        
#         # Foot body names for finding indices
#         self.foot_names = {
#             0: ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'],
#             1: ['FL_foot_r1', 'FR_foot_r1', 'RL_foot_r1', 'RR_foot_r1']
#         }
#         self.success_threshold = 0.2
        
#         self._parse_cfg(self.cfg)
        
#         # Call parent class initialization (creates sim, terrain, envs)
#         super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)
        
#         # Resize transform for depth images
#         self.resize_transform = torchvision.transforms.Resize(
#             (self.cfg.depth.resized[1], self.cfg.depth.resized[0]),
#             interpolation=torchvision.transforms.InterpolationMode.BICUBIC)
        
#         if not self.headless:
#             self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        
#         self._init_buffers()
#         self._prepare_reward_function()
#         self._prepare_cost_function()
#         self._prepare_high_reward_function()
#         self.init_done = True
#         self.global_counter = 0

#     def _parse_cfg(self, cfg):
#         """Parse configuration for multi-robot setup"""
#         self.dt = self.cfg.control.decimation * self.sim_params.dt
#         self.obs_scales = self.cfg.normalization.obs_scales
#         self.reward_scales = class_to_dict(self.cfg.rewards.scales)
#         self.highrew_scales = class_to_dict(self.cfg.highrew.scales)
#         self.cost_scales = class_to_dict(self.cfg.costs.scales)
#         self.cost_d_values = class_to_dict(self.cfg.costs.d_values)
#         self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        
#         if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
#             self.cfg.terrain.curriculum = False
        
#         self.max_episode_length_s = self.cfg.env.episode_length_s
#         self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
#         self.cfg.domain_rand.push_interval = np.ceil(
#             self.cfg.domain_rand.push_interval_s / self.dt)

#     def _create_envs(self):
#         """Creates environments with multi-robot URDF"""
        
#         # Load multi-robot URDF asset
#         asset_path = self.cfg.asset.file.format(ROOT_DIR=ROOT_DIR)
#         asset_root = os.path.dirname(asset_path)
#         asset_file = os.path.basename(asset_path)
        
#         asset_options = gymapi.AssetOptions()
#         asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
#         asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints  ## This was making the issue with base not being found
#         ### collapse_fixed_joints , when set to true merges the bodies connected by fixed joints as one bodies

#         asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
#         asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
#         asset_options.fix_base_link = self.cfg.asset.fix_base_link
#         asset_options.density = self.cfg.asset.density
#         asset_options.angular_damping = self.cfg.asset.angular_damping
#         asset_options.linear_damping = self.cfg.asset.linear_damping
#         asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
#         asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
#         asset_options.armature = self.cfg.asset.armature
#         asset_options.thickness = self.cfg.asset.thickness
#         asset_options.disable_gravity = self.cfg.asset.disable_gravity

#         robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)

#         # Get asset metadata
#         self.num_dof = self.gym.get_asset_dof_count(robot_asset)
#         self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
#         dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
#         self.dof_props_asset = dof_props_asset
#         rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)
#         self.rigid_shape_props_asset = rigid_shape_props_asset
        
#         # Get names
#         body_names = self.gym.get_asset_rigid_body_names(robot_asset)
#         self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        
#         print(f"\nMulti-robot asset loaded:")
#         print(f"  Total DOFs: {self.num_dof}")
#         print(f"  DOF names: {self.dof_names}")
#         print(f"  Total rigid bodies: {self.num_bodies}")
#         print(f"  Total rigid bodies: {len(body_names)}")
#         print(f"  Rigid body names: {body_names}")
        
#         self.num_dofs = len(self.dof_names)
#         self.num_bodies = len(body_names)
#         # Attach force sensors to all feet (both robots)
#         for robot_id in range(self.num_robots_per_env):
#             for foot_name in self.foot_names[robot_id]:
#                 try:
#                     feet_idx = self.gym.find_asset_rigid_body_index(robot_asset, foot_name)
#                     sensor_pose = gymapi.Transform(gymapi.Vec3(0.0, 0.0, 0.0))
#                     self.gym.create_asset_force_sensor(robot_asset, feet_idx, sensor_pose)
#                     print(f"  Attached force sensor to {foot_name} (index {feet_idx})")
#                 except:
#                     print(f"  WARNING: Could not find {foot_name}")
        
#         # Find penalized and termination contact bodies
#         penalized_contact_names = []
#         for name in self.cfg.asset.penalize_contacts_on:
#             penalized_contact_names.extend([s for s in body_names if name in s])
        
#         termination_contact_names = []
#         for name in self.cfg.asset.terminate_after_contacts_on:
#             termination_contact_names.extend([s for s in body_names if name in s])
        
#         # Initial pose
#         base_init_state_list = (self.cfg.init_state.pos + self.cfg.init_state.rot + 
#                                self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel)
#         self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
#         start_pose = gymapi.Transform()
#         start_pose.p = gymapi.Vec3(*self.base_init_state[:3])
        
#         # Get environment origins
#         self._get_env_origins()
        
#         env_lower = gymapi.Vec3(0., 0., 0.)
#         env_upper = gymapi.Vec3(0., 0., 0.)
        
#         # Storage
#         self.actor_handles = []
#         self.envs = []
#         self.cam_handles = []
#         self.cam_tensors = []
#         self.mass_params_tensor = torch.zeros(self.num_envs, 4, dtype=torch.float, 
#                                              device=self.device, requires_grad=False)
        
#         print("\nCreating environments...")
        
#         for i in range(self.num_envs):
#             env_handle = self.gym.create_env(self.sim, env_lower, env_upper, 
#                                             int(np.sqrt(self.num_envs)))
            
#             pos = self.env_origins[i].clone()
#             pos[:2] += torch_rand_float(-1., 1., (2, 1), device=self.device).squeeze(1)
#             pos[2] = self.cfg.init_state.pos[2]
#             start_pose.p = gymapi.Vec3(*pos)
            
#             # Process properties
#             rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
#             self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            
#             # Create actor (contains payload + 2 robots)
#             actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose,
#                                                  f"multi_robot_{i}", i,
#                                                  self.cfg.asset.self_collisions, 0)
            
#             dof_props = self._process_dof_props(dof_props_asset, i)
#             self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            
#             body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
#             body_props, mass_params = self._process_rigid_body_props(body_props, i)
#             self.mass_params_tensor[i, :] = torch.from_numpy(mass_params).to(self.device).to(torch.float)
#             self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, 
#                                                      recomputeInertia=True)
            
#             self.envs.append(env_handle)
#             self.actor_handles.append(actor_handle)
#             self.attach_camera(i, env_handle, actor_handle)
        
#         # Find foot indices for each robot
#         print("\nFinding foot body indices...")
#         self.feet_indices_per_robot = {}
        
#         for robot_id in range(self.num_robots_per_env):
#             feet_indices = []
#             for foot_name in self.foot_names[robot_id]:
#                 try:
#                     foot_idx = self.gym.find_actor_rigid_body_handle(
#                         self.envs[0], self.actor_handles[0], foot_name)
#                     feet_indices.append(foot_idx)
#                     print(f"  Robot {robot_id} - {foot_name}: index {foot_idx}")
#                 except:
#                     raise ValueError(f"Could not find foot: {foot_name}")
            
#             if len(feet_indices) != 4:
#                 raise ValueError(f"Robot {robot_id}: Found {len(feet_indices)} feet, expected 4")
            
#             self.feet_indices_per_robot[robot_id] = torch.tensor(
#                 feet_indices, dtype=torch.long, device=self.device)
        
#         # Store penalized and termination contact indices
#         self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), 
#                                                      dtype=torch.long, device=self.device)
#         for i, name in enumerate(penalized_contact_names):
#             self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
#                 self.envs[0], self.actor_handles[0], name)
        
#         self.termination_contact_indices = torch.zeros(len(termination_contact_names),
#                                                        dtype=torch.long, device=self.device)
#         for i, name in enumerate(termination_contact_names):
#             self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
#                 self.envs[0], self.actor_handles[0], name)
        
#         # Friction and restitution tensors
#         if self.cfg.domain_rand.randomize_friction:
#             self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).to(torch.float).squeeze(-1)
#         else:
#             friction_coeffs_tensor = torch.ones(self.num_envs, 1) * rigid_shape_props_asset[0].friction
#             self.friction_coeffs_tensor = friction_coeffs_tensor.to(self.device).to(torch.float)
        
#         if self.cfg.domain_rand.randomize_restitution:
#             self.restitution_coeffs_tensor = self.restitution_coeffs.to(self.device).to(torch.float).squeeze(-1)
#         else:
#             restitution_coeffs_tensor = torch.ones(self.num_envs, 1) * rigid_shape_props_asset[0].restitution
#             self.restitution_coeffs_tensor = restitution_coeffs_tensor.to(self.device).to(torch.float)
        
#         # Randomize lag
#         if self.cfg.domain_rand.randomize_lag_timesteps:
#             self.num_envs_indexes = list(range(0, self.num_envs))
#             self.randomized_lag = [random.randint(0, self.cfg.domain_rand.lag_timesteps - 1) 
#                                   for i in range(self.num_envs)]
#             self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1, 1) / (
#                 self.cfg.domain_rand.lag_timesteps - 1)
#             self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
#             self.randomized_lag_tensor.requires_grad_ = False
#         else:
#             self.num_envs_indexes = list(range(0, self.num_envs))
#             self.randomized_lag = [self.cfg.domain_rand.lag_timesteps - 1 for i in range(self.num_envs)]
#             self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1, 1) / (
#                 self.cfg.domain_rand.lag_timesteps - 1)
#             self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
#             self.randomized_lag_tensor.requires_grad_ = False
        
#         print(f"\nEnvironment creation complete. Total envs: {self.num_envs}")

#     def _process_rigid_shape_props(self, props, env_id):
#         """Process rigid shape properties with domain randomization"""
#         if self.cfg.domain_rand.randomize_friction:
#             if env_id == 0:
#                 friction_range = self.cfg.domain_rand.friction_range
#                 num_buckets = 64
#                 bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
#                 friction_buckets = torch_rand_float(friction_range[0], friction_range[1], 
#                                                   (num_buckets, 1), device='cpu')
#                 self.friction_coeffs = friction_buckets[bucket_ids]
            
#             for s in range(len(props)):
#                 props[s].friction = self.friction_coeffs[env_id]
        
#         if self.cfg.domain_rand.randomize_restitution:
#             if env_id == 0:
#                 restitution_range = self.cfg.domain_rand.restitution_range
#                 num_buckets = 64
#                 bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
#                 restitution_buckets = torch_rand_float(restitution_range[0], restitution_range[1], 
#                                                      (num_buckets, 1), device='cpu')
#                 self.restitution_coeffs = restitution_buckets[bucket_ids]
            
#             for s in range(len(props)):
#                 props[s].restitution = self.restitution_coeffs[env_id]
        
#         return props

#     def _process_rigid_body_props(self, props, env_id):
#         """Process rigid body properties with domain randomization"""
#         rand_mass = np.zeros((1, ))
#         rand_com = np.zeros(3)
        
#         if self.cfg.domain_rand.randomize_base_mass:
#             rng_mass = self.cfg.domain_rand.added_mass_range
#             rand_mass = np.random.uniform(rng_mass[0], rng_mass[1], size=(1, ))
#             props[0].mass += rand_mass
        
#         if self.cfg.domain_rand.randomize_base_com:
#             rng_com = self.cfg.domain_rand.added_com_range
#             rand_com = np.random.uniform(rng_com[0], rng_com[1], size=(3, ))
#             props[0].com += gymapi.Vec3(*rand_com)
        
#         mass_params = np.concatenate([rand_mass, rand_com])
#         return props, mass_params

#     def _process_dof_props(self, props, env_id):
#         """Process DOF properties"""
#         if env_id == 0:
#             self.dof_pos_limits = torch.zeros(12, 2, dtype=torch.float, device=self.device)
#             self.dof_vel_limits = torch.zeros(12, dtype=torch.float, device=self.device)
#             self.torque_limits = torch.zeros(12, dtype=torch.float, device=self.device)
            
#             # Extract limits for robot 0's DOFs (indices 3-14)
#             for i in range(12):
#                 dof_idx = i + 3
#                 self.dof_pos_limits[i, 0] = props["lower"][dof_idx].item()
#                 self.dof_pos_limits[i, 1] = props["upper"][dof_idx].item()
#                 self.dof_vel_limits[i] = props["velocity"][dof_idx].item()
#                 self.torque_limits[i] = props["effort"][dof_idx].item()
                
#                 # Soft limits
#                 m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
#                 r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
#                 self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
#                 self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        
#         return props

#     def _get_env_origins(self):
#         """Sets environment origins for multi-robot setup"""
#         if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
#             self.custom_origins = True
#             self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            
#             max_init_level = self.cfg.terrain.max_init_terrain_level
#             if not self.cfg.terrain.curriculum: 
#                 max_init_level = self.cfg.terrain.num_rows - 1
            
#             self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device)
#             self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), 
#                                          (self.num_envs/self.cfg.terrain.num_cols), 
#                                          rounding_mode='floor').to(torch.long)
#             self.max_terrain_level = self.cfg.terrain.num_rows
#             self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
#             self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
#         else:
#             self.custom_origins = False
#             self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
#             num_cols = np.floor(np.sqrt(self.num_envs))
#             num_rows = np.ceil(self.num_envs / num_cols)
#             xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
#             spacing = self.cfg.env.env_spacing
#             self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
#             self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
#             self.env_origins[:, 2] = 0.

#     # ================ INIT BUFFERS - COMPLETE ================
#     def _init_buffers(self):
#         """Initialize buffers for multi-robot simulation"""
#         # Get Isaac Gym tensors
#         actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
#         dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
#         net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
#         force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
#         rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        
#         # Refresh
#         self.gym.refresh_dof_state_tensor(self.sim)
#         self.gym.refresh_actor_root_state_tensor(self.sim)
#         self.gym.refresh_net_contact_force_tensor(self.sim)
#         self.gym.refresh_rigid_body_state_tensor(self.sim)
#         self.gym.refresh_force_sensor_tensor(self.sim)
        
#         # Wrap in PyTorch tensors
#         self.root_states = gymtorch.wrap_tensor(actor_root_state)
#         self.root_quat = self.root_states[:, 3:7]
        
#         self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
#         self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state_tensor).view(
#             self.num_envs, -1, 13)
#         self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(
#             self.num_envs, -1, 3)  ## Shape [num_envs, num_bodies, 3]
        
#         # Force sensors: 4 feet * 2 robots = 8 sensors
#         self.force_sensor_tensor = gymtorch.wrap_tensor(force_sensor_tensor).view(
#             self.num_envs, 8, 6)
        
#         # Full DOF states (30 DOFs per environment)
#         self.dof_pos = self.dof_state.view(self.num_envs, -1, 2)[..., 0]
#         self.dof_vel = self.dof_state.view(self.num_envs, -1, 2)[..., 1]
        
#         print(f"\nInitializing buffers...")
#         print(f"  DOF shape: {self.dof_state.shape}")
#         print(f"  DOF pos shape: {self.dof_pos.shape}")
#         print(f"  Rigid body states shape: {self.rigid_body_states.shape}")

#         # Target Position
#         self.target_range = self.cfg.targetpos.range
#         self.command_target_world = torch.zeros(self.num_envs, 3, device=self.device)
#         self.command_target_world[:, 0:2] = self.root_states[:, 0:2]
#         target_offsets = torch_rand_float(-self.target_range, self.target_range, (self.command_target_world.shape[0], 2), device=self.device)  # (N, 2)
#         self.command_target_world[:, 0:2] += target_offsets
#         print(f'Initial command target (world): {self.command_target_world}')
#         print(f'Initial root position: {self.root_states[:, 0:3]}')

#         relative_vector = self.command_target_world.clone()
#         relative_vector[:, :2] -= self.root_states[:, 0:2]
#         self.target_pos_root = quat_rotate_inverse(
#                 self.root_quat, relative_vector) #Apply quaternion

#         ## Something for distance tracking (like in terms of payload positions to the goal positions)
#         self.last_payload_dist_nav = torch.zeros(self.num_envs, device=self.device)
#         self.last_payload_dist_eff = torch.zeros(self.num_envs, device=self.device)

#         self.distance_initialized = False ## To indicate in the rewards computation that distance needs to be initialized first before compiting the rewwards
        
#         # ================ PER-ROBOT STATE BUFFERS ================
#         self.robot_base_states = {}
#         self.robot_base_quat = {}
#         self.robot_base_pos = {}
#         self.robot_base_lin_vel = {}
#         self.robot_base_ang_vel = {}
#         self.robot_projected_gravity = {}
        
#         self.robot_dof_pos = {}
#         self.robot_dof_vel = {}
#         self.robot_torques = {}
#         self.robot_last_dof_vel = {}
#         self.robot_last_torques = {}
        
#         self.robot_feet_pos = {}
#         self.robot_feet_vel = {}
#         self.robot_contact_filt = {}
#         self.robot_last_contacts = {}
#         self.robot_feet_air_time = {}
        
#         self.robot_actions = {}
#         self.robot_last_actions = {}
#         self.robot_commands = {}

#         self.robot_carrier_pos = {}
#         self.robot_partner_pos = {}

#         ## For target pos in robot frame
#         self.target_pos_robot = {}
#         for robot_id in range(self.num_robots_per_env):
#             self.target_pos_robot[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
#             self.robot_partner_pos[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
        
#         # Domain randomization buffers (per robot)
#         self.robot_motor_strength = {}
#         self.robot_kp_factor = {}
#         self.robot_kd_factor = {}
#         self.robot_lag_buffer = {}
        
#         for robot_id in range(self.num_robots_per_env):
#             # Extract base states using correct body index
#             base_idx = self.robot_base_indices[robot_id]
#             self.robot_base_states[robot_id] = self.rigid_body_states[:, base_idx, :]
#             self.robot_base_pos[robot_id] = self.robot_base_states[robot_id][:, :3]
#             print(f'robot_carrier_pos:{self.rigid_body_states[:, 0, :][:, :3]}')
#             print(f'from the root: {self.root_states[:, 0:3]}')
#             self.robot_base_quat[robot_id] = self.robot_base_states[robot_id][:, 3:7]
            
#             # Initialize velocity tensors
#             self.robot_base_lin_vel[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
#             self.robot_base_ang_vel[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
#             self.robot_projected_gravity[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)

#             # Initialize vectors for high level observation
#             self.robot_carrier_pos[robot_id] = quat_rotate_inverse(
#                 self.robot_base_quat[robot_id], self.root_states[:, 0:3] - self.robot_base_pos[robot_id])
            
#             # Extract DOF states using CORRECT indices
#             dof_start, dof_end = self.robot_dof_indices[robot_id]
#             self.robot_dof_pos[robot_id] = self.dof_pos[:, dof_start:dof_end]
#             self.robot_dof_vel[robot_id] = self.dof_vel[:, dof_start:dof_end]
            
#             print(f"\n  Robot {robot_id}:")
#             print(f"    Base body index: {base_idx}")
#             print(f"    DOF slice: [{dof_start}:{dof_end}]")
#             print(f"    DOF pos shape: {self.robot_dof_pos[robot_id].shape}")
            
#             # Feet states (will be updated in post_physics_step)
#             feet_indices = self.feet_indices_per_robot[robot_id]
#             self.robot_feet_pos[robot_id] = self.rigid_body_states[:, feet_indices, 0:3]
#             self.robot_feet_vel[robot_id] = self.rigid_body_states[:, feet_indices, 7:10]
            
#             # Contact tracking
#             self.robot_contact_filt[robot_id] = torch.zeros(self.num_envs, 4, 
#                                                            dtype=torch.bool, device=self.device)
#             self.robot_last_contacts[robot_id] = torch.zeros(self.num_envs, 4,
#                                                             dtype=torch.bool, device=self.device)
#             self.robot_feet_air_time[robot_id] = torch.zeros(self.num_envs, 4,
#                                                              dtype=torch.float, device=self.device)
            
#             # Action buffers
#             self.robot_actions[robot_id] = torch.zeros(self.num_envs, 12,
#                                                        dtype=torch.float, device=self.device)
#             self.robot_last_actions[robot_id] = torch.zeros_like(self.robot_actions[robot_id])
#             self.robot_torques[robot_id] = torch.zeros_like(self.robot_actions[robot_id])
#             self.robot_last_torques[robot_id] = torch.zeros_like(self.robot_actions[robot_id])
#             self.robot_last_dof_vel[robot_id] = torch.zeros_like(self.robot_dof_vel[robot_id])
            
#             # Commands: [vx, vy, wz, heading]
#             self.robot_commands[robot_id] = torch.zeros(self.num_envs, 4, device=self.device)
            
#             # Domain randomization
#             str_rng = self.cfg.domain_rand.motor_strength_range
#             kp_str_rng = self.cfg.domain_rand.kp_range
#             kd_str_rng = self.cfg.domain_rand.kd_range
            
#             self.robot_motor_strength[robot_id] = ((str_rng[1] - str_rng[0]) * 
#                 torch.rand(self.num_envs, 12, dtype=torch.float, device=self.device) + str_rng[0])
#             self.robot_kp_factor[robot_id] = ((kp_str_rng[1] - kp_str_rng[0]) * 
#                 torch.rand(self.num_envs, 12, dtype=torch.float, device=self.device) + kp_str_rng[0])
#             self.robot_kd_factor[robot_id] = ((kd_str_rng[1] - kd_str_rng[0]) * 
#                 torch.rand(self.num_envs, 12, dtype=torch.float, device=self.device) + kd_str_rng[0])
            
#             # Lag buffer:  This is used to store previous actions for simulating lag
#             self.robot_lag_buffer[robot_id] = torch.zeros(
#                 self.num_envs, self.cfg.domain_rand.lag_timesteps, 12,
#                 device=self.device, requires_grad=False)
        
#         # Observation buffers (per robot)
#         self.robot_low_obs_buf = {}
#         self.robot_low_obs_history_buf = {}
        
#         self.robot_low_action_history_buf = {}
#         self.robot_contact_buf = {}

#         self.robot_high_obs_buf = {}
#         self.robot_high_obs_history_buf = {}
#         self.robot_high_action_history_buf = {}
        
#         # obs_size should replace 45???
#         for robot_id in range(self.num_robots_per_env):
#             obs_size = self.cfg.env.n_proprio  ## set to 45
#             high_obs_size = 29 # 3D vectors pointed to the target and carrier
#             self.robot_low_obs_buf[robot_id] = torch.zeros(self.num_envs, 45, device=self.device)
#             self.robot_high_obs_buf[robot_id] = torch.zeros(self.num_envs, self.num_highobs, device=self.device)
            
#             if self.cfg.env.history_encoding:
#                 self.robot_low_obs_history_buf[robot_id] = torch.zeros(
#                     self.num_envs, self.cfg.env.history_len, 45,
#                     device=self.device)
                
#                 self.robot_high_obs_history_buf[robot_id] = torch.zeros(
#                     self.num_envs, self.cfg.env.history_len, self.num_highobs,
#                     device=self.device)
                
            
#             self.robot_low_action_history_buf[robot_id] = torch.zeros(
#                 self.num_envs, self.cfg.env.history_len, 12, device=self.device)
            
#             self.robot_high_action_history_buf[robot_id] = torch.zeros(
#                 self.num_envs, self.cfg.env.history_len, 3, device=self.device)
            
#             self.robot_contact_buf[robot_id] = torch.zeros(
#                 self.num_envs, self.cfg.env.contact_buf_len, 4, device=self.device)

#         #initialize robots rewards and costs buffer dict like obs
#         self.robot_rew_buf = {}
#         self.robot_cost_buf = {}
        
#         # Common buffers
#         self.common_step_counter = 0
#         self.extras = {}
#         self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), 
#                                     device=self.device).repeat((self.num_envs, 1))
#         self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        
#         # Torques (flat for all DOFs)
#         self.torques = torch.zeros(self.num_envs, 30, dtype=torch.float, 
#                                    device=self.device, requires_grad=False)
        
#         # PD gains (for 12 DOFs per robot)
#         self.p_gains = torch.zeros(12, dtype=torch.float, device=self.device)
#         self.d_gains = torch.zeros(12, dtype=torch.float, device=self.device)
        
#         # Default joint positions (12 per robot)
#         self.default_dof_pos = torch.zeros(12, dtype=torch.float, device=self.device)
#         self.default_start_pos = torch.zeros(12, dtype=torch.float, device=self.device)
        
#         # Set PD gains and default positions from config
#         robot0_dof_names = [
#             'FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint',
#             'FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint',
#             'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint',
#             'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint'
#         ]
        
#         for i, joint_name in enumerate(robot0_dof_names):
#             if joint_name in self.cfg.init_state.default_joint_angles:
#                 self.default_dof_pos[i] = self.cfg.init_state.default_joint_angles[joint_name]
#             if joint_name in self.cfg.init_state.start_joint_angles:
#                 self.default_start_pos[i] = self.cfg.init_state.start_joint_angles[joint_name]
            
#             found = False
#             for dof_name in self.cfg.control.stiffness.keys():
#                 if dof_name in joint_name:
#                     self.p_gains[i] = self.cfg.control.stiffness[dof_name]
#                     self.d_gains[i] = self.cfg.control.damping[dof_name]
#                     found = True
            
#             if not found:
#                 self.p_gains[i] = 0.
#                 self.d_gains[i] = 0.
        
#         self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
#         self.default_start_pos = self.default_start_pos.unsqueeze(0)
        
#         # Torque and DOF limits (from URDF)
#         self.dof_pos_limits = torch.zeros(12, 2, dtype=torch.float, device=self.device)
#         self.dof_vel_limits = torch.zeros(12, dtype=torch.float, device=self.device)
#         self.torque_limits = torch.zeros(12, dtype=torch.float, device=self.device)
        
#         # Extract limits from robot 0's DOFs (indices 3-14)
#         for i in range(12):
#             dof_idx = i + 3  # Robot 0 DOFs start at index 3
#             self.dof_pos_limits[i, 0] = self.dof_props_asset["lower"][dof_idx].item()
#             self.dof_pos_limits[i, 1] = self.dof_props_asset["upper"][dof_idx].item()
#             self.dof_vel_limits[i] = self.dof_props_asset["velocity"][dof_idx].item()
#             self.torque_limits[i] = self.dof_props_asset["effort"][dof_idx].item()

#             # Soft limits
#             m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
#             r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
#             self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
#             self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        
#         # Depth camera buffer
#         if self.cfg.depth.use_camera:
#             self.depth_buffer = torch.zeros(
#                 self.num_envs, self.cfg.depth.buffer_len,
#                 self.cfg.depth.resized[1], self.cfg.depth.resized[0]).to(self.device)
        
#         # Disturbance
#         self.disturbance = torch.zeros(self.num_envs, self.num_bodies, 3,
#                                       dtype=torch.float, device=self.device)
        
#         ## Stability Timer
#         self.stability_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

#         # Height points
#         if self.cfg.terrain.measure_heights:
#             self.height_points = self._init_height_points()
#         self.base_height_points = self._init_base_height_points()
        
#         self.measured_heights = 0
#         self.feet_heights = 0
        
#         # Commands scale
#         self.commands_scale = torch.tensor(
#             [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
#             device=self.device, requires_grad=False)
        
#         # Phase tracking (for gait rewards)
#         self.robot_phase = {}
#         self.robot_phase_time = {}
#         for robot_id in range(self.num_robots_per_env):
#             self.robot_phase[robot_id] = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
#             self.robot_phase_time[robot_id] = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
        
#         self.frequency = 2.0
#         self.trot_gait = torch.zeros(1, 4, dtype=torch.float, device=self.device)
#         self.trot_gait[:, 0] = torch.pi
#         self.trot_gait[:, -1] = torch.pi

#         self.success_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) #Success Boolean Tensor buf
#         # self.success_count_buf = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device) #Success Count Tensor buf
#         self.success_counter = SuccessMeter(n_envs=self.num_envs, window=100, device=self.device)
        
#         print("\nBuffer initialization complete!")



#     def _init_height_points(self):
#         """Initialize height points for terrain sampling"""
#         y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
#         x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
#         grid_x, grid_y = torch.meshgrid(x, y)
        
#         self.num_height_points = grid_x.numel()
#         points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
#         points[:, :, 0] = grid_x.flatten()
#         points[:, :, 1] = grid_y.flatten()
#         return points

#     def _init_base_height_points(self):
#         """Initialize base height points"""
#         y = torch.tensor([-0.2, -0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15, 0.2], device=self.device, requires_grad=False)
#         x = torch.tensor([-0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15], device=self.device, requires_grad=False)
#         grid_x, grid_y = torch.meshgrid(x, y)

#         self.num_base_height_points = grid_x.numel()
#         points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
#         points[:, :, 0] = grid_x.flatten()
#         points[:, :, 1] = grid_y.flatten()
#         return points

#     # ================ CORE SIMULATION FUNCTIONS ================
#     def step(self, actions_dict: dict):
#         """Step the environment with actions for each robot"""
        
#         # Update action history and store actions
#         for robot_id in range(self.num_robots_per_env):
#             if robot_id in actions_dict:
#                 actions = actions_dict[robot_id].to(self.device)
                
#                 # Update action history
#                 self.robot_low_action_history_buf[robot_id] = torch.cat([
#                     self.robot_low_action_history_buf[robot_id][:, 1:].clone(),
#                     actions[:, None, :].clone()
#                 ], dim=1)
                
#                 # Reindex and clip
#                 actions = self.reindex(actions)
#                 clip_actions = self.cfg.normalization.clip_actions
#                 self.robot_actions[robot_id] = torch.clip(actions, -clip_actions, clip_actions)
                
#                 # Update high action history
#                 high_actions = self.robot_commands[robot_id][:, :3].clone()  # [num_envs, 3] — vx, vy, wz only

#                 self.robot_high_action_history_buf[robot_id] = torch.roll(
#                     self.robot_high_action_history_buf[robot_id], shifts=-1, dims=1
#                 )
#                 self.robot_high_action_history_buf[robot_id][:, -1, :] = high_actions
                
#         self.global_counter += 1
#         self.render()
        
#         # Physics sub-steps
#         for _ in range(self.cfg.control.decimation):
#             # Compute torques for each robot
#             robot_torques = {}
#             for robot_id in range(self.num_robots_per_env):
#                 robot_torques[robot_id] = self._compute_torques_for_robot(robot_id)
            
#             # Assemble full torque tensor (30 DOFs)
#             all_torques = torch.zeros(self.num_envs, 30, device=self.device)
            
#             # Robot 0 torques at DOF indices 3-14
#             dof_start_0, dof_end_0 = self.robot_dof_indices[0]
#             all_torques[:, dof_start_0:dof_end_0] = robot_torques[0]
            
#             # Robot 1 torques at DOF indices 18-29
#             dof_start_1, dof_end_1 = self.robot_dof_indices[1]
#             all_torques[:, dof_start_1:dof_end_1] = robot_torques[1]
            
#             # Payload joints remain zero (passive)
            
#             # Apply to simulation
#             self.gym.set_dof_actuation_force_tensor(
#                 self.sim, gymtorch.unwrap_tensor(all_torques))
#             self.gym.simulate(self.sim)
#             self.gym.fetch_results(self.sim, True)
#             self.gym.refresh_dof_state_tensor(self.sim)
        
#         # Post-physics
#         self.post_physics_step()
        
#         # Clip observations
#         clip_obs = self.cfg.normalization.clip_observations
#         for robot_id in range(self.num_robots_per_env):
#             self.robot_low_obs_buf[robot_id] = torch.clip(
#                 self.robot_low_obs_buf[robot_id], -clip_obs, clip_obs)
#             self.robot_high_obs_buf[robot_id] = torch.clip(
#                 self.robot_high_obs_buf[robot_id], -clip_obs, clip_obs)
        
#         # Update depth buffer if enabled
#         if self.cfg.depth.use_camera and self.global_counter % self.cfg.depth.update_interval == 0:
#             self.extras["depth"] = self.depth_buffer[:, -2]
#         else:
#             self.extras["depth"] = None
        
#         # Return observations as dictionary
        
#         ## Rolling the observation history buffer, keeping the new in the oldest slot
#         """
#         for robot_id in range(self.num_robots_per_env):
#             self.robot_low_obs_history_buf[robot_id] = torch.cat([
#                 self.robot_low_obs_history_buf[robot_id][:, 1:].clone(),
#                 self.robot_low_obs_buf[robot_id][:, None, :].clone()
#             ], dim=1)   
#         """
#         """
#         obs_dict = {robot_id: self.robot_low_obs_buf[robot_id] 
#                    for robot_id in range(self.num_robots_per_env)}
#         """
        
#         return self.robot_low_obs_buf, None, self.rew_buf, self.cost_buf, self.reset_buf, self.extras, self.robot_high_obs_buf, self.highrew_buf
        

#     def _compute_torques_for_robot(self, robot_id: int) -> torch.Tensor:
#         """Compute PD control torques for a specific robot"""
#         actions = self.robot_actions[robot_id]
        
#         # Low-pass filter if enabled
#         if self.cfg.control.use_filter:
#             actions = self._low_pass_action_filter(actions, robot_id)
        
#         # Scale actions
#         actions_scaled = actions * self.cfg.control.action_scale
#         actions_scaled[:, [0, 3, 6, 9]] *= self.cfg.control.hip_scale_reduction
        
#         # Apply lag if enabled
#         ## Caution:if this is implemented then rewards and obs need to be adjusted accordingly
#         if self.cfg.domain_rand.randomize_lag_timesteps:
#             self.robot_lag_buffer[robot_id] = torch.cat([
#                 self.robot_lag_buffer[robot_id][:, 1:, :].clone(),
#                 actions_scaled.unsqueeze(1).clone()
#             ], dim=1)
#             joint_pos_target = self.robot_lag_buffer[robot_id][
#                 self.num_envs_indexes, self.randomized_lag, :] + self.default_dof_pos
#         else:
#             joint_pos_target = actions_scaled + self.default_dof_pos
        
#         # PD control
#         control_type = self.cfg.control.control_type
#         if control_type == "P":
#             if not self.cfg.domain_rand.randomize_kpkd:
#                 torques = (self.p_gains * (joint_pos_target - self.robot_dof_pos[robot_id]) - 
#                           self.d_gains * self.robot_dof_vel[robot_id])
#             else:
#                 torques = (self.robot_kp_factor[robot_id] * self.p_gains * 
#                           (joint_pos_target - self.robot_dof_pos[robot_id]) - 
#                           self.robot_kd_factor[robot_id] * self.d_gains * 
#                           self.robot_dof_vel[robot_id])
#         elif control_type == "V":
#             torques = (self.p_gains * (actions_scaled - self.robot_dof_vel[robot_id]) - 
#                       self.d_gains * (self.robot_dof_vel[robot_id] - 
#                                      self.robot_last_dof_vel[robot_id]) / self.sim_params.dt)
#         elif control_type == "T":
#             torques = actions_scaled
#         else:
#             raise NameError(f"Unknown controller type: {control_type}")
        
#         # Apply motor strength randomization
#         torques = torques * self.robot_motor_strength[robot_id]
        
#         # Store for next step
#         self.robot_torques[robot_id] = torques.clone()
        
#         return torch.clip(torques, -self.torque_limits, self.torque_limits)

#     def _low_pass_action_filter(self, actions, robot_id):
#         """Low-pass filter for actions"""
#         return self.robot_last_actions[robot_id] * 0.2 + actions * 0.8

#     def post_physics_step(self):
#         """Main post-physics step function"""
        
#         # Refresh tensors
#         self.gym.refresh_actor_root_state_tensor(self.sim)
#         self.gym.refresh_net_contact_force_tensor(self.sim)
#         self.gym.refresh_rigid_body_state_tensor(self.sim)
#         self.gym.refresh_force_sensor_tensor(self.sim)
        
#         # Update episode counters
#         self.episode_length_buf += 1
#         self.common_step_counter += 1

#         # Update target position
#         self.target_pos_root = quat_rotate_inverse(
#                 self.root_quat, self.command_target_world - self.root_states[:, 0:3])
        
#         # Update per-robot states
#         self._post_physics_step_callback()

#         # Check success
#         self.check_success()
        
#         # Check termination and compute rewards
#         self.check_termination()
#         self.compute_reward()
#         self.compute_cost()
#         self.compute_high_reward()   ## Just seperated high level reward computation
        
#         #TODO: use success_buf in check_termination and reset success_buf to zeros tensor in reset_idx
#         # Reset environments
#         env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
#         self.reset_idx(env_ids)
        
#         # Update depth buffer
#         self.update_depth_buffer()
        
#         # Compute observations
#         self.compute_observations()
        
#         # Update last values
#         for robot_id in range(self.num_robots_per_env):
#             self.robot_last_actions[robot_id][:] = self.robot_actions[robot_id][:]
#             self.robot_last_dof_vel[robot_id][:] = self.robot_dof_vel[robot_id][:]
#             self.robot_last_torques[robot_id][:] = self.robot_torques[robot_id][:]
        
#         # Debug visualization
#         if self.viewer and self.enable_viewer_sync and self.debug_viz:
#             self._draw_debug_vis()

#     def _post_physics_step_callback(self):
#         """Update per-robot states after physics step"""
        
#         for robot_id in range(self.num_robots_per_env):
#             # Get base body state
#             base_idx = self.robot_base_indices[robot_id]
#             base_state = self.rigid_body_states[:, base_idx, :]
            
#             # Update base quaternion and position
#             self.robot_base_quat[robot_id] = base_state[:, 3:7]
#             self.robot_base_pos[robot_id] = base_state[:, :3]
            
#             # Get world-frame velocities for each robots based on the state of base body
#             base_lin_vel_world = base_state[:, 7:10]
#             base_ang_vel_world = base_state[:, 10:13]
            
#             # Transform to base frame
#             self.robot_base_lin_vel[robot_id] = quat_rotate_inverse(
#                 self.robot_base_quat[robot_id], base_lin_vel_world)
#             self.robot_base_ang_vel[robot_id] = quat_rotate_inverse(
#                 self.robot_base_quat[robot_id], base_ang_vel_world)
#             self.robot_projected_gravity[robot_id] = quat_rotate_inverse(
#                 self.robot_base_quat[robot_id], self.gravity_vec)
            
#             ## This tells me where the payload is relative to the robot
#             self.robot_carrier_pos[robot_id] = quat_rotate_inverse(
#                 self.robot_base_quat[robot_id], self.root_states[:, 0:3] - self.robot_base_pos[robot_id])

#             ## Target position in robot frame
#             self.target_pos_robot[robot_id] = quat_rotate_inverse(
#                 self.robot_base_quat[robot_id], self.command_target_world - self.robot_base_pos[robot_id])
            
#             # Neighbour robot position in robot frame
#             partner_id = 1 - robot_id  # Since we for now have just 2 robots
#             self.robot_partner_pos[robot_id] = quat_rotate_inverse(
#                 self.robot_base_quat[robot_id], 
#                 self.robot_base_pos[partner_id] - self.robot_base_pos[robot_id])
            
#             # Update feet states
#             feet_indices = self.feet_indices_per_robot[robot_id]
#             self.robot_feet_pos[robot_id] = self.rigid_body_states[:, feet_indices, 0:3]
#             self.robot_feet_vel[robot_id] = self.rigid_body_states[:, feet_indices, 7:10]
            
#             # Contact detection
#             contact = self.contact_forces[:, feet_indices, 2] > 1.0
#             self.robot_contact_filt[robot_id] = torch.logical_or(
#                 contact, self.robot_last_contacts[robot_id])
#             self.robot_last_contacts[robot_id] = contact
        
#         # Resample commands
#         # env_ids = (self.episode_length_buf % int(
#         #     self.cfg.commands.resampling_time / self.dt) == 0).nonzero(
#         #         as_tuple=False).flatten()
#         # if len(env_ids) > 0:
#         #     self._resample_commands(env_ids)
        
#         # Update heading commands if enabled
#         if self.cfg.commands.heading_command:
#             for robot_id in range(self.num_robots_per_env):
#                 forward = quat_apply(self.robot_base_quat[robot_id], self.forward_vec)
#                 heading = torch.atan2(forward[:, 1], forward[:, 0])
#                 self.robot_commands[robot_id][:, 2] = torch.clip(
#                     0.5 * wrap_to_pi(self.robot_commands[robot_id][:, 3] - heading), -1., 1.)
        
#         # Measure heights if enabled
#         if self.cfg.terrain.measure_heights:
#             self.measured_heights = self._get_heights()
        
#         # Push robots (domain randomization)
#         if self.cfg.domain_rand.push_robots and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
#             self._push_robots()
        
#         # Apply disturbances
#         if self.cfg.domain_rand.disturbance and (self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
#             self._disturbance_robots()
        
#         # Update phase
#         self._process_phase()

#     def _process_phase(self):
#         """Update gait phase for each robot"""
#         for robot_id in range(self.num_robots_per_env):
#             self.robot_phase_time[robot_id] = torch.fmod(
#                 self.frequency * self.dt + self.robot_phase_time[robot_id], 1.0)
#             self.robot_phase[robot_id] = 2 * torch.pi * self.robot_phase_time[robot_id] + self.trot_gait

#     # ================ OBSERVATION FUNCTIONS (changed) ================

#     def compute_observations(self):
#         """Compute observations for each robot independently 
#         Privileged information are removed for testing purposes
#         """
        
#         for robot_id in range(self.num_robots_per_env):
        
#             ## The dimension mentioned here are correct for each parts
#             ## But since the observation buf for policy input had 45 dim requirement instead of 48, we have to remove 3 somewhere
#             ## without base linear velocity the actions were able to be generated from the policy and seemed relatively stable (not so much but still the robot moved to some extent)   
#             #  
#             obs_buf = torch.cat((
#                 # self.robot_base_lin_vel[robot_id] * self.obs_scales.lin_vel,        # 3
#                 self.robot_base_ang_vel[robot_id] * self.obs_scales.ang_vel,       # 3
#                 self.robot_projected_gravity[robot_id],                            # 3
#                 self.robot_commands[robot_id][:, :3] * self.commands_scale,        # 3
#                 self.reindex((self.robot_dof_pos[robot_id] - self.default_dof_pos) * 
#                         self.obs_scales.dof_pos),                               # 12
#                 self.reindex(self.robot_dof_vel[robot_id] * self.obs_scales.dof_vel), # 12
#                 self.robot_low_action_history_buf[robot_id][:, -1]                     # 12
#             ), dim=-1)
            
            
#             high_obs_buf = torch.cat((
#                 self.robot_base_lin_vel[robot_id] * self.obs_scales.lin_vel,        # 3
#                 self.robot_base_ang_vel[robot_id] * self.obs_scales.ang_vel,       # 3
#                 self.robot_projected_gravity[robot_id],                            # 3
#                 self.target_pos_robot[robot_id], # Pointing from the robot to the target position
#                 self.robot_carrier_pos[robot_id],
#                 self.robot_partner_pos[robot_id], # Pointing from the robot to the other robot position (the frame of reference is the robot)
#                 self.robot_high_action_history_buf[robot_id][:, -1] ,              # 3 command velocities
#             ), dim = -1)

#             self.robot_high_obs_buf[robot_id] = high_obs_buf


#             # Add noise if configured
#             if self.cfg.noise.add_noise:
#                 noise_scales = self.cfg.noise.noise_scales
#                 noise_level = self.cfg.noise.noise_level
#                 noise_vec = torch.cat((
#                     # torch.zeros(3), base velocity is not used
#                     torch.ones(3) * noise_scales.ang_vel * noise_level,
#                     torch.ones(3) * noise_scales.gravity * noise_level,
#                     torch.zeros(3),
#                     torch.ones(12) * noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos,
#                     torch.ones(12) * noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel,
#                     torch.zeros(12)
#                 ), dim=0).to(self.device)
                
#                 obs_buf += (2 * torch.rand_like(obs_buf) - 1) * noise_vec

#             ## Printing all the observation dimensions for debugging
#             ## To see if anything is off

#             # print(f"Robot {robot_id} observation dimensions:")
#             """
#             print(f"  Base linear velocity: {self.robot_base_lin_vel[robot_id].shape[1]} dimensions,{self.robot_base_lin_vel[robot_id]}")
#             print(f"  Base angular velocity: {self.robot_base_ang_vel[robot_id].shape[1]} dimensions, {self.robot_base_ang_vel[robot_id]}")
#             print(f"  Projected gravity: {self.robot_projected_gravity[robot_id].shape[1]} dimensions", f"{self.robot_projected_gravity[robot_id]}")
#             print(f"  Commands: {self.robot_commands[robot_id][:, :3].shape[1]} dimensions")
#             print(f"  DOF positions: {self.reindex((self.robot_dof_pos[robot_id] - self.default_dof_pos) * self.obs_scales.dof_pos).shape[1]} dimensions", f"{self.reindex((self.robot_dof_pos[robot_id] - self.default_dof_pos) * self.obs_scales.dof_pos)}")
#             print(f"  DOF velocities: {self.reindex(self.robot_dof_vel[robot_id] * self.obs_scales.dof_vel).shape[1]} dimensions", f"{self.reindex(self.robot_dof_vel[robot_id] * self.obs_scales.dof_vel)}")
#             """
#             # # Add privileged information
#             # priv_latent = torch.cat((
#             #     self.reindex_feet(self.robot_contact_filt[robot_id].float() - 0.5),  # 4
#             #     self.randomized_lag_tensor,  # 1
#             #     self.mass_params_tensor,     # 4
#             # ), dim=-1)  # Total: 4+1+4 = 9 dimensions
            
#             # self.robot_low_obs_buf[robot_id] = torch.cat(...) (Final observation) used to be here

#             # Skip history for now to avoid dimension issues
#             if self.cfg.env.history_encoding:
#                 # Initialize with current observation repeated
#                 # self.robot_low_obs_buf[robot_id] = obs_buf
#                 self.robot_low_obs_history_buf[robot_id] = torch.where(
#                     (self.episode_length_buf <= 1)[:, None, None], 
#                     torch.stack([obs_buf] * self.cfg.env.history_len, dim=1),
#                     torch.cat([
#                         self.robot_low_obs_history_buf[robot_id][:, 1:],
#                         obs_buf.unsqueeze(1)
#                     ], dim=1)
#                 )

#                 self.robot_high_obs_history_buf[robot_id] = torch.where(
#                     (self.episode_length_buf <= 1)[:, None, None], 
#                     torch.stack([high_obs_buf] * self.cfg.env.history_len, dim=1),
#                     torch.cat([
#                         self.robot_high_obs_history_buf[robot_id][:, 1:],
#                         high_obs_buf.unsqueeze(1)
#                     ], dim=1)
#                 )

#             # Final observation
#             self.robot_low_obs_buf[robot_id] = torch.cat([obs_buf, self.robot_low_obs_history_buf[robot_id].view(self.num_envs, -1)], dim=-1)
#             self.robot_high_obs_buf[robot_id] = torch.cat([high_obs_buf, self.robot_high_obs_history_buf[robot_id].view(self.num_envs, -1)], dim=-1)

#             #print(f'obs_buf: {self.robot_low_obs_buf[robot_id].shape}')
#             #print(f'his_buf: {self.robot_high_obs_buf[robot_id].shape}')
            



#     def get_observations_for_robot(self, robot_id: int) -> torch.Tensor:
#         """Get observations for a specific robot"""
#         # return self.robot_low_obs_buf[robot_id]

#         obs_full = self.robot_low_obs_buf[robot_id]  # [10, 495]
    
#         # Split
#         obs_current = obs_full[:, :45]  # Current
#         obs_hist_flat = obs_full[:, 45:]  # Flattened history
#         obs_hist_3d = obs_hist_flat.view(-1, 10, 45)  # Reshape
        
#         return obs_full, obs_current, obs_hist_3d
    
#     def get_high_observations(self, robot_id):
#         """returns high observations for a specific robot
#         Returns:
#             obs_full: Full high-level observations [num_envs, num_highobs + (history_len*num_highobs)]
#             current_obs: Current high-level observations [num_envs, num_highobs]
#             history_obs_3d: Historical high-level observations [num_envs, history_len, 21]

#         """

#         obs_full = self.robot_high_obs_buf[robot_id]  # [10, num_highobs + history]

#         # Split
#         current_obs = obs_full[:, :self.num_highobs]  # Current
#         history_obs_flat = obs_full[:, self.num_highobs:]  # Flattened history
#         history_obs_3d = history_obs_flat.view(-1, self.cfg.env.history_len, self.num_highobs)  # Reshape

            

#         return obs_full, current_obs, history_obs_3d

#     # Per robot condition signals: These includes things like vel_tracking errors, foot contact ratio, tilt severity, etc. that can be used for reward shaping or auxiliary tasks
#     def _get_robot_condition(self, robot_id):
#         """Just 4 scalar conditions per robots for now
#            1. Velocity tracking error (normalized by command scale): This measures how well the robot's actual velocity matches the commanded velocity, normalized by the magnitude of the command. A high error indicates the robot is struggling to follow commands, which could be due to instability or insufficient control authority.
#            2. Foot contact ratio: This is the ratio of feet in contact with the ground. A low contact ratio indicates the robot is losing footing, which is a sign of instability.
#            3. Tilt severity from projected gravity: This measures how much the robot is tilting
#            4. Angular velocity magnitude (normalized): High angular velocity, especially in the roll and pitch axes, can indicate that the robot is destabilizing or falling. Normalizing it helps to keep this signal in a consistent range for reward shaping or auxiliary tasks.
#         """
        
#         # 1. Velocity tracking error (normalized by command scale)
#         cmd_vel = self.robot_commands[robot_id][:, :2]  # [num_envs, 2]
#         actual_vel = self.robot_base_lin_vel[robot_id][:, :2]
#         tracking_error = torch.norm(cmd_vel - actual_vel, dim=1) / (
#             torch.norm(cmd_vel, dim=1) + 1e-6)  # relative error [0, inf], clip to [0,1]
#         tracking_error = torch.clamp(tracking_error, 0.0, 1.0)

#         # 2. Foot contact ratio
#         contact_ratio = self.robot_contact_filt[robot_id].float().mean(dim=1)  # [0,1]

#         # 3. Tilt severity from projected gravity
#         tilt = 1.0 - torch.abs(self.robot_projected_gravity[robot_id][:, 2])  # 0=upright, 1=fallen

#         # 4. Angular velocity magnitude (normalized)
#         ang_instability = torch.clamp(
#             torch.norm(self.robot_base_ang_vel[robot_id][:, :2], dim=1) / 2.0, 
#             0.0, 1.0)  # normalize by 2 rad/s

#         return torch.stack([
#             tracking_error,   # high = robot struggling to follow commands
#             contact_ratio,    # low = robot losing footing
#             tilt,             # high = robot tilting badly
#             ang_instability   # high = robot destabilizing
#         ], dim=1)  # [num_envs, 4]
    
#     def _get_partner_summary(self, robot_id):
#         """Aggregate condition of all OTHER robots — scalable to N robots"""
#         partner_conditions = []
        
#         for other_id in range(self.num_robots_per_env):
#             if other_id == robot_id:
#                 continue  # skip self
                
#             condition = self._get_robot_condition(other_id)  # [num_envs, 4]
#             partner_conditions.append(condition)
        
#         if len(partner_conditions) == 0:
#             return torch.zeros(self.num_envs, 4, device=self.device)
        
#         # Aggregate across all partners — mean cause it's simple and makes the partner infromation save easily for scalability
#         partner_stack = torch.stack(partner_conditions, dim=0)  # [num_partners, num_envs, 4]
        
#         return partner_stack.mean(dim=0)  # [num_envs, 4] — same size regardless of num_robots

#     # ================ REWARD & COST FUNCTIONS - COMPLETE ================
#     def _prepare_reward_function(self):
#         """Prepare reward functions for multi-robot setup"""
#         # remove zero scales + multiply non-zero ones by dt
#         for key in list(self.reward_scales.keys()):
#             scale = self.reward_scales[key]
#             if scale == 0:
#                 self.reward_scales.pop(key) 
#             else:
#                 self.reward_scales[key] *= self.dt
        
#         # prepare list of functions
#         self.reward_functions = []
#         self.reward_names = []
        
#         for name, scale in self.reward_scales.items():
#             if name == "termination":
#                 continue
            
#             reward_func_name = '_reward_' + name
            
#             # Check if the reward function exists
#             if hasattr(self, reward_func_name):
#                 self.reward_names.append(name)
#                 self.reward_functions.append(getattr(self, reward_func_name))
#             else:
#                 print(f"Warning: Reward function '{reward_func_name}' not found. Skipping.")
#                 # Create a dummy function that returns zeros
#                 setattr(self, reward_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
#                 self.reward_names.append(name)
#                 self.reward_functions.append(getattr(self, reward_func_name))

#         # reward episode sums
#         self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
#                             for name in self.reward_scales.keys()}
    
#     def _prepare_high_reward_function(self):
#         """Prepare reward functions for multi-robot setup"""
#         # remove zero scales + multiply non-zero ones by dt
#         for key in list(self.highrew_scales.keys()):
#             scale = self.highrew_scales[key]
#             if scale == 0:
#                 self.highrew_scales.pop(key) 
#             else:
#                 self.highrew_scales[key] *= self.dt
        
#         # prepare list of functions
#         self.highrew_functions = []
#         self.highrew_names = []
        
#         for name, scale in self.highrew_scales.items():
#             if name == "termination":
#                 continue
            
#             reward_func_name = '_highrew_' + name
            
#             # Check if the reward function exists
#             if hasattr(self, reward_func_name):
#                 self.highrew_names.append(name)
#                 self.highrew_functions.append(getattr(self, reward_func_name))
#             else:
#                 print(f"Warning: Reward function '{reward_func_name}' not found. Skipping.")
#                 # Create a dummy function that returns zeros
#                 setattr(self, reward_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
#                 self.highrew_names.append(name)
#                 self.highrew_functions.append(getattr(self, reward_func_name))

#         # reward episode sums
#         self.high_episode_sums = {name: torch.zeros(self.num_envs*self.num_robots_per_env, dtype=torch.float, device=self.device, requires_grad=False)
#                             for name in self.highrew_scales.keys()}

#     def _prepare_cost_function(self):
#         """Prepare cost functions for multi-robot setup"""
#         # remove zero scales
#         for key in list(self.cost_scales.keys()):
#             scale = self.cost_scales[key]
#             if scale == 0:
#                 self.cost_scales.pop(key) 

#         self.cost_functions = []
#         self.cost_names = []
#         self.cost_k_values = []
#         self.cost_d_values_tensor = []

#         for name, scale in self.cost_scales.items():
#             cost_func_name = '_cost_' + name
            
#             # Check if the cost function exists
#             if hasattr(self, cost_func_name):
#                 self.cost_names.append(name)
#                 self.cost_functions.append(getattr(self, cost_func_name))
#                 self.cost_k_values.append(float(scale))
#                 print(f"✓ Loaded cost function: {cost_func_name}")
#             else:
#                 print(f"⚠ Warning: Cost function '{cost_func_name}' not found. Skipping.")
#                 # Create a dummy function that returns zeros
#                 setattr(self, cost_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
#                 self.cost_names.append(name)
#                 self.cost_functions.append(getattr(self, cost_func_name))
#                 self.cost_k_values.append(float(scale))

#         # Handle cost d values
#         for name, value in self.cost_d_values.items():
#             cost_func_name = '_cost_' + name
#             if hasattr(self, cost_func_name):
#                 self.cost_d_values_tensor.append(float(value))
#                 print(f"✓ Loaded cost d-value for: {cost_func_name}")
#             else:
#                 print(f"⚠ Warning: Cost function '{cost_func_name}' for d-value not found. Using default.")
#                 self.cost_d_values_tensor.append(float(value))

#         self.cost_k_values = torch.FloatTensor(self.cost_k_values).view(1,-1).to(self.device)
#         self.cost_d_values_tensor = torch.FloatTensor(self.cost_d_values_tensor).view(1,1,-1).to(self.device)

#         self.cost_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
#                                 for name in self.cost_scales.keys()}

#     def compute_reward(self):
#         """Compute rewards for multi-robot system"""
#         self.rew_buf[:] = 0.
#         for i in range(len(self.reward_functions)):
#             name = self.reward_names[i]
#             rew = self.reward_functions[i]() * self.reward_scales[name]
#             self.rew_buf += rew
#             self.episode_sums[name] += rew
        
#         if self.cfg.rewards.only_positive_rewards:
#             self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        
#         if "termination" in self.reward_scales:
#             rew = self._reward_termination() * self.reward_scales["termination"]
#             self.rew_buf += rew
#             self.episode_sums["termination"] += rew

#     def compute_high_reward(self):
#         """Compute high-level rewards"""
#         # highrew_buf is 1d tensor [num_robots_per_env * num_env], while highrew_functions are 2d tensor [num_robots_per_env, num_env]
        
#         self.highrew_buf = torch.zeros(self.num_envs*self.num_robots_per_env, dtype=torch.float, device=self.device)
#         for i in range(len(self.highrew_functions)):
#             name = self.highrew_names[i]
#             rew = self.highrew_functions[i]().flatten() * self.highrew_scales[name]
#             if rew.device != self.device:   ## Got device mismatch here during addition
#                 rew = rew.to(self.device)
#             self.highrew_buf[:] += rew
#             self.high_episode_sums[name] += rew
            
#         if self.cfg.rewards.only_positive_rewards:
#             self.highrew_buf[:] = torch.clip(self.highrew_buf[:], min=0.)
            
#         if "termination" in self.highrew_scales:
#             rew = self._reward_termination().flatten() * self.highrew_scales["termination"]
#             self.highrew_buf += rew
#             self.high_episode_sums["termination"] += rew
#             print(f'termination added to the reward')

    
#     def compute_cost(self):
#         """Compute costs for multi-robot system"""
#         self.cost_buf[:] = 0
#         for i in range(len(self.cost_functions)):
#             name = self.cost_names[i]
#             cost = self.cost_functions[i]() * self.dt
#             self.cost_buf[:, i] += cost
#             self.cost_episode_sums[name] += cost

#     def check_termination(self):
#         """Check termination conditions for multi-robot system"""
#         self.reset_buf = torch.any(
#             torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
#             dim=1)
#         self.time_out_buf = self.episode_length_buf > self.max_episode_length
#         self.reset_buf |= self.time_out_buf
#         self.reset_buf |= self.success_buf
#         # Update success rate
#         self.success_counter.update(term_mask=self.reset_buf, success_mask=self.success_buf)


#     def check_success(self):
#         """Check if the task is successful"""
#         payload_pos = self.root_states[:, 0:2]
#         payload_vel = self.root_states[:, 7:9]
#         target_pos = self.command_target_world[:, 0:2]
        
#         ## Position : is it closed to target
#         current_dist = torch.norm(target_pos - payload_pos, dim=1)
#         position_ok = current_dist < 0.2  # can be changed for now 0.2 is set which is close enough

#         ## Stability: Are both robots stable (not fallen)
#         upright_0 = torch.abs(self.robot_projected_gravity[0][:, 2]) > 0.9
#         upright_1 = torch.abs(self.robot_projected_gravity[1][:, 2]) > 0.9
#         stability_ok = upright_0 & upright_1

#         # Motion: Not crashing/moving wildly # Angular velocity should be low
#         ang_vel_0 = torch.norm(self.robot_base_ang_vel[0][:, :2], dim=1) < 1.0
#         ang_vel_1 = torch.norm(self.robot_base_ang_vel[1][:, :2], dim=1) < 1.0
#         stable_motion = ang_vel_0 & ang_vel_1
        
#         # Contact: Not experiencing extreme forces 
#         max_contact = torch.max(self.contact_forces.view(self.num_envs, -1), dim=1)[0]
#         no_crash = max_contact < 1000.0  # Not hitting too hard

#         ## Updating stability timer
#         all_ok = stability_ok & stable_motion & no_crash
#         self.stability_timer = torch.where(
#             all_ok,
#             self.stability_timer + self.dt,
#             torch.zeros_like(self.stability_timer)
#         )
#         stable_long_enough = self.stability_timer > 0.1  # Stable for 0.5 seconds

#         self.success_buf = position_ok & stable_long_enough
#         print(f'Current distance to target: {current_dist}')
#         if torch.any(self.success_buf):
#             print(f"Success achieved!")
        

#     # ================ REWARD FUNCTIONS ================
#     def _reward_tracking_lin_vel(self):
#         """Track linear velocity commands - average across robots"""
#         lin_vel_errors = []
#         for robot_id in range(self.num_robots_per_env):
#             if self.robot_commands[robot_id].device != self.robot_base_lin_vel[robot_id].device:
#                 self.robot_commands[robot_id] = self.robot_commands[robot_id].to(self.robot_base_lin_vel[robot_id].device)

#             lin_vel_error = torch.sum(
#                 torch.square(self.robot_commands[robot_id][:, :2] - 
#                             self.robot_base_lin_vel[robot_id][:, :2]), dim=1)
#             lin_vel_errors.append(torch.exp(-lin_vel_error / self.cfg.rewards.tracking_sigma))
        
#         return torch.mean(torch.stack(lin_vel_errors), dim=0)

#     def _reward_tracking_ang_vel(self):
#         """Track angular velocity commands - average across robots"""
#         ang_vel_errors = []
#         for robot_id in range(self.num_robots_per_env):
#             if self.robot_commands[robot_id].device != self.robot_base_lin_vel[robot_id].device:
#                 self.robot_commands[robot_id] = self.robot_commands[robot_id].to(self.robot_base_lin_vel[robot_id].device)
#             ang_vel_error = torch.square(
#                 self.robot_commands[robot_id][:, 2] - 
#                 self.robot_base_ang_vel[robot_id][:, 2])
#             ang_vel_errors.append(torch.exp(-ang_vel_error / self.cfg.rewards.tracking_sigma))
        
#         return torch.mean(torch.stack(ang_vel_errors), dim=0)

#     def _reward_lin_vel_z(self):
#         """Penalize z-axis base linear velocity - average across robots"""
#         z_vels = []
#         for robot_id in range(self.num_robots_per_env):
#             z_vels.append(torch.square(self.robot_base_lin_vel[robot_id][:, 2]))
        
#         return torch.mean(torch.stack(z_vels), dim=0)

#     def _reward_ang_vel_xy(self):
#         """Penalize xy-axes base angular velocity - average across robots"""
#         ang_vels = []
#         for robot_id in range(self.num_robots_per_env):
#             if self.robot_commands[robot_id].device != self.robot_base_ang_vel[robot_id].device:
#                 self.robot_commands[robot_id] = self.robot_commands[robot_id].to(self.robot_base_ang_vel[robot_id].device)
#             ang_vels.append(torch.sum(
#                 torch.square(self.robot_base_ang_vel[robot_id][:, :2]), dim=1))
        
#         return torch.mean(torch.stack(ang_vels), dim=0)

#     def _reward_orientation(self):
#         """Penalize non-flat base orientation - average across robots"""
#         orientations = []
#         for robot_id in range(self.num_robots_per_env):
#             orientations.append(torch.sum(
#                 torch.square(self.robot_projected_gravity[robot_id][:, :2]), dim=1))
        
#         return torch.mean(torch.stack(orientations), dim=0)

#     def _reward_torques(self):
#         """Penalize high torques - average across robots"""
#         torque_penalties = []
#         for robot_id in range(self.num_robots_per_env):
#             if self.robot_torques[robot_id].device != self.robot_torques[robot_id].device:
#                 self.robot_torques[robot_id] = self.robot_torques[robot_id].to(self.robot_torques[robot_id].device)
#             torque_penalties.append(torch.sum(
#                 torch.square(self.robot_torques[robot_id]), dim=1))
        
#         return torch.mean(torch.stack(torque_penalties), dim=0)

#     def _reward_dof_vel(self):
#         """Penalize high joint velocities - average across robots"""
#         dof_vel_penalties = []
#         for robot_id in range(self.num_robots_per_env):
#             dof_vel_penalties.append(torch.sum(torch.square(self.robot_dof_vel[robot_id]), dim=1))
        
#         return torch.mean(torch.stack(dof_vel_penalties), dim=0)

#     def _reward_action_rate(self):
#         """Penalize rapid action changes - average across robots"""
#         action_rates = []
#         for robot_id in range(self.num_robots_per_env):
#             if self.robot_last_actions[robot_id].device != self.robot_actions[robot_id].device:
#                 self.robot_last_actions[robot_id] = self.robot_last_actions[robot_id].to(self.robot_actions[robot_id].device)   
#             action_rates.append(torch.sum(
#                 torch.square(self.robot_last_actions[robot_id] - self.robot_actions[robot_id]), dim=1))
        
#         return torch.mean(torch.stack(action_rates), dim=0)

#     def _reward_feet_air_time(self):
#         """Reward coordinated foot timing - average across robots"""
#         air_time_rewards = []
#         for robot_id in range(self.num_robots_per_env):
#             contact = self.contact_forces[:, self.feet_indices_per_robot[robot_id], 2] > 1.
#             contact_filt = torch.logical_or(contact, self.robot_last_contacts[robot_id])
#             self.robot_last_contacts[robot_id] = contact
            
#             first_contact = (self.robot_feet_air_time[robot_id] > 0.) * contact_filt
#             self.robot_feet_air_time[robot_id] += self.dt
            
#             rew_airTime = torch.sum(
#                 (self.robot_feet_air_time[robot_id] - 0.5) * first_contact, dim=1)
#             rew_airTime *= torch.norm(self.robot_commands[robot_id][:, :2], dim=1) > 0.1
#             self.robot_feet_air_time[robot_id] *= ~contact_filt
#             air_time_rewards.append(rew_airTime)
        
#         return torch.mean(torch.stack(air_time_rewards), dim=0)

#     def _reward_termination(self):
#         """Terminal reward/penalty"""
#         #self.reset_buf * ~self.time_out_buf * ~self.success_buf (for the high level termination penalty reward)
#         return self.reset_buf * ~self.time_out_buf

#     def _reward_dof_pos_limits(self):
#         """Penalize dof positions too close to the limit - average across robots"""
#         limit_penalties = []
#         for robot_id in range(self.num_robots_per_env):
#             out_of_limits = -(self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 0]).clip(max=0.)
#             out_of_limits += (self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 1]).clip(min=0.)
#             limit_penalties.append(torch.sum(out_of_limits, dim=1))
        
#         return torch.mean(torch.stack(limit_penalties), dim=0)
    
#     def _highrew_time_penalty(self):
#         """Time penalty to incentivise the robot to finish as fast as possible"""
#         return torch.full((self.num_robots_per_env, self.num_envs), -1, dtype=torch.float)
    
#     def _highrew_navigation(self):
#         #TODO: Should be 2D, instead so that robot climbing up stair before going down counts as progress
#         """+15 if the distance decrease, -5 otherwise
#         """

#         payload_pos = self.root_states[:, 0:2]
#         current_dist = torch.norm(self.command_target_world[:, 0:2] - payload_pos, dim=1)

#         ## Handling the first time initialization.
#         ## For the first step, we don't have last distance to compare to, so we just initialize and give zero reward
#         if not self.distance_initialized:
#             self.last_payload_dist_nav = current_dist.clone()
#             self.distance_initialized = True
#             return torch.zeros((self.num_robots_per_env, self.num_envs), dtype=torch.float, device=self.device)
        
#         ## Comparing the distance based on last step
#         progress = self.last_payload_dist_nav - current_dist

#         reward = torch.where(progress > 0, 
#                         torch.tensor(15.0, device=self.device), 
#                         torch.tensor(0.0, device=self.device))   ## Reward for decreasing distance, penalty otherwise
        
#         ## Expanding to have shape (num_robots_per_env, num_envs)
#         robot_reward = reward.unsqueeze(0).repeat(self.num_robots_per_env, 1) / self.num_robots_per_env  ## Shape: (num_robots_per_env, num_envs) .. sharing the reward equally
#         self.last_payload_dist_nav = current_dist.clone()
#         return robot_reward

#     def _highrew_velocity_coordination(self):
#         # Existing linear velocity coordination
#         vel_0 = self.robot_base_lin_vel[0][:, :2]
#         vel_1 = self.robot_base_lin_vel[1][:, :2]
        
#         vel_0_world = quat_apply(self.robot_base_quat[0], 
#                                 torch.cat([vel_0, torch.zeros_like(vel_0[:,0:1])], dim=1))[:,:2]
#         vel_1_world = quat_apply(self.robot_base_quat[1],
#                                 torch.cat([vel_1, torch.zeros_like(vel_1[:,0:1])], dim=1))[:,:2]

#         vel_0_norm = vel_0_world / (torch.norm(vel_0_world, dim=1, keepdim=True) + 1e-6)
#         vel_1_norm = vel_1_world / (torch.norm(vel_1_world, dim=1, keepdim=True) + 1e-6)
#         linear_agreement = (torch.sum(vel_0_norm * vel_1_norm, dim=1) + 1.0) / 2.0

#         # NEW: penalize large angular velocity difference
#         wz_0 = self.robot_base_ang_vel[0][:, 2]  # yaw rate robot 0
#         wz_1 = self.robot_base_ang_vel[1][:, 2]  # yaw rate robot 1
#         wz_diff = torch.abs(wz_0 - wz_1)
#         angular_agreement = torch.exp(-wz_diff**2 / 1.0)  # 1=same rate, 0=very different

#         # Combined
#         reward = linear_agreement * 0.7 + angular_agreement * 0.3
#         return reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)

#     def _highrew_success(self):
#         """Reward only for QUALITY successes"""
#         """+1000 if the task complete.
#         Also computed based on the payload position only for now.

#         ## Since the reward is once again based on target reaching the destination, the rewards if computed per robots will have same value per env.
#         ## Modifying to match the shape (num_robots_per_env, num_envs) for consistency with other high-level rewards
#         """
        
#         # Base success reward (only if properly successful)
#         base_reward = torch.where(self.success_buf, 
#                                 torch.tensor(1000.0, device=self.device), 
#                                 torch.tensor(0.0, device=self.device))
        
#         # Bonus for doing it quickly
#         time_bonus = torch.where(
#             self.success_buf,
#             (self.max_episode_length - self.episode_length_buf).float() / self.max_episode_length * 500.0,
#             torch.zeros_like(self.episode_length_buf).float()
#         )
        
#         # Penalty for flipping even if reached target
#         payload_pos = self.root_states[:, 0:2]
#         target_pos = self.command_target_world[:, 0:2]
#         dist_to_target = torch.norm(target_pos - payload_pos, dim=1)
#         position_ok = dist_to_target < self.success_threshold
        
#         # Total
#         total_reward = torch.clamp(base_reward + time_bonus, min=0.0)
        
#         return total_reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)

#     def _highrew_termination(self):
#         """termination penalty"""
#         return torch.full((self.num_robots_per_env, self.num_envs), 0, dtype=torch.float)
    
#     def _highrew_direction(self):
#         """Penalize the difference between direction of the 2 robots
#         # Horizontal angle between 2 robots (angle between 2 robot's base on x, y plane)

#         Question: Do we also need to consider the direction towards the target destination?
#         For now, just the alignment between 2 robots is considered
#         +-5 is set as range because the other rewards are in the range of 10s and 100s... small would mean this reward would be negligible
#         """
#         ## Self.forward_vec is already defined as [1, 0, 0]
#         ## Transforming it from each robot's base frame to world frame
#         forward_robot_0_world = quat_apply(self.robot_base_quat[0], self.forward_vec)
#         forward_robot_1_world = quat_apply(self.robot_base_quat[1], self.forward_vec) 

        
#         forward_robot_0 = forward_robot_0_world[:, :2]  # [num_envs, 2]  ## Only the x, y components are needed for horizontal angle calculation
#         forward_robot_1 = forward_robot_1_world[:, :2]  

#         ## Normalizing the vectors
#         forward_robot_0 = forward_robot_0 / torch.norm(forward_robot_0, dim=1, keepdim=True)
#         forward_robot_1 = forward_robot_1 / torch.norm(forward_robot_1, dim=1, keepdim=True)

#         # Cosine similarity = dot product of normalized vectors
#         alignment = torch.sum(forward_robot_0 * forward_robot_1, dim=1)   # 1.0 = same direction, 0.0 = perpendicular, -1.0 = opposite

#         reward = torch.clamp(alignment * 5.0, min=-0.05, max=5.0)  # Scale to +-5
#         robot_reward = reward.unsqueeze(0).repeat(self.num_robots_per_env, 1) / self.num_robots_per_env  ## Shape: (num_robots_per_env, num_envs) .. sharing the reward equally
#         return robot_reward.to(self.device)

#     def _highrew_direction_to_target(self):
#         robot_pos_0 = self.robot_base_pos[0][:, :2]  # 2D only
#         robot_pos_1 = self.robot_base_pos[1][:, :2]

#         # 2D vector to target
#         to_target_0 = self.command_target_world[:, :2] - robot_pos_0
#         to_target_1 = self.command_target_world[:, :2] - robot_pos_1

#         # 2D forward direction
#         forward_0 = quat_apply(self.robot_base_quat[0], self.forward_vec)[:, :2]
#         forward_1 = quat_apply(self.robot_base_quat[1], self.forward_vec)[:, :2]

#         # Normalize in 2D
#         to_target_0 = to_target_0 / (torch.norm(to_target_0, dim=1, keepdim=True) + 1e-6)
#         to_target_1 = to_target_1 / (torch.norm(to_target_1, dim=1, keepdim=True) + 1e-6)
#         forward_0 = forward_0 / (torch.norm(forward_0, dim=1, keepdim=True) + 1e-6)
#         forward_1 = forward_1 / (torch.norm(forward_1, dim=1, keepdim=True) + 1e-6)

#         # Cosine similarity in horizontal plane only
#         alignment_0 = torch.sum(to_target_0 * forward_0, dim=1)  # [-1, 1]
#         alignment_1 = torch.sum(to_target_1 * forward_1, dim=1)

#         # Shift to [0,1] then scale — no negative rewards
#         reward_0 = ((alignment_0 + 1.0) / 2.0) * 6.0  # [0, 6]
#         reward_1 = ((alignment_1 + 1.0) / 2.0) * 6.0

#         robot_reward = torch.stack([reward_0, reward_1], dim=0)
#         return robot_reward.to(self.device)

#     def _highrew_efficient_navigation(self):
#         """Reward payload movement efficiency"""
        
#         # === Payload movement ===
#         payload_pos = self.root_states[:, 0:2]
#         payload_vel = self.root_states[:, 7:9]
#         payload_speed = torch.norm(payload_vel, dim=1)
        
#         # === Target info ===
#         target_pos = self.command_target_world[:, 0:2]
#         to_target = target_pos - payload_pos
#         dist_to_target = torch.norm(to_target, dim=1)
#         dir_to_target = to_target / (dist_to_target.unsqueeze(-1) + 1e-6)
        
#         # === Movement efficiency ===
#         # How much of total speed is toward target?
#         speed_toward_target = torch.sum(payload_vel * dir_to_target, dim=1)
#         efficiency = speed_toward_target / (payload_speed + 1e-6)  # 1 = perfect, 0 = wasted motion
#         efficiency = torch.clamp(efficiency, min=0)  # Only positive
        
#         # === Desired speed based on distance ===
#         ## If far, want to move faster. If close, want to slow down for precision.
#         desired_speed = torch.where(
#             dist_to_target > 3.0,
#             torch.ones_like(dist_to_target) * 1.0,
#             torch.ones_like(dist_to_target) * 0.4
#         )
        
#         # === Speed match reward ===
#         speed_error = (speed_toward_target - desired_speed).abs()
#         speed_reward = torch.exp(-speed_error**2 / 0.3)
        
#         # === Combined: Speed * Efficiency ===
#         # This rewards:
#         # - Moving at right speed
#         # - Moving directly toward target (not sideways)
#         total_reward = speed_reward * efficiency
        
#         #Small progress bonus
#         if hasattr(self, 'last_payload_dist_eff'):
#             progress = self.last_payload_dist_eff - dist_to_target
#             total_reward *= (1.0 + torch.clamp(progress * 2.0, min=0))
        
#         self.last_payload_dist_eff = dist_to_target.clone()
        
#         return total_reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)


        
#     # ================ COST FUNCTIONS ================
#     def _cost_dof_pos_limits(self):
#         ##Cost for joint position limits - average across robots##
#         limit_costs = []
#         for robot_id in range(self.num_robots_per_env):
#             out_of_limits = -(self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 0]).clip(max=0.)
#             out_of_limits += (self.robot_dof_pos[robot_id] - self.dof_pos_limits[:, 1]).clip(min=0.)
#             limit_costs.append(torch.sum(out_of_limits, dim=1))
        
#         return torch.mean(torch.stack(limit_costs), dim=0)

#     def _cost_torque_limits(self):
#         """Cost for torque limits - average across robots"""
#         torque_costs = []
#         for robot_id in range(self.num_robots_per_env):
#             torque_costs.append(torch.sum(
#                 (torch.abs(self.robot_torques[robot_id]) - 
#                  self.torque_limits * self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1))
        
#         return torch.mean(torch.stack(torque_costs), dim=0)

#     def _cost_collision(self):
#         """Cost for collisions - use combined contact forces"""
#         return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)

#     # ================ RESET FUNCTIONS ================
#     def reset_idx(self, env_ids):
#         """Reset specified environments"""
#         if len(env_ids) == 0:
#             return
        
#         # update curriculum
#         if self.cfg.terrain.curriculum:
#             self._update_terrain_curriculum(env_ids)
#         if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length == 0):
#             self._update_command_curriculum(env_ids)
        
#         # reset robot states
#         self._reset_dofs(env_ids)
#         self._reset_root_states(env_ids)
#         # self._resample_commands(env_ids)

#         # reset the target position
#         self._reset_target_position(env_ids)
        
#         # reset buffers
#         for robot_id in range(self.num_robots_per_env):
#             self.robot_last_actions[robot_id][env_ids] = 0.
#             self.robot_last_dof_vel[robot_id][env_ids] = 0.
#             self.robot_last_torques[robot_id][env_ids] = 0.
#             self.robot_feet_air_time[robot_id][env_ids] = 0.
#             self.robot_low_obs_history_buf[robot_id][env_ids, :, :] = 0.
            
#             self.robot_low_action_history_buf[robot_id][env_ids, :, :] = 0.
#             self.robot_high_action_history_buf[robot_id][env_ids, :, :] = 0.

#             self.robot_contact_buf[robot_id][env_ids, :, :] = 0.
#             self.robot_lag_buffer[robot_id][env_ids, :, :] = 0.
#             self.robot_phase[robot_id][env_ids, :] = 0.
#             self.robot_phase_time[robot_id][env_ids, :] = 0.
        
#         ## Update distance tracking for reset environments
#         if len(env_ids) > 0:
#             payload_pos = self.root_states[env_ids, 0:3]
#             current_dist = torch.norm(self.command_target_world[env_ids] - payload_pos, dim=1)
#             self.last_payload_dist_eff[env_ids] = current_dist.clone()
#             self.last_payload_dist_nav[env_ids] = current_dist.clone()  

#         # reset common buffers
#         self.episode_length_buf[env_ids] = 0
#         self.reset_buf[env_ids] = 1
#         self.success_buf[env_ids] = 0
#         self.stability_timer[env_ids] = 0.0
        
#         # fill extras
#         self.extras["episode"] = {}
#         for key in self.episode_sums.keys():
#             self.extras["episode"]['rew_' + key] = torch.mean(
#                 self.episode_sums[key][env_ids]) / self.max_episode_length_s
#             self.episode_sums[key][env_ids] = 0.
        
#         for key in self.cost_episode_sums.keys():
#             self.extras["episode"]['cost_' + key] = torch.mean(
#                 self.cost_episode_sums[key][env_ids]) / self.max_episode_length_s
#             self.cost_episode_sums[key][env_ids] = 0.

#         for key in self.high_episode_sums.keys():
#             self.extras["episode"]['high_' + key] = torch.mean(
#                 self.high_episode_sums[key][env_ids]) / self.max_episode_length_s
#             self.high_episode_sums[key][env_ids] = 0.
        
#         if self.cfg.terrain.curriculum:
#             self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
#         if self.cfg.commands.curriculum:
#             self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
#         if self.cfg.env.send_timeouts:
#             self.extras["time_outs"] = self.time_out_buf.repeat(self.num_robots_per_env) #Repeat the time out bufs for all the robots

#     def _reset_dofs(self, env_ids):
#         """Reset DOF states for specified environments"""
#         for robot_id in range(self.num_robots_per_env):
#             dof_start, dof_end = self.robot_dof_indices[robot_id]
#             self.dof_pos[env_ids, dof_start:dof_end] = self.default_dof_pos * torch_rand_float(
#                 0.5, 1.5, (len(env_ids), 12), device=self.device)
#             self.dof_vel[env_ids, dof_start:dof_end] = 0.

#         env_ids_int32 = env_ids.to(dtype=torch.int32)
#         self.gym.set_dof_state_tensor_indexed(
#             self.sim, gymtorch.unwrap_tensor(self.dof_state),
#             gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

#     def _reset_root_states(self, env_ids):
#         """Reset root states for specified environments"""
#         #TODO: Make it a bit higher to avoid robots being stuck
#         if self.custom_origins:
#             self.root_states[env_ids] = self.base_init_state
#             self.root_states[env_ids, :3] += self.env_origins[env_ids]
#             self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device)
#         else:
#             self.root_states[env_ids] = self.base_init_state
#             self.root_states[env_ids, :3] += self.env_origins[env_ids]
        
#         # Randomize base velocities and orientation (only yaw, keep upright)
#         self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device)
#         # Create quaternions with only yaw rotation (roll=0, pitch=0), for upright standing
#         roll = torch.zeros(len(env_ids), device=self.device)
#         pitch = torch.zeros(len(env_ids), device=self.device)
#         yaw = torch_rand_float(-np.pi, np.pi, (len(env_ids), 1), device=self.device).squeeze(-1)
#         self.root_states[env_ids, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
#         self.root_states[env_ids, 2:3] += torch_rand_float(0, 0.2, (len(env_ids), 1), device=self.device)
        

#         env_ids_int32 = env_ids.to(dtype=torch.int32)
#         self.gym.set_actor_root_state_tensor_indexed(
#             self.sim, gymtorch.unwrap_tensor(self.root_states),
#             gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

#     # ================ COMMAND FUNCTIONS - COMPLETE ================
#     def _resample_commands(self, env_ids):
#         """Resample commands for both robots"""
#         for robot_id in range(self.num_robots_per_env):
#             self.robot_commands[robot_id][env_ids, 0] = torch_rand_float(
#                 self.command_ranges["lin_vel_x"][0], 
#                 self.command_ranges["lin_vel_x"][1],
#                 (len(env_ids), 1), device=self.device).squeeze(1)
#             self.robot_commands[robot_id][env_ids, 1] = torch_rand_float(
#                 self.command_ranges["lin_vel_y"][0],
#                 self.command_ranges["lin_vel_y"][1],
#                 (len(env_ids), 1), device=self.device).squeeze(1)
            
#             if self.cfg.commands.heading_command:
#                 self.robot_commands[robot_id][env_ids, 3] = torch_rand_float(
#                     self.command_ranges["heading"][0],
#                     self.command_ranges["heading"][1],
#                     (len(env_ids), 1), device=self.device).squeeze(1)
#             else:
#                 self.robot_commands[robot_id][env_ids, 2] = torch_rand_float(
#                     self.command_ranges["ang_vel_yaw"][0],
#                     self.command_ranges["ang_vel_yaw"][1],
#                     (len(env_ids), 1), device=self.device).squeeze(1)
            
#             # Set small commands to zero
#             self.robot_commands[robot_id][env_ids, :2] *= (
#                 torch.norm(self.robot_commands[robot_id][env_ids, :2], dim=1) > 0.1).unsqueeze(1)
            
#     def _reset_target_position(self, env_ids):
#         """Reset target position for specified environments"""
#         self.command_target_world[env_ids, 0:2] = self.root_states[env_ids, 0:2]
#         target_offsets = torch_rand_float(-self.target_range, self.target_range, (len(env_ids), 2), device=self.device)  # (N, 2)
#         self.command_target_world[env_ids, 0:2] += target_offsets

#         relative_vector = self.command_target_world.clone()
#         relative_vector[env_ids, :2] -= self.root_states[env_ids, 0:2]
#         self.target_pos_root[env_ids, :] = quat_rotate_inverse(
#                 self.root_quat[env_ids, :], relative_vector[env_ids, :]) #Apply quaternion
#         print(f"New target positions (world frame) for envs {env_ids}: {self.command_target_world[env_ids, 0:2]}")
        

#     # ================ DOMAIN RANDOMIZATION - COMPLETE ================
#     def _push_robots(self):
#         """Apply random velocity perturbations to robot bases"""
#         max_vel = self.cfg.domain_rand.max_push_vel_xy
#         # Apply to root state (affects whole actor including both robots)
#         self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, 
#                                                     (self.num_envs, 2), device=self.device)
#         self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

#     def _disturbance_robots(self):
#         """Apply random force disturbances"""
#         disturbance = torch_rand_float(
#             self.cfg.domain_rand.disturbance_range[0],
#             self.cfg.domain_rand.disturbance_range[1],
#             (self.num_envs, 3), device=self.device)
        
#         # Apply to both robot bases
#         for robot_id in range(self.num_robots_per_env):
#             base_idx = self.robot_base_indices[robot_id]
#             self.disturbance[:, base_idx, :] = disturbance
        
#         self.gym.apply_rigid_body_force_tensors(
#             self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance),
#             space=gymapi.CoordinateSpace.LOCAL_SPACE)

#     # ================ TERRAIN FUNCTIONS ================
#     def _get_heights(self, env_ids=None):
#         """Get terrain heights around robots (use robot 0 as reference)"""
#         if self.cfg.terrain.mesh_type == 'plane':
#             return torch.zeros(self.num_envs, self.num_height_points, device=self.device)
#         elif self.cfg.terrain.mesh_type == 'none':
#             raise NameError("Can't measure height with terrain mesh type 'none'")
        
#         if env_ids:
#             points = quat_apply_yaw(
#                 self.robot_base_quat[0][env_ids].repeat(1, self.num_height_points), 
#                 self.height_points[env_ids]) + (self.robot_base_pos[0][env_ids]).unsqueeze(1)
#         else:
#             points = quat_apply_yaw(
#                 self.robot_base_quat[0].repeat(1, self.num_height_points), 
#                 self.height_points) + (self.robot_base_pos[0]).unsqueeze(1)
        
#         points += self.terrain.cfg.border_size
#         points = (points / self.terrain.cfg.horizontal_scale).long()
#         px = points[:, :, 0].view(-1)
#         py = points[:, :, 1].view(-1)
#         px = torch.clip(px, 0, self.height_samples.shape[0]-2)
#         py = torch.clip(py, 0, self.height_samples.shape[1]-2)
        
#         heights1 = self.height_samples[px, py]
#         heights2 = self.height_samples[px+1, py]
#         heights3 = self.height_samples[px, py+1]
#         heights = torch.min(heights1, heights2)
#         heights = torch.min(heights, heights3)
        
#         return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

#     # ================ CAMERA FUNCTIONS ================
#     def attach_camera(self, i, env_handle, actor_handle):
#         """Attach camera to the multi-robot system"""
#         if self.cfg.depth.use_camera:
#             config = self.cfg.depth
#             camera_props = gymapi.CameraProperties()
#             camera_props.width = config.original[0]
#             camera_props.height = config.original[1]
#             camera_props.enable_tensors = True
#             camera_props.horizontal_fov = config.horizontal_fov

#             camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
#             self.cam_handles.append(camera_handle)

#             local_transform = gymapi.Transform()
#             local_transform.p = gymapi.Vec3(*config.position)
#             local_transform.r = gymapi.Quat.from_euler_zyx(0, np.radians(config.angle[0]), 0)
            
#             # Attach to the main payload or robot 0
#             root_handle = self.gym.get_actor_root_rigid_body_handle(env_handle, actor_handle)
#             self.gym.attach_camera_to_body(camera_handle, env_handle, root_handle, 
#                                          local_transform, gymapi.FOLLOW_TRANSFORM)

#     def update_depth_buffer(self):
#         """Update depth camera buffer"""
#         if not self.cfg.depth.use_camera or self.global_counter % self.cfg.depth.update_interval != 0:
#             return
        
#         self.gym.step_graphics(self.sim)
#         self.gym.render_all_camera_sensors(self.sim)
#         self.gym.start_access_image_tensors(self.sim)

#         for i in range(self.num_envs):
#             depth_image_ = self.gym.get_camera_image_gpu_tensor(
#                 self.sim, self.envs[i], self.cam_handles[i], gymapi.IMAGE_DEPTH)
#             depth_image = gymtorch.wrap_tensor(depth_image_)
#             depth_image = self.process_depth_image(depth_image, i)

#             if (self.episode_length_buf <= 1)[i]:
#                 self.depth_buffer[i] = torch.stack([depth_image] * self.cfg.depth.buffer_len, dim=0)
#             else:
#                 self.depth_buffer[i] = torch.cat([
#                     self.depth_buffer[i, 1:], depth_image.to(self.device).unsqueeze(0)], dim=0)
        
#         self.gym.end_access_image_tensors(self.sim)

#     def process_depth_image(self, depth_image, env_id):
#         """Process depth image with noise and normalization"""
#         depth_image = self.crop_depth_image(depth_image)
#         depth_image += self.cfg.depth.dis_noise * 2 * (torch.rand(1)-0.5)[0]
#         depth_image = torch.clip(depth_image, -self.cfg.depth.far_clip, -self.cfg.depth.near_clip)
#         depth_image = self.resize_transform(depth_image[None, :]).squeeze()
#         depth_image = self.normalize_depth_image(depth_image)
#         return depth_image

#     def crop_depth_image(self, depth_image):
#         """Crop depth image"""
#         return depth_image[:-2, 4:-4]

#     def normalize_depth_image(self, depth_image):
#         """Normalize depth image"""
#         depth_image = depth_image * -1
#         depth_image = (depth_image - self.cfg.depth.near_clip) / (self.cfg.depth.far_clip - self.cfg.depth.near_clip) - 0.5
#         return depth_image

#     def set_camera(self, position, lookat):
#         """Set camera position and direction"""
#         cam_pos = gymapi.Vec3(position[0], position[1], position[2])
#         cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
#         self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

#     # ================ CURRICULUM FUNCTIONS ================
#     def _update_terrain_curriculum(self, env_ids):
#         """Update terrain curriculum for multi-robot"""
#         if not self.init_done:
#             return
        
#         # Use robot 0 for distance calculation
#         distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
#         move_up = distance > self.terrain.env_length / 2
#         move_down = (distance < torch.norm(self.robot_commands[0][env_ids, :2], dim=1) * 
#                     self.max_episode_length_s * 0.5) * ~move_up
        
#         self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
#         self.terrain_levels[env_ids] = torch.where(
#             self.terrain_levels[env_ids] >= self.max_terrain_level,
#             torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
#             torch.clip(self.terrain_levels[env_ids], 0))
        
#         self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]


#     def _update_command_curriculum(self, env_ids):
#         """Update command curriculum for multi-robot"""
#         if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]:
#             self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.1, 
#                                                          -self.cfg.commands.max_backward_curriculum, 0.)
#             self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.1, 
#                                                          0., self.cfg.commands.max_forward_curriculum)
#             self.command_ranges["lin_vel_y"][0] = np.clip(self.command_ranges["lin_vel_y"][0] - 0.1, 
#                                                          -self.cfg.commands.max_lat_curriculum, 0.)
#             self.command_ranges["lin_vel_y"][1] = np.clip(self.command_ranges["lin_vel_y"][1] + 0.1, 
#                                                          0., self.cfg.commands.max_lat_curriculum)
            
#     def _update_targetpos_curriculum(self):
#         """Update target position curriculum based on success rate"""
#         if self.target_range < self.cfg.targetpos.max_curriculum:
#             self.target_range += 0.2
#         return self.target_range #Updated target range is returned for logging purposes

#     # ================ UTILITY FUNCTIONS ================
#     def reindex(self,tensor):
#         #sim2real purpose
#         return tensor[:,[3,4,5,0,1,2,9,10,11,6,7,8]]
    
#     def reindex_feet(self, tensor):
#         """Reindex feet (FR, FL, RR, RL -> FL, FR, RL, RR)"""
#         return tensor[:, [1, 0, 3, 2]]

#     def _draw_debug_vis(self):
#         """Draw debug visualizations"""
#         if not self.terrain.cfg.measure_heights:
#             return
#         self.gym.clear_lines(self.viewer)
#         self.gym.refresh_rigid_body_state_tensor(self.sim)
        
#         # Use robot 0 for debug visualization
#         sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
#         for i in range(self.num_envs):
#             base_pos = (self.root_states[i, :3]).cpu().numpy()
#             heights = self.measured_heights[i].cpu().numpy()
#             height_points = quat_apply_yaw(self.robot_base_quat[0][i].repeat(heights.shape[0]), 
#                                          self.height_points[i]).cpu().numpy()
#             for j in range(heights.shape[0]):
#                 x = height_points[j, 0] + base_pos[0]
#                 y = height_points[j, 1] + base_pos[1]
#                 z = heights[j]
#                 sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
#                 gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
        
#         # Draw depth image if enabled
#         if self.cfg.depth.use_camera:
#             window_name = "Depth Image"
#             cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
#             cv2.imshow("Depth Image", self.depth_buffer[self.lookat_id, -1].cpu().numpy() + 0.5)
#             cv2.waitKey(1)

#     def reset(self):
#         """Reset all environments"""
#         self.reset_idx(torch.arange(self.num_envs, device=self.device))
#         obs_dict, _, _, _, _, _, _, _ = self.step({
#             0: torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False),
#             1: torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False)
#         })
#         return obs_dict

    

#     # ================ BASE CLASS OVERRIDES ================
#     def create_sim(self):
#         """Create simulation, terrain and environments"""
#         self.up_axis_idx = 2
#         if self.cfg.depth.use_camera:
#             self.graphics_device_id = self.sim_device_id
#         self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        
#         mesh_type = self.cfg.terrain.mesh_type
#         if mesh_type in ['heightfield', 'trimesh']:
#             self.terrain = Terrain(self.cfg.terrain, self.num_envs)
#         if mesh_type == 'plane':
#             self._create_ground_plane()
#         elif mesh_type == 'heightfield':
#             self._create_heightfield()
#         elif mesh_type == 'trimesh':
#             self._create_trimesh()
#         elif mesh_type is not None:
#             raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        
#         self._create_envs()

#     def _create_ground_plane(self):
#         """Create ground plane"""
#         plane_params = gymapi.PlaneParams()
#         plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
#         plane_params.static_friction = self.cfg.terrain.static_friction
#         plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
#         plane_params.restitution = self.cfg.terrain.restitution
#         self.gym.add_ground(self.sim, plane_params)

#     def _create_heightfield(self):
#         """Create heightfield terrain"""
#         hf_params = gymapi.HeightFieldProperties()
#         hf_params.column_scale = self.terrain.horizontal_scale
#         hf_params.row_scale = self.terrain.horizontal_scale
#         hf_params.vertical_scale = self.terrain.vertical_scale
#         hf_params.nbRows = self.terrain.tot_cols
#         hf_params.nbColumns = self.terrain.tot_rows
#         hf_params.transform.p.x = -self.terrain.border_size
#         hf_params.transform.p.y = -self.terrain.border_size
#         hf_params.transform.p.z = 0.0
#         hf_params.static_friction = self.cfg.terrain.static_friction
#         hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
#         hf_params.restitution = self.cfg.terrain.restitution

#         self.gym.add_heightfield(self.sim, self.terrain.heightsamples, hf_params)
#         self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

#     def _create_trimesh(self):
#         """Create trimesh terrain"""
#         tm_params = gymapi.TriangleMeshParams()
#         tm_params.nb_vertices = self.terrain.vertices.shape[0]
#         tm_params.nb_triangles = self.terrain.triangles.shape[0]
#         tm_params.transform.p.x = -self.terrain.cfg.border_size
#         tm_params.transform.p.y = -self.terrain.cfg.border_size
#         tm_params.transform.p.z = 0.0
#         tm_params.static_friction = self.cfg.terrain.static_friction
#         tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
#         tm_params.restitution = self.cfg.terrain.restitution
#         self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), 
#                                  self.terrain.triangles.flatten(order='C'), tm_params)
#         self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

#     # ================ ADDITIONAL REWARD/COST FUNCTIONS ================
#     # Add any additional reward/cost functions from single-robot environment here
#     # following the same multi-robot averaging pattern

#     def _reward_base_height(self):
#         """Penalize base height away from target - average across robots"""
#         base_heights = []
#         for robot_id in range(self.num_robots_per_env):
#             base_height = self._get_base_heights_for_robot(robot_id)
#             base_heights.append(torch.square(base_height - self.cfg.rewards.base_height_target))
        
#         return torch.mean(torch.stack(base_heights), dim=0)

#     def _get_base_heights_for_robot(self, robot_id):
#         """Get base height for a specific robot relative to terrain"""
#         if self.cfg.terrain.mesh_type == 'plane':
#             return self.robot_base_pos[robot_id][:, 2].clone()
        
#         # Simplified implementation - use robot's base position z-coordinate
#         return self.robot_base_pos[robot_id][:, 2]

#     def _reward_powers(self):
#         """Penalize power consumption - average across robots"""
#         powers = []
#         for robot_id in range(self.num_robots_per_env):
#             powers.append(torch.sum(torch.abs(self.robot_torques[robot_id]) * 
#                                   torch.abs(self.robot_dof_vel[robot_id]), dim=1))
        
#         return torch.mean(torch.stack(powers), dim=0)

#     # Add more reward/cost functions as needed from single-robot environment...



#     # ================ REWARD & COST FUNCTIONS ================

#     def _prepare_reward_function(self):
#         """Prepare reward functions for multi-robot setup"""

#         # remove zero scales + multiply non-zero ones by dt
#         for key in list(self.reward_scales.keys()):
#             scale = self.reward_scales[key]
#             if scale == 0:
#                 self.reward_scales.pop(key) 
#             else:
#                 self.reward_scales[key] *= self.dt
        
#         # prepare list of functions
#         self.reward_functions = []
#         self.reward_names = []
#         self.highrew_functions = []
#         self.highrew_names = []
        
#         for name, scale in self.reward_scales.items():
#             if name == "termination":
#                 continue
            
#             reward_func_name = '_reward_' + name
            
#             # Check if the reward function exists
#             if hasattr(self, reward_func_name):
#                 self.reward_names.append(name)
#                 self.reward_functions.append(getattr(self, reward_func_name))

#             else:  ## Just done for now so that the low level rewards runs during test... need to complete the missing reward functions later
#                 print(f"Warning: Reward function '{reward_func_name}' not found. Skipping.")  
#                 # Create a dummy function that returns zeros
#                 setattr(self, reward_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
#                 self.reward_names.append(name)
#                 self.reward_functions.append(getattr(self, reward_func_name))
        
#         for name, scale in self.highrew_scales.items():
#             highrew_func_name = '_highrew_'+ name
#             self.highrew_names.append(name)
#             self.highrew_functions.append(getattr(self, highrew_func_name))

#         # reward episode sums
#         self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
#                             for name in self.reward_scales.keys()}

#         ## Creating similar episode wise buffer for high level rewards 
#         self.highrew_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
#                             for name in self.highrew_scales.keys()}


#     ## Not used currently but keeping it just in case
#     def _prepare_cost_function(self):
#         """Prepare cost functions for multi-robot setup"""
#         # remove zero scales
#         for key in list(self.cost_scales.keys()):
#             scale = self.cost_scales[key]
#             if scale == 0:
#                 self.cost_scales.pop(key) 

#         self.cost_functions = []
#         self.cost_names = []
#         self.cost_k_values = []
#         self.cost_d_values_tensor = []

#         for name, scale in self.cost_scales.items():
#             cost_func_name = '_cost_' + name
            
#             # Check if the cost function exists
#             if hasattr(self, cost_func_name):
#                 self.cost_names.append(name)
#                 self.cost_functions.append(getattr(self, cost_func_name))
#                 self.cost_k_values.append(float(scale))
#                 print(f"✓ Loaded cost function: {cost_func_name}")
#             else:
#                 print(f"⚠ Warning: Cost function '{cost_func_name}' not found. Skipping.")
#                 # Create a dummy function that returns zeros
#                 setattr(self, cost_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
#                 self.cost_names.append(name)
#                 self.cost_functions.append(getattr(self, cost_func_name))
#                 self.cost_k_values.append(float(scale))

#         # Handle cost d values
#         for name, value in self.cost_d_values.items():
#             cost_func_name = '_cost_' + name
#             if hasattr(self, cost_func_name):
#                 self.cost_d_values_tensor.append(float(value))
#                 print(f"✓ Loaded cost d-value for: {cost_func_name}")
#             else:
#                 print(f"⚠ Warning: Cost function '{cost_func_name}' for d-value not found. Using default.")
#                 self.cost_d_values_tensor.append(float(value))

#         self.cost_k_values = torch.FloatTensor(self.cost_k_values).view(1,-1).to(self.device)
#         self.cost_d_values_tensor = torch.FloatTensor(self.cost_d_values_tensor).view(1,1,-1).to(self.device)

#         self.cost_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
#                                 for name in self.cost_scales.keys()}

#     def compute_reward(self):
#         """Compute rewards for multi-robot system"""
#         self.rew_buf[:] = 0.
#         for i in range(len(self.reward_functions)):
#             name = self.reward_names[i]
#             rew = self.reward_functions[i]() * self.reward_scales[name]
#             self.rew_buf += rew
#             self.episode_sums[name] += rew
        
#         if self.cfg.rewards.only_positive_rewards:
#             self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        
#         if "termination" in self.reward_scales:
#             rew = self._reward_termination() * self.reward_scales["termination"]
#             self.rew_buf += rew
#             self.episode_sums["termination"] += rew
    



#     def compute_cost(self):
#         """Compute costs for multi-robot system"""
#         self.cost_buf[:] = 0
#         for i in range(len(self.cost_functions)):
#             name = self.cost_names[i]
#             cost = self.cost_functions[i]() * self.dt
#             self.cost_buf[:, i] += cost
#             self.cost_episode_sums[name] += cost
#     """
#     def check_termination(self):
#         #Check termination conditions for multi-robot system
#         self.reset_buf = torch.any(
#             torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
#             dim=1)
#         self.time_out_buf = self.episode_length_buf > self.max_episode_length
#         self.reset_buf |= self.time_out_buf

#     """