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
        self.num_highobs = self.cfg.env.num_highobs
        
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
        self.stability_time_threshold = 0.1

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
        self.num_scan = self.cfg.env.n_scan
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
                max_init_level = self.cfg.terrain.num_rows - 1   ## if terrain curriculum is disabled, we want to sample from all the terrain levels right away
            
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

    # ================ INIT BUFFERS ================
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
        self.n_scan = self.cfg.env.n_scan
        print(f"\nInitializing buffers...")
        print(f"  DOF shape: {self.dof_state.shape}")
        print(f"  DOF pos shape: {self.dof_pos.shape}")
        print(f"  Rigid body states shape: {self.rigid_body_states.shape}")

        # Target Position
        self.target_range = self.cfg.targetpos.range

        ## Also keeping per env target range for environment wise curriculum update rather than global curriculum update
        self.env_target_range = torch.ones(self.num_envs, device=self.device)* self.cfg.targetpos.range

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
        self.last_payload_dist = torch.zeros(self.num_envs, device=self.device)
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
        self.smoothed_commands = {}

        ## For target pos in robot frame
        self.target_pos_robot = {}
        for robot_id in range(self.num_robots_per_env):
            self.target_pos_robot[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
            self.robot_partner_pos[robot_id] = torch.zeros(self.num_envs, 3, device=self.device)
            self.smoothed_commands[robot_id] = torch.zeros(self.num_envs, 4, device = self.device)
        
        # Domain randomization buffers (per robot)
        self.robot_motor_strength = {}
        self.robot_kp_factor = {}
        self.robot_kd_factor = {}
        self.robot_lag_buffer = {}
        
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
        
        for robot_id in range(self.num_robots_per_env):
            obs_size = self.cfg.env.n_proprio  ## set to 45
            high_obs_size = self.num_highobs  # 3D vectors pointed to the target and carrier
            self.robot_low_obs_buf[robot_id] = torch.zeros(self.num_envs, 45, device=self.device)
            self.robot_high_obs_buf[robot_id] = torch.zeros(self.num_envs, self.num_highobs-self.num_scan, device=self.device)
            
            if self.cfg.env.history_encoding:
                self.robot_low_obs_history_buf[robot_id] = torch.zeros(
                    self.num_envs, self.cfg.env.history_len, 45,
                    device=self.device)
                
                self.robot_high_obs_history_buf[robot_id] = torch.zeros(
                    self.num_envs, self.cfg.env.history_len, self.num_highobs-self.n_scan,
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
        
        # Height points
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.base_height_points = self._init_base_height_points()
        
        self.measured_heights = {}
        self.feet_heights = 0
        
        # Commands scale
        self.commands_scale = torch.tensor(
            [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
            device=self.device, requires_grad=False)
        
        # Phase tracking (for gait rewards) + heights measured
        self.robot_phase = {}
        self.robot_phase_time = {}
        self.robot_scan_buf = {}
        for robot_id in range(self.num_robots_per_env):
            self.robot_phase[robot_id] = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
            self.robot_phase_time[robot_id] = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device)
            self.robot_scan_buf[robot_id] = torch.zeros(self.num_envs, self.n_scan, device=self.device)
        
        self.frequency = 2.0
        self.trot_gait = torch.zeros(1, 4, dtype=torch.float, device=self.device)
        self.trot_gait[:, 0] = torch.pi
        self.trot_gait[:, -1] = torch.pi

        self.success_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) #Success Boolean Tensor buf
        # self.success_count_buf = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device) #Success Count Tensor buf
        self.success_counter = SuccessMeter(n_envs=self.num_envs, window=100, device=self.device)
        self.position_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.stability_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        self.commands = self.robot_commands[0]  # Alias for easier access in rewards and observations for base_env render() function

        # Computed once, reused every step:
        pts_x = torch.tensor(
            self.cfg.terrain.measured_points_x, device=self.device)
        pts_y = torch.tensor(
            self.cfg.terrain.measured_points_y, device=self.device)
        grid_x, grid_y = torch.meshgrid(pts_x, pts_y)

        distances = torch.sqrt(
            grid_x.flatten()**2 + grid_y.flatten()**2)
        self.scan_distance_weights = 1.0 / (distances + 0.1)
        self.scan_distance_weights = (
            self.scan_distance_weights / 
            self.scan_distance_weights.sum()) 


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

                ## Update high action history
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
                
        return self.robot_low_obs_buf, None, self.rew_buf, self.cost_buf, self.reset_buf, self.extras, self.robot_high_obs_buf, self.highrew_buf
        
    def _smooth_commands(self, robot_id, new_commands, alpha=0.3):
        self.smoothed_commands[robot_id] = (
            alpha * new_commands + 
            (1 - alpha) * self.smoothed_commands[robot_id]
        )
        return self.smoothed_commands[robot_id]
    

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
        
        # Update heading commands if enabled
        if self.cfg.commands.heading_command:
            for robot_id in range(self.num_robots_per_env):
                forward = quat_apply(self.robot_base_quat[robot_id], self.forward_vec)
                heading = torch.atan2(forward[:, 1], forward[:, 0])
                self.robot_commands[robot_id][:, 2] = torch.clip(
                    0.5 * wrap_to_pi(self.robot_commands[robot_id][:, 3] - heading), -1., 1.)
        
        # Measure heights if enabled
        if self.cfg.terrain.measure_heights:
            for robot_id in range(self.num_robots_per_env):
                self.measured_heights[robot_id] = self._get_heights(robot_id=robot_id)
        
        # Push robots (domain randomization)
        if self.cfg.domain_rand.push_robots and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()
        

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

            ## Preparing the scan observations (added for obstacle avoidance based works)
            if self.cfg.terrain.measure_heights:
                heights = torch.clip(
                    self.robot_base_pos[robot_id][:, 2].unsqueeze(1) - 0.5 - 
                    self.measured_heights[robot_id],  # measured around each robot
                    -1, 1.) * self.obs_scales.height_measurements
                height_threshold = -0.5
                self.heights_binary = (heights < height_threshold).float() # * self.reward_mask.unsqueeze(0)
                obstacle_signal = self.heights_binary
            else:
                obstacle_signal = torch.zeros(self.num_envs, self.n_scan, device=self.device)  
            
            self.robot_scan_buf[robot_id] = obstacle_signal  ## [num_envs, 35]

            #=================================================================================
            
            own_condition = self._get_robot_condition(robot_id)          # [num_envs, 5]
            high_obs_buf = torch.cat((
                self.robot_base_lin_vel[robot_id] * self.obs_scales.lin_vel,        # 3
                self.robot_base_ang_vel[robot_id] * self.obs_scales.ang_vel,       # 3
                self.robot_projected_gravity[robot_id],                            # 3
                self.target_pos_robot[robot_id], # Pointing from the robot to the target position
                self.robot_carrier_pos[robot_id],
                self.robot_high_action_history_buf[robot_id][:, -1],             # 3 command velocities
                own_condition,
            ), dim = -1)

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

            # Final observation (additiion of history and scan informaton)
            self.robot_low_obs_buf[robot_id] = torch.cat([obs_buf, self.robot_low_obs_history_buf[robot_id].view(self.num_envs, -1)], dim=-1)
            self.robot_high_obs_buf[robot_id] = torch.cat([high_obs_buf, self.robot_scan_buf[robot_id], self.robot_high_obs_history_buf[robot_id].view(self.num_envs, -1)], dim=-1)

            #print(f'obs_buf: {self.robot_low_obs_buf[robot_id].shape}')
            #print(f'his_buf: {self.robot_high_obs_buf[robot_id].shape}')

            
    # Per robot condition signals: These includes things like vel_tracking errors, foot contact ratio, tilt severity, etc. that can be used for reward shaping or auxiliary tasks
    def _get_robot_condition(self, robot_id):
        """Just 4 scalar conditions per robots for now
           1. Velocity tracking error (normalized by command scale): This measures how well the robot's actual velocity matches the commanded velocity, normalized by the magnitude of the command. A high error indicates the robot is struggling to follow commands, which could be due to instability or insufficient control authority.
           2. Foot contact ratio: This is the ratio of feet in contact with the ground. A low contact ratio indicates the robot is losing footing, which is a sign of instability.
           3. Tilt severity from projected gravity: This measures how much the robot is tilting
           4. Angular velocity magnitude (normalized): High angular velocity, especially in the roll and pitch axes, can indicate that the robot is destabilizing or falling. Normalizing it helps to keep this signal in a consistent range for reward shaping or auxiliary tasks.
        """
        
        # 1. Velocity tracking error (normalized by command scale)
        cmd_vel = self.robot_commands[robot_id][:, :2]  # [num_envs, 2]
        actual_vel = self.robot_base_lin_vel[robot_id][:, :2]
        tracking_error = torch.norm(cmd_vel - actual_vel, dim=1) / (
            torch.norm(cmd_vel, dim=1) + 1e-6)  # relative error [0, inf], clip to [0,1]
        tracking_error = torch.clamp(tracking_error, 0.0, 1.0)

        # 2. Foot contact ratio
        contact_ratio = self.robot_contact_filt[robot_id].float().mean(dim=1)  # [0,1]

        # 3. Tilt severity from projected gravity
        tilt = 1.0 - torch.abs(self.robot_projected_gravity[robot_id][:, 2])  # 0=upright, 1=fallen

        # 4. Angular velocity magnitude (normalized)
        ang_instability = torch.clamp(
            torch.norm(self.robot_base_ang_vel[robot_id][:, :2], dim=1) / 2.0, 
            0.0, 1.0)  # normalize by 2 rad/s

        return torch.stack([
            tracking_error,   # high = robot struggling to follow commands
            contact_ratio,    # low = robot losing footing
            tilt,             # high = robot tilting badly
            ang_instability   # high = robot destabilizing
        ], dim=1)  # [num_envs, 4]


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

        obs_full = self.robot_high_obs_buf[robot_id] 

        # Split
        current_obs = obs_full[:, :self.num_highobs]  # Current both numProp and num_scan
        history_obs_flat = obs_full[:, self.num_highobs:]  # Flattened history
        history_obs_3d = history_obs_flat.view(-1, self.cfg.env.history_len, self.num_highobs-self.n_scan)  # Reshape

        return obs_full, current_obs, history_obs_3d


    # ================ REWARD & COST FUNCTIONS ================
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
                print(f" Loaded cost function: {cost_func_name}")
            else:
                print(f" Warning: Cost function '{cost_func_name}' not found. Skipping.")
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
                print(f"Loaded cost d-value for: {cost_func_name}")
            else:
                print(f"Warning: Cost function '{cost_func_name}' for d-value not found. Using default.")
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


### ================ Termination check, Obstacle collision to wall check, and Success check functions ================
    def check_termination(self):
        """Check termination conditions for multi-robot system"""
        self.reset_buf = torch.any(
            torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
            dim=1)
        
        if self.cfg.terrain.obstacles:
            obstacle_collision = self._check_obstacle_collision()
            self.reset_buf |= obstacle_collision

        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= self.time_out_buf
        self.reset_buf |= self.success_buf
        # Update success rate
        self.success_counter.update(term_mask=self.reset_buf, success_mask=self.success_buf)

    def _check_obstacle_collision(self):
        """Vectorized bbox collision"""
        collision = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device)
        
        if self.obstacle_bounds_tensor is None or \
        len(self.obstacle_bounds_tensor) == 0:
            return collision
        
        def check_bbox_vectorized(world_x, world_y, margin_m=0.1):
            """
            Shapes:
            world_x: [num_envs]
            world_y: [num_envs]
            obstacle_bounds_tensor: [num_obstacles, 4]
            """
            px = ((world_x + self.terrain.cfg.border_size) /
                self.terrain.cfg.horizontal_scale).long()  # [num_envs]
            py = ((world_y + self.terrain.cfg.border_size) /
                self.terrain.cfg.horizontal_scale).long()  # [num_envs]
            
            margin_px = int(margin_m / self.terrain.cfg.horizontal_scale)
            px_exp = px.unsqueeze(1)   # [num_envs, 1]
            py_exp = py.unsqueeze(1)   
            
            obs = self.obstacle_bounds_tensor.unsqueeze(0)  # [1, num_obstacles, 4]
            
            x_start = obs[:, :, 0] 
            x_end   = obs[:, :, 1]  
            y_start = obs[:, :, 2]  
            y_end   = obs[:, :, 3]  
            
            ## Check if the point is within the bounding box of any obstacle, considering the margin.
            ## This is done by checking if the x and y coordinates are within the start and end bounds of the obstacle, expanded by the margin.
            ## Margin is added to create a buffer zone around the obstacle.

            in_x = (px_exp >= x_start - margin_px) & \
                (px_exp <= x_end   + margin_px)
            in_y = (py_exp >= y_start - margin_px) & \
                (py_exp <= y_end   + margin_px)
            
            # Any obstacle collision per env:  # [num_envs, num_obstacles] → [num_envs]
            inside = (in_x & in_y).any(dim=1)
            
            return inside
        
        # Checking robots 
        for robot_id in range(self.num_robots_per_env):
            rx = self.robot_base_pos[robot_id][:, 0]
            ry = self.robot_base_pos[robot_id][:, 1]
            collision |= check_bbox_vectorized(rx, ry, margin_m=0.1)
        
        # Checking payload 
        collision |= check_bbox_vectorized(
            self.root_states[:, 0],
            self.root_states[:, 1],
            margin_m=0.2)
        
        ### Just a debug print to see how many collisions are happening. 
        if self.common_step_counter % 500 == 0:
            n = collision.sum().item()
            if n > 0:
                print(f"Bbox collisions: {n}/{self.num_envs}")
        
        return collision
    

    def check_success(self):
        """Check if the task is successful"""
        payload_pos = self.root_states[:, 0:2]
        payload_vel = self.root_states[:, 7:9]
        target_pos = self.command_target_world[:, 0:2]
        payload_speed = torch.norm(payload_vel, dim=1)
        
        ## First we check positiion, is it close to target or not.
        current_dist = torch.norm(target_pos - payload_pos, dim=1)
        position_ok = current_dist < 0.2  # can be changed for now 0.2 is set which is close enough

        ## Second we check stability. If a robot is standing upright then the projected gravity is on z-axis and close to -1.
        ## So when prohected gravity on z-axis is less than -0.85, we can say the robot is relatively upright. We check this for both robots to ensure the payload is stably supported.
        upright_0 = self.robot_projected_gravity[0][:, 2]  < -0.85
        upright_1 = self.robot_projected_gravity[1][:, 2] < -0.85
        stability_ok = upright_0 & upright_1

        # Ang vel is the one which makes the robot unstable, so we check if the ang vel in xy plane is small enough to be considered stable. This is also checked for both robots.
        ang_vel_0 = torch.norm(self.robot_base_ang_vel[0][:, :2], dim=1) < 1.0
        ang_vel_1 = torch.norm(self.robot_base_ang_vel[1][:, :2], dim=1) < 1.0
        stable_motion = ang_vel_0 & ang_vel_1
        
        # Contact forces is not in use but the logic was that if contact force was too high we don't consider ita success
        ## This was supposed to act as a stability indicator as well
        max_contact = torch.max(self.contact_forces.view(self.num_envs, -1), dim=1)[0]
        no_crash = max_contact < 1000.0  # Not hitting too hard


        ## Checking payload speedd as well
        speed_ok = payload_speed < 0.3  # Not moving too fast, which could indicate instability

        ## Updating stability timer: WE check how long the robot has been in a stable condition. 
        # If it's stable and close to the target, we start counting. If it falls or moves away, we reset the timer. 
        # The success condition requires the robot to be stable for a certain duration (e.g., 0.2 seconds) while being close to the target.
        all_ok = stability_ok & stable_motion  #& no_crash
        self.stability_timer = torch.where(
            all_ok,
            self.stability_timer + self.dt,
            torch.zeros_like(self.stability_timer)
        )
        stable_long_enough = self.stability_timer > self.stability_time_threshold # Stable for 0.2 seconds

        self.success_buf = position_ok & stable_long_enough & speed_ok
        print(f'Current distance to target: {current_dist}')
        if torch.any(self.success_buf):
            print(f"Success achieved!")

    #===============================================================================================================================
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

    def _reward_torques(self):
        """Penalize high torques - average across robots"""
        torque_penalties = []
        for robot_id in range(self.num_robots_per_env):
            if self.robot_torques[robot_id].device != self.robot_torques[robot_id].device:
                self.robot_torques[robot_id] = self.robot_torques[robot_id].to(self.robot_torques[robot_id].device)
            torque_penalties.append(torch.sum(
                torch.square(self.robot_torques[robot_id]), dim=1))
        
        return torch.mean(torch.stack(torque_penalties), dim=0)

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
    


    def _highrew_navigation(self):
        payload_pos = self.root_states[:, 0:2]
        current_dist = torch.norm(self.command_target_world[:, 0:2] - payload_pos, dim=1)

        if not self.distance_initialized:
            self.last_payload_dist_nav = current_dist.clone()
            self.distance_initialized = True
            return torch.zeros((self.num_robots_per_env, self.num_envs), 
                            dtype=torch.float, device=self.device)
        # gamma = 0.99
        # progress = (self.last_payload_dist_nav - (gamma*current_dist))*10.0

        progress = (self.last_payload_dist_nav - current_dist)
        base_reward = torch.clamp(progress*50, min=0.0, max=3.0)
        proximity_reward = torch.exp(-current_dist.pow(2) / 0.2)

        # Compute average facing alignment across both robots
        alignments = []
        for robot_id in range(self.num_robots_per_env):
            robot_pos = self.robot_base_pos[robot_id][:, :2]
            to_target = self.command_target_world[:, :2] - robot_pos
            to_target = to_target / (torch.norm(to_target, dim=1, keepdim=True) + 1e-6)
            
            forward = quat_apply(self.robot_base_quat[robot_id], self.forward_vec)[:, :2]
            forward = forward / (torch.norm(forward, dim=1, keepdim=True) + 1e-6)
            
            alignment = torch.sum(to_target * forward, dim=1)  # [-1, 1]
            alignments.append(alignment)
        
        avg_alignment = torch.stack(alignments).mean(dim=0)  # [num_envs]
        
        # Gate: only give full navigation reward when facing target
        # alignment=1.0 → full reward, alignment=0.0 → no reward, alignment=-1 → no reward
        alignment_gate = torch.clamp(avg_alignment, min=0.0)  # [0, 1]
        
        gated_reward = base_reward * alignment_gate + proximity_reward * 2.0

        robot_reward = gated_reward.unsqueeze(0).repeat(   ## instead of gated_reward-> progress for potential based
            self.num_robots_per_env, 1) / self.num_robots_per_env
        self.last_payload_dist_nav = current_dist.clone()
        return robot_reward

    def _highrew_turn_to_target(self):
        rewards = []
        for robot_id in range(self.num_robots_per_env):
            robot_pos = self.robot_base_pos[robot_id][:, :2]
            to_target = self.command_target_world[:, :2] - robot_pos
            to_target = to_target / (torch.norm(to_target, dim=1, keepdim=True) + 1e-6)

            forward = quat_apply(self.robot_base_quat[robot_id], self.forward_vec)[:, :2]
            forward = forward / (torch.norm(forward, dim=1, keepdim=True) + 1e-6)

            alignment = torch.sum(to_target * forward, dim=1)  # [-1, 1]

            # No discontinuous gate that kills gradient
            reward = (alignment + 1.0) / 2.0  # [0, 1], 0=facing away, 1=facing target
            rewards.append(reward)

        return torch.stack(rewards, dim=0)
    
    def _highrew_success(self):
        base_reward = torch.where(
            self.success_buf,
            torch.tensor(1000.0, device=self.device),
            torch.tensor(0.0, device=self.device))  # [num_envs]

        # angular quality — not spinning at success 
        wz_0 = self.robot_base_ang_vel[0][:, 2]  
        wz_1 = self.robot_base_ang_vel[1][:, 2] 
        angular_quality = torch.exp(
            -((wz_0 + wz_1) / 2.0).pow(2) / 0.5)  

        # payload stability at success 
        payload_quat = self.root_states[:, 3:7]          
        payload_gravity = quat_apply(
            payload_quat, self.gravity_vec)              
        tilt = 1.0 + payload_gravity[:, 2]              
        payload_quality = torch.exp(-tilt.pow(2) / 0.5) 

        # speed matching at success 
        vel_0 = torch.norm(
            self.robot_base_lin_vel[0][:, :2], dim=1)   
        vel_1 = torch.norm(
            self.robot_base_lin_vel[1][:, :2], dim=1)  
        speed_match = torch.exp(
            -(vel_0 - vel_1).pow(2) / 0.1)             

        quality_score = (angular_quality * 0.4 +
                        payload_quality * 0.4 +
                        speed_match * 0.2)             

        quality_gate = torch.clamp(quality_score, min=0.5)

        total = base_reward * quality_gate             
        return total.unsqueeze(0).repeat(
            self.num_robots_per_env, 1)                 
    

    # def _highrew_success(self):
    #     """Reward only for QUALITY successes"""
    #     """+1000 if the task complete.
    #     Also computed based on the payload position only for now.

    #     ## Since the reward is once again based on target reaching the destination, the rewards if computed per robots will have same value per env.
    #     ## Modifying to match the shape (num_robots_per_env, num_envs) for consistency with other high-level rewards
    #     """
    #     # Base success reward (only if properly successful)
    #     base_reward = torch.where(self.success_buf, 
    #                             torch.tensor(800.0, device=self.device), 
    #                             torch.tensor(0.0, device=self.device))
        
    #     # Quality score at time of success --> This means that only full success is achieved if movement was high quality (These weren't in the first phase only added in second phase)
    #     angular_quality = torch.exp(-self.robot_base_ang_vel[0][:, :2].pow(2)/ 0.5) 
    #     payload_quality = torch.exp(-(1.0 + self.root_states[:, 3:7].norm(dim=1) - 1).pow(2) / 0.5)

    #     ## Also noticing velocity coordination at success: (This wasn't in first phase as well)
    #     vel_0 = torch.norm(self.robot_base_lin_vel[0][:, :2], dim=1)
    #     vel_1 = torch.norm(self.robot_base_lin_vel[1][:, :2], dim=1)
    #     speed_match = torch.exp(-(vel_0 - vel_1).pow(2) / 0.5)

    #     quality_score = angular_quality * 0.4 +  payload_quality*0.4 +  speed_match * 0.6
    #     quality_gate = torch.clamp(quality_score, min=0.5)  ## Minimum 50% success reward even with bad quality so that the agent can learn something from failures as well, but good quality can give up to 100% success reward
        
    #     # Total
    #     total_reward = base_reward * quality_gate


    #     ## Before addition of these quality gate the rewards sstructure the reward simply focused base_reward and not stability
        
    #     return total_reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)


    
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



    def _highrew_obstacle_avoidance(self):
        """Penalize being close to obstacles in direction of motion"""
        rewards = []
        
        for robot_id in range(self.num_robots_per_env):
            if self.cfg.terrain.measure_heights:
                heights = torch.clip(
                    self.robot_base_pos[robot_id][:, 2].unsqueeze(1) - 0.5 -
                    self.measured_heights[robot_id], -1, 1.)
                
                obstacle_mask = (heights < -0.3).float()
                
                # Velocity direction weighting
                vel = self.robot_base_lin_vel[robot_id]
                vel_norm = torch.norm(vel[:, :2], dim=1, keepdim=True) + 1e-6
                vel_dir = vel[:, :2] / vel_norm  # [num_envs, 2]
                
                # Scan point directions
                pts_x = torch.tensor(
                    self.cfg.terrain.measured_points_x, device=self.device)
                pts_y = torch.tensor(
                    self.cfg.terrain.measured_points_y, device=self.device)
                grid_x, grid_y = torch.meshgrid(pts_x, pts_y)
                scan_dirs = torch.stack([
                    grid_x.flatten(), grid_y.flatten()], dim=1)
                scan_dirs = scan_dirs / (
                    torch.norm(scan_dirs, dim=1, keepdim=True) + 1e-6)
                
                # Weight by velocity direction
                alignment = torch.mm(vel_dir, scan_dirs.T)  # [num_envs, n_scan]
                dir_weight = torch.clamp(alignment, min=0.0)
                
                # Speed weight — stationary robots don't need avoidance
                speed = torch.norm(vel[:, :2], dim=1)
                speed_weight = torch.clamp((speed / 0.3) ** 2, 0.0, 1.0)
                
                # Weighted obstacle density
                weighted = (obstacle_mask * dir_weight).sum(dim=1)
                weight_sum = dir_weight.sum(dim=1) + 1e-6
                obstacle_density = weighted / weight_sum
                
                # Reward = 1 when clear, 0 when blocked ahead
                avoidance_reward = 1.0 - obstacle_density * speed_weight
                rewards.append(avoidance_reward)
            else:
                rewards.append(torch.ones(self.num_envs, device=self.device))
        
        return torch.stack(rewards, dim=0)



    def _highrew_collision_penalty(self):
        """Use height map instead of contact forces"""
        rewards = []
        
        for robot_id in range(self.num_robots_per_env):
            robot_x = self.robot_base_pos[robot_id][:, 0]
            robot_y = self.robot_base_pos[robot_id][:, 1]
            
            px = ((robot_x + self.terrain.cfg.border_size) /
                self.terrain.cfg.horizontal_scale).long()
            py = ((robot_y + self.terrain.cfg.border_size) /
                self.terrain.cfg.horizontal_scale).long()
            
            px = torch.clip(px, 0, self.height_samples.shape[0] - 1)
            py = torch.clip(py, 0, self.height_samples.shape[1] - 1)
            
            raw_height = self.height_samples[px, py]
            
            # 1 = inside obstacle, 0 = clear
            collision = (raw_height > 500).float()
            reward = 1.0 - collision
            rewards.append(reward)
        
        return torch.stack(rewards, dim=0)

    def _highrew_path_smoothness(self):
        """
        The idea behind this is that if we have robots moving towards target and suddenly the robots tries changing the course drastically, it is likely a reaction to hitting an obstacle. 
        So we want to penalize sudden direction changes in the command inputs as a proxy for obstacle collisions and encourage smoother paths.
        
        This is also to ensure that the commands are not changing too quickly because the low level controller during training had commands resampled every 25 steps or so of resampling time
        Just kept here but may or may not be used in the final version
        """

        rewards = []
        for robot_id in range(self.num_robots_per_env):
            # Current vs previous command direction
            curr_cmd = self.robot_commands[robot_id][:, :2]
            prev_cmd = self.robot_high_action_history_buf[robot_id][:, -1, :2]
            
            # Sudden change = hit obstacle and reacted
            cmd_change = torch.norm(curr_cmd - prev_cmd, dim=1)
            smoothness = torch.exp(-cmd_change.pow(2) / 0.5)
            rewards.append(smoothness)
        
        return torch.stack(rewards, dim=0)

    def _highrew_termination(self):
        """termination penalty"""
        return torch.full((self.num_robots_per_env, self.num_envs), 0, dtype=torch.float)
    

    def _highrew_lateral_penalty(self):
        """Penalize large lateral (vy) commands relative to forward (vx)
           This was in response to robots moving sideways a lot which is not ideal for navigation and can be a sign of instability.
           With this reward, if the robot is commanding a lot of lateral movement compared to forward movement, it will get penalized. 
        """
        rewards = []
        for robot_id in range(self.num_robots_per_env):
            vx = self.robot_commands[robot_id][:, 0].abs()
            vy = self.robot_commands[robot_id][:, 1].abs()
            # Penalize when lateral is dominant
            lateral_ratio = vy / (vx + vy + 1e-6)  # [0, 1], 1=pure sideways
            reward = 1.0 - lateral_ratio             # [0, 1], 1=pure forward
            rewards.append(reward)
        return torch.stack(rewards, dim=0)

    def _highrew_direction_to_target(self):
        '''Reward facing direction towards target — encourages orienting the payload correctly for navigation'''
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
        
        ## More importnat when far away.. scaling by distance
        dist_0 = torch.norm(to_target_0, dim=1)
        dist_1 = torch.norm(to_target_1, dim=1)
        dist_weight_0 = torch.clamp(dist_0 / 2.0, 0.0, 1.0)
        dist_weight_1 = torch.clamp(dist_1 / 2.0, 0.0, 1.0)

        reward_0 = reward_0 * (0.5 + dist_weight_0 * 0.5)
        reward_1 = reward_1 * (0.5 + dist_weight_1 * 0.5)

        robot_reward = torch.stack([reward_0, reward_1], dim=0)
        return robot_reward.to(self.device)

    def _highrew_efficient_navigation(self):
        """Reward payload movement efficiency
        This is what we care because we want the payload speed to be efficient not rushed 
        """
        
        # Payload Movement in world frame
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
        
        ## If far,we want to move a bit faster faster. If close, want to slow down for precision.
        ## But keeping it in ranges like max speed is 0.15 and min speed is 0.05 
        ## Discrete for now.. But potential for smooth shaping by making it continuous based on distance to target
        desired_speed = torch.where(
            dist_to_target > 2.0,
            torch.ones_like(dist_to_target) * 0.3,  # far field: maximal 0.3m/s (lower speed to preserve stability over faster movement)
            torch.where(
                dist_to_target > 0.5,
                torch.ones_like(dist_to_target) * 0.15,  # mid field: moderate speed for efficient movement,
                torch.ones_like(dist_to_target) * 0.05   # near field: slow down for precision
            )
        )
        ## This is to measure how much of the difference there is between our desired and our current speed towards target
        ## The reward will be higher when the speed toward target is close to the desired speed, and will decrease as the error increases. 
        # The two different sigma values in the exponential function allow for a sharper penalty when the error is small (encouraging precision) and a softer penalty when the error is larger (allowing for some flexibility in speed).
        speed_error = (speed_toward_target - desired_speed).abs()
        speed_reward = torch.where(speed_error > 0.0, torch.exp(-speed_error**2 / 0.1), torch.exp(-speed_error**2 / 0.3))
        efficiency = speed_toward_target / (payload_speed + 1e-6)  # 1 = perfect, 0 = wasted motion
        efficiency = torch.clamp(efficiency, min=0)  # Only positive
        
        # This rewards:
        # - Moving at right speed
        # - Moving directly toward target (not sideways)
        total_reward = speed_reward * efficiency

        # Zero reward when already at target — removes conflict with stability timer.
        ## Because when already at target, we don't care about efficiency anymore and just want to be stable. So we can set the reward to 0 to avoid conflicting incentives.
        at_target = (dist_to_target < 0.2).float()
        total_reward = total_reward * (1.0 - at_target)
        
        #Small progress bonus
        ## This is to encourage consistent progress even if not perfectly efficient yet, and to help guide the learning in the right direction. 
        # The bonus is scaled by how much progress was made since last step, with a cap to prevent it from dominating the reward.
        if hasattr(self, 'last_payload_dist_eff'):
            progress = self.last_payload_dist_eff - dist_to_target
            progress_bonus = torch.clamp(progress * 2.0, min=0, max=0.2)
            total_reward = total_reward * (1.0 + progress_bonus)
            # total_reward *= (1.0 + torch.clamp(progress * 2.0, min=0))
        

        self.last_payload_dist_eff = dist_to_target.clone()
        return total_reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)
    

    def _highrew_forward_locomotion(self):
        """Reward commanding velocity toward target in world frame
        This encourages the robots to orient and move in a way that efficiently drives the payload toward the target, rather than just moving in any direction.
        also kept here but may or may not be used in final version depedning on how well the _highrew_efficient_navigation reward works, since they are somewhat related.
        """
        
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
                self.forward_vec)[:, :2]                                
            forward_world = forward_world / (
                torch.norm(forward_world, dim=1, keepdim=True) + 1e-6) 
            
            # Right vector = perpendicular to forward in 2D
            right_world = torch.stack([
                -forward_world[:, 1], 
                forward_world[:, 0]], dim=1)                            
            
            # Commanded velocity components
            cmd_vx = self.robot_commands[robot_id][:, 0]                 
            cmd_vy = self.robot_commands[robot_id][:, 1]               
            
            # Convert to world frame
            cmd_world = (forward_world * cmd_vx.unsqueeze(1) + 
                        right_world  * cmd_vy.unsqueeze(1))            
            
            # How much commanded velocity is toward target
            cmd_speed = torch.norm(cmd_world, dim=1)                     
            cmd_toward_target = torch.sum(
                cmd_world * dir_to_target, dim=1)                       
            
            # Directional efficiency: [-1, 1] → shift to [0, 1]
            forward_efficiency = cmd_toward_target / (cmd_speed + 1e-6)
            reward = (forward_efficiency + 1.0) / 2.0                  
            
            rewards.append(reward)
        
        return torch.stack(rewards, dim=0)                               # [num_robots, num_envs]
    

    def _highrew_angular_vel_smoothness(self):
        # Instead of negative penalty, rewarding LOW angular velocity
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
        """Penalize payload tilting — forces careful movement on terrain
           There can be two different stability i.e. static orientation obtained from payload orientation
           and another can be dynamic (continous) based on payload velocity, 
        """
        # payload orientation from root_states
        payload_quat = self.root_states[:, 3:7]
        payload_gravity = quat_apply(payload_quat, 
                                    self.gravity_vec)  # gravity in payload frame
        
        # z component close to -1 = upright payload
        tilt = 1.0 + payload_gravity[:, 2]  # 0=upright, 2=upside down
        
        stability_reward = torch.exp(-tilt.pow(2) / 0.5)  # [0,1]   

        # Dynamic Stability based on payload velocity
        payload_lin_vel = self.root_states[:, 7:10]  # world frame
        
        # Penalize vertical bouncing
        vertical_stability = torch.exp(
            -payload_lin_vel[:, 2].pow(2) / 0.2)  # [0,1], 0=bouncing badly
        
        # Penalize lateral swinging (xy velocity that isn't toward target)
        payload_pos = self.root_states[:, 0:2]
        to_target = self.command_target_world[:, :2] - payload_pos
        dir_to_target = to_target / (torch.norm(to_target, dim=1, keepdim=True) + 1e-6)
        
        payload_vel_xy = payload_lin_vel[:, :2]

        # Component perpendicular to target direction = swinging
        vel_toward = torch.sum(payload_vel_xy * dir_to_target, dim=1, keepdim=True)
        vel_lateral = payload_vel_xy - vel_toward * dir_to_target  # sideways component
        lateral_stability = torch.exp(
            -torch.norm(vel_lateral, dim=1).pow(2) / 0.2)  # [0,1]

        # Combined
        reward = stability_reward * 0.4 + vertical_stability * 0.3 + lateral_stability * 0.3
        return reward.unsqueeze(0).repeat(self.num_robots_per_env, 1)



    # ================ RESET FUNCTIONS ================
    def reset_idx(self, env_ids):
        """Reset specified environments"""
        if len(env_ids) == 0:
            return
        
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        # self._resample_commands(env_ids)  ## because we are not using random  commands but making the high level policy learn to output the commands, we don't need to resample commands at reset, 
        # reset the target position
        ## Success_mask is supposed to ensure that we update the target position only for the environments which are successful in the current episode, so that the curriculum can progress based on the agent's performance.
        success_mask = self.success_buf[env_ids]  ## Selecting only the environments which are successful in the current episode to update the 
        #curriculum. This means that only after successful completion of the task, the curriculum will be updated and
        #the target position will be changed. This is to ensure that the agent learns to complete the task at the current difficulty
        # level before moving on to harder target positions.

        mean_range = self._update_targetpos_curriculum(env_ids, success_mask)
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
            payload_pos = self.root_states[env_ids, 0:2]
            current_dist = torch.norm(self.command_target_world[env_ids, 0:2] - payload_pos, dim=1)
            self.last_payload_dist[env_ids] = current_dist.clone()
            if hasattr(self, 'last_payload_dist_nav'):
                self.last_payload_dist_nav[env_ids] = current_dist.clone()
            if hasattr(self, 'last_payload_dist_eff'):
                self.last_payload_dist_eff[env_ids] = current_dist.clone()

        # reset common buffers
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.success_buf[env_ids] = 0
        self.stability_timer[env_ids] = 0.0
        self.position_timer[env_ids]=0.0
        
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
            self.high_episode_sums[key][env_ids + self.num_envs] = 0.  # robot 1 entries

        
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
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-0.5, 0.5, (len(env_ids), 2), device=self.device) ## This might land insight the obstacle in the terrain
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
        self.root_states[env_ids, 2:3] += torch_rand_float(0.1, 0.3, (len(env_ids), 1), device=self.device)
        

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    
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

        
    def _push_robots(self):
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        
        # Push payload (root state)
        self.root_states[:, 7:9] += torch_rand_float(
            -max_vel, max_vel,
            (self.num_envs, 2), device=self.device)
        self.gym.set_actor_root_state_tensor(
            self.sim, gymtorch.unwrap_tensor(self.root_states))
        
        # Push each robot base independently
        for robot_id in range(self.num_robots_per_env):
            base_idx = self.robot_base_indices[robot_id]  # 4 or 36
            self.rigid_body_states[:, base_idx, 7:9] += torch_rand_float(
                -max_vel * 0.5,  # gentler on robots — they're load bearing
                max_vel * 0.5,
                (self.num_envs, 2), device=self.device)
        
        self.gym.set_rigid_body_state_tensor(
            self.sim, gymtorch.unwrap_tensor(
                self.rigid_body_states.view(-1, 13)))


    def _disturbance_robots(self):
        """Apply independent random force disturbances to each robot"""
        # Clearing previous disturbances (just to stay safe)
        self.disturbance.zero_()
        
        for robot_id in range(self.num_robots_per_env):
            base_idx = self.robot_base_indices[robot_id]
            
            # Independent disturbance per robot
            self.disturbance[:, base_idx, :] = torch_rand_float(
                self.cfg.domain_rand.disturbance_range[0],
                self.cfg.domain_rand.disturbance_range[1],
                (self.num_envs, 3), device=self.device)
        
        # Also disturbing the payload independently
        payload_idx = 0  # payload is body index 0
        self.disturbance[:, payload_idx, :] = torch_rand_float(
            self.cfg.domain_rand.disturbance_range[0] * 0.5,
            self.cfg.domain_rand.disturbance_range[1] * 0.5,
            (self.num_envs, 3), device=self.device)
        
        self.gym.apply_rigid_body_force_tensors(
            self.sim,
            forceTensor=gymtorch.unwrap_tensor(self.disturbance),
            space=gymapi.CoordinateSpace.LOCAL_SPACE)

    # ================ TERRAIN FUNCTIONS ================
    def _get_heights(self, env_ids=None, robot_id=0):
        """Get terrain heights around specific robot"""
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(
                self.num_envs, self.num_height_points, device=self.device)
        
        if env_ids is not None:
            points = quat_apply_yaw(
                self.robot_base_quat[robot_id][env_ids].repeat(
                    1, self.num_height_points),
                self.height_points[env_ids]) + \
                self.robot_base_pos[robot_id][env_ids].unsqueeze(1)
        else:
            points = quat_apply_yaw(
                self.robot_base_quat[robot_id].repeat(
                    1, self.num_height_points),
                self.height_points) + \
                self.robot_base_pos[robot_id].unsqueeze(1)
        
        points += self.terrain.cfg.border_size
        points = (points / self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0] - 2)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 2)
        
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
        if not self.init_done:
            return
        
        # Promote on success, demote on timeout without success
        move_up = self.success_buf[env_ids]
        move_down = self.time_out_buf[env_ids] & ~self.success_buf[env_ids]
        
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        self.terrain_levels[env_ids] = torch.where(
                        self.terrain_levels[env_ids] >= self.max_terrain_level,
                        torch.randint(
                            low=0,#self.max_terrain_level//2, can be changed to this to make the curriculum later start from difficult scene while continuing from checkpoint
                            high=self.max_terrain_level,
                            size=self.terrain_levels[env_ids].shape,
                            device=self.device
                        ),
                            torch.clip(self.terrain_levels[env_ids], 0)
                        )
                                
        self.env_origins[env_ids] = self.terrain_origins[
            self.terrain_levels[env_ids], self.terrain_types[env_ids]]
        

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
            
    def _update_targetpos_curriculum(self, env_ids, success_mask):
        """Update target position curriculum based on success rate
           Changed: per env based on success, not global — allows different envs to progress at their own pace
        """
        ## Only increasing range for env which succceded
        succeeded = env_ids[success_mask]
        if len(succeeded) > 0:
            self.env_target_range[succeeded] = torch.clamp(
                self.env_target_range[succeeded] + 0.2,
                max=self.cfg.targetpos.max_curriculum)
            
        print(f"Current target position range: {self.env_target_range.mean().item():.2f}")
        return self.env_target_range.mean().item() 

    # ================ UTILITY FUNCTIONS ================
    def reindex(self,tensor):
        #sim2real purpose
        return tensor[:,[3,4,5,0,1,2,9,10,11,6,7,8]]
    
    def reindex_feet(self, tensor):
        """Reindex feet (FR, FL, RR, RL -> FL, FR, RL, RR)"""
        return tensor[:, [1, 0, 3, 2]]

    def _draw_debug_vis(self):
        if not self.cfg.terrain.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        
        sphere_geom = gymutil.WireframeSphereGeometry(
            0.02, 4, 4, None, color=(1, 1, 0))
        
        for i in range(self.num_envs):
            for robot_id in range(self.num_robots_per_env):
                base_pos = self.robot_base_pos[robot_id][i].cpu().numpy()  
                
                heights = self.measured_heights[robot_id][i].cpu().numpy()  
                
                height_points = quat_apply_yaw(
                    self.robot_base_quat[robot_id][i].repeat(heights.shape[0]),
                    self.height_points[i]
                ).cpu().numpy()
                
                for j in range(heights.shape[0]):
                    x = float(height_points[j, 0] + base_pos[0])  
                    y = float(height_points[j, 1] + base_pos[1])  
                    z = float(heights[j])                          
                    
                    sphere_pose = gymapi.Transform(
                        gymapi.Vec3(x, y, z), r=None)
                    gymutil.draw_lines(
                        sphere_geom, self.gym, self.viewer,
                        self.envs[i], sphere_pose)
        
        if self.cfg.depth.use_camera:
            window_name = "Depth Image"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image", 
                    self.depth_buffer[self.lookat_id, -1].cpu().numpy() + 0.5)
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

        if self.cfg.terrain.obstacles and \
        hasattr(self.terrain, 'obstacle_bounds') and \
        len(self.terrain.obstacle_bounds) > 0:
            
            bounds = self.terrain.obstacle_bounds
            self.obstacle_bounds_tensor = torch.tensor(
                [[b['x_start'], b['x_end'],
                b['y_start'], b['y_end']]
                for b in bounds],
                dtype=torch.long, device=self.device)
            print(f"Loaded {len(bounds)} obstacle bounds")
        else:
            self.obstacle_bounds_tensor = None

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

    # ================REWARD/COST FUNCTIONS ================
    ## For low levels but just made them return something for now, no need to get actual because it's never used in current setup


    def _reward_base_height(self):
        """Penalize base height away from target """
        base_heights = []
        for robot_id in range(self.num_robots_per_env):
            base_height = self._get_base_heights_for_robot(robot_id)
            base_heights.append(torch.square(base_height - self.cfg.rewards.base_height_target))
        
        return torch.mean(torch.stack(base_heights), dim=0)

    def _get_base_heights_for_robot(self, robot_id):
        """Get base height for a specific robot relative to terrain"""
        if self.cfg.terrain.mesh_type == 'plane':
            return self.robot_base_pos[robot_id][:, 2].clone()
        return self.robot_base_pos[robot_id][:, 2]

    def _reward_powers(self):
        """Penalize power consumption """
        powers = []
        for robot_id in range(self.num_robots_per_env):
            powers.append(torch.sum(torch.abs(self.robot_torques[robot_id]) * 
                                  torch.abs(self.robot_dof_vel[robot_id]), dim=1))
        
        return torch.mean(torch.stack(powers), dim=0)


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
            
            if hasattr(self, reward_func_name):
                self.reward_names.append(name)
                self.reward_functions.append(getattr(self, reward_func_name))

            else:  ## Just done for now so that the low level rewards runs during test... Just skipping everything is best choice
                print(f"Warning: Reward function '{reward_func_name}' not found. Skipping.")  
                setattr(self, reward_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
                self.reward_names.append(name)
                self.reward_functions.append(getattr(self, reward_func_name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                            for name in self.reward_scales.keys()}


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
            if hasattr(self, cost_func_name):
                self.cost_names.append(name)
                self.cost_functions.append(getattr(self, cost_func_name))
                self.cost_k_values.append(float(scale))
                print(f"Loaded cost function: {cost_func_name}")
            else:
                print(f"Warning: Cost function '{cost_func_name}' not found. Skipping.")
                setattr(self, cost_func_name, lambda: torch.zeros(self.num_envs, device=self.device))
                self.cost_names.append(name)
                self.cost_functions.append(getattr(self, cost_func_name))
                self.cost_k_values.append(float(scale))

        # Handle cost d values
        for name, value in self.cost_d_values.items():
            cost_func_name = '_cost_' + name
            if hasattr(self, cost_func_name):
                self.cost_d_values_tensor.append(float(value))
                print(f"Loaded cost d-value for: {cost_func_name}")
            else:
                print(f"Warning: Cost function '{cost_func_name}' for d-value not found. Using default.")
                self.cost_d_values_tensor.append(float(value))

        self.cost_k_values = torch.FloatTensor(self.cost_k_values).view(1,-1).to(self.device)
        self.cost_d_values_tensor = torch.FloatTensor(self.cost_d_values_tensor).view(1,1,-1).to(self.device)

        self.cost_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                                for name in self.cost_scales.keys()}

    def compute_cost(self):
        """Compute costs for multi-robot system"""
        self.cost_buf[:] = 0
        for i in range(len(self.cost_functions)):
            name = self.cost_names[i]
            cost = self.cost_functions[i]() * self.dt
            self.cost_buf[:, i] += cost
            self.cost_episode_sums[name] += cost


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



    ##======================================================================================================
    ##=============================Target position resets =============================================
    ## Possible Problem: When obstacles are enabled, the random target positions might land inside 
    ## obstacles, preventing robots from ever reaching them despite correct navigation.
    ## This causes unavoidable timeouts and kills the success rate unfairly.
    
    def _reset_target_position(self, env_ids):
        """Reset target position for specified environments"""
        self.command_target_world[env_ids, 0:2] = self.root_states[env_ids, 0:2]

        ## per-env range instead of global
        for idx, env_id in enumerate(env_ids):
            env_range = self.env_target_range[env_id].item()
            offset = torch_rand_float(-env_range, env_range, (1, 2), device=self.device)
            self.command_target_world[env_id, 0:2] += offset.squeeze(0)

        ## Nudging targets away from obstacles if they land inside obstacle
        ## Seperate helper functioin is created to shift the target outside of obstacle geometry in terrain

        if self.cfg.terrain.obstacles and self.height_samples is not None: ## i.e. if osbtacles exists and terrain is not plane
            self._move_targets_from_obstacles(env_ids)

        relative_vector = self.command_target_world.clone()
        relative_vector[env_ids, :2] -= self.root_states[env_ids, 0:2]
        self.target_pos_root[env_ids, :] = quat_rotate_inverse(
                self.root_quat[env_ids, :], relative_vector[env_ids, :]) #Apply quaternion
        print(f"New target positions (world frame) for envs {env_ids}: {self.command_target_world[env_ids, 0:2]}")

    ## Nudging targets away from obstacles if they land inside obstacle
    def _move_targets_from_obstacles(self, env_ids):
        tx = self.command_target_world[env_ids, 0]
        ty = self.command_target_world[env_ids, 1]

        nudge_step = 0.5 ## meters per nudge
        nudge_directions = torch.tensor([[1,0], [-1,0], [0,1], [0,-1]], device=self.device) ## 4 possible nudge directions, left, right, forward, backward

        for _ in range(10): ## max 10 nudges before giving up and accepting the position (should rarely happen)
            inside_mask = self._is_inside_obstacle(tx, ty)
            if not inside_mask.any():
                break  ## all targets are clear of obstacles, we can stop nudging
            
            # For those that are inside an obstacle, nudge in a random direction
            for direction in nudge_directions:
                still_inside = self._is_inside_obstacle(tx, ty)
                if not still_inside.any():
                    break  # stop if all targets are clear

                tx = torch.where(still_inside, tx + direction[0] * nudge_step, tx)
                ty = torch.where(still_inside, ty + direction[1] * nudge_step, ty)

        self.command_target_world[env_ids, 0] = tx
        self.command_target_world[env_ids, 1] = ty
        print(f"Nudged target positions for envs {env_ids} to avoid obstacles: {self.command_target_world[env_ids, 0:2]}")

    ## _is_inside_obstacle is which checks if a particular (x,y) point is inside of obstacle in terrain



    def _is_inside_obstacle(self, target_x, target_y):
        '''This is to check if during curriculum update and target reset the positions for target are landing not inside the obstacle'''

        if self.height_samples is None:
            return torch.zeros(len(target_x), dtype=torch.bool, device=self.device) ## i.e. if plane terrain then there are no obstacles
        
        ## From the target_x and target_y which are in world coordinates, we need to convert them to the corresponding indices
        #  in the height_samples to check the height at that point. This is done by first adding the border size to shift the coordinates
        #  to the terrain's reference frame, then dividing by the horizontal scale to convert to grid units, and finally converting to long integers 
        # for indexing. We also clip the indices to ensure they are within bounds of the height_samples array.
        px = ((target_x + self.terrain.cfg.border_size) / self.terrain.cfg.horizontal_scale).long()
        py = ((target_y + self.terrain.cfg.border_size) / self.terrain.cfg.horizontal_scale).long()
        px = torch.clip(px, 0, self.height_samples.shape[0] - 1)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 1)

        raw_height = self.height_samples[px, py]  ## Checking in the heigth samples which holds the raw height data of terrain
        return raw_height > 500 ## obstacles added in the terrain are actually of height 612 so this threshold should work



    
