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
import torchvision
import cv2

# config
from configs.config import Go2Config
from global_config import ROOT_DIR

'''
This defines the Go2Env class, which is a custom environment for simulating a quadruped robot. It inherits from BaseEnv, a base class likely provided by the Isaac Gym framework or a custom library. The __init__ method initializes the environment with configuration and simulation parameters.
Arguments:
    cfg: A configuration object (see Go2Config) specifying environment settings, such as robot properties, reward functions, and terrain details.
    sim_params: Parameters for the physics simulation, like gravity or time step, defined by Isaac Gym’s gymapi.SimParams.
    physics_engine: Specifies the physics engine (e.g., PhysX, required to be gymapi.SIM_PHYSX).
    sim_device: The device for simulation (e.g., 'cuda' for GPU or 'cpu').
    headless: A boolean indicating whether to run without graphical rendering (useful for faster training).
'''
class Go2Env(BaseEnv):
    def __init__(self, cfg: Go2Config, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None # store terrain height data
        self.debug_viz = False # A flag for enabling debug visualizations
        self.init_done = False # A flag to track whether initialization is complete
        # A method that processes the configuration file, extracting and setting up parameters like time steps, observation scales, and reward scales.
        self._parse_cfg(self.cfg)  
        # Calls the parent class (BaseEnv) constructor to perform its initialization, setting up the simulation environment and some buffers.
        # Note: it will call create_sim().
        # Note: # The following limits are implemented in create_envs
        # self.dof_pos_limits 
        # self.dof_vel_limits 
        # self.torque_limits 
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless) 

        '''
        Sets up a transform to resize depth images captured by the robot’s camera. 
        The torchvision.transforms.Resize function resizes images to the dimensions specified in cfg.depth.resized (e.g., [width, height]), 
        using bicubic interpolation for smooth resizing.
        '''
        self.resize_transform = torchvision.transforms.Resize((self.cfg.depth.resized[1], self.cfg.depth.resized[0]), 
                                                              interpolation=torchvision.transforms.InterpolationMode.BICUBIC)
        # If the simulation is not headless (i.e., rendering is enabled), this sets the camera’s position and look-at point for visualization.
        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)

        # Initializes PyTorch tensors to store simulation states.
        self._init_buffers()
        # Sets up reward functions for RL training based on the configuration.
        self._prepare_reward_function()
        # Sets up cost functions, possibly for safety constraints or additional penalties.
        self._prepare_cost_function()
        self.init_done = True # Marks initialization as complete.
        self.global_counter = 0 # Initializes a counter for tracking env simulation steps. 注意和每个env里面的episode step区别开

        # self.reset_idx(torch.arange(self.num_envs, device=self.device))
        # self.post_physics_step()

    #------------ enviorment core ----------------
    # Initializes PyTorch tensors to store simulation states (e.g., robot positions, velocities, forces) and other quantities used during training.
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        The robot has 12 DOFs (3 per leg: hip, thigh, calf for front-left (FL), front-right (FR), rear-left (RL), rear-right (RR)).
        Isaac Gym and Unitree Go2 SDK use different joint orderings, so the code includes a reindex method to align them.
            isaac gym order:
                0 FL_hip_joint 3
                1 FL_thigh_joint 4
                2 FL_calf_joint 5
                3 FR_hip_joint 0 
                4 FR_thigh_joint 1
                5 FR_calf_joint 2 
                6 RL_hip_joint 9 
                7 RL_thigh_joint 10
                8 RL_calf_joint 11
                9 RR_hip_joint 6 
                10 RR_thigh_joint 7
                11 RR_calf_joint 8
            unitree go2 sdk order:
                3 FR_hip_joint 0
                4 FR_thigh_joint 1
                5 FR_calf_joint 2
                0 FL_hip_joint 3
                1 FL_thigh_joint 4
                2 FL_calf_joint 5
                9 RR_hip_joint 6
                10 RR_thigh_joint 7
                11 RR_calf_joint 8
                6 RL_hip_joint 9
                7 RL_thigh_joint 10
                8 RL_calf_joint 11
        """
        
        '''
        # Retrieves tensors from Isaac Gym that store the simulation’s state.
        # get gym GPU state tensors 
        A Gym actor can consists of one or more rigid bodies. 
        All actors have a root body. The root state tensor holds the state of all the actor root bodies in the simulation. 
        The state of each root body is represented using 13 floats with the same layout as GymRigidBodyState: 
        3 floats for position, 4 floats for quaternion, 3 floats for linear velocity, and 3 floats for angular velocity.
        '''
        # Retrieves buffer for Actor root states. The buffer has shape (num_actors, 13). State for each actor root contains position([0:3]), rotation([3:7]), linear velocity([7:10]), and angular velocity([10:13]).
        # Example: For a simulation with 100 robots (num_envs=100), actor_root_state might be a tensor of shape (100, 13) containing each robot’s position and velocity.
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim) 
        # Joint states (position and velocity) for all DOFs.
        # Retrieves Degree-of-Freedom state buffer. Buffer has shape (num_dofs, 2). Each DOF state contains 0: position and 1: velocity.
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        # Contact forces on all rigid bodies (e.g., when feet touch the ground).
        # Retrieves buffer for net contract forces. The buffer has shape (num_rigid_bodies, 3). Each contact force state contains one value for each X, Y, Z axis.
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        # Forces from specific sensors (e.g., on feet).
        # force_sensor is created in create_envs
        # Retrieves buffer for force sensors. The buffer has shape (num_force_sensors, 6). Each force sensor state has forces (3) and torques (3) data.
        force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        # States of all rigid bodies (e.g., position, velocity of each leg segment).
        # Retrieves buffer for Rigid body states. The buffer has shape (num_rigid_bodies, 13). State for each rigid body contains position([0:3]), rotation([3:7]), linear velocity([7:10]), and angular velocity([10:13]).
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        
        # Updates the tensors with the latest simulation data. 
        # Isaac Gym requires explicit refreshing to ensure tensors reflect the current state after simulation steps.
        # This function will fill the tensor with the latest values from the physics engine. 
        # All the views or slices you created from this tensor will update automatically, since they all refer to the same memory buffer. 
        # Generally, you’ll want to do this after each call to gym.simulate
        # Example: After moving the robot’s joints, refresh_dof_state_tensor updates dof_state_tensor with new joint positions and velocities.
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        ''''
        # raw Isaac Gym tensors are not very useful by themselves, wrap it in a PyTorch Tensor object, using the provided gymtorch interop module.
        # create some wrapper tensors for different slices
        # Wraps raw Isaac Gym tensors into PyTorch tensors using gymtorch.wrap_tensor for easier manipulation and reshapes them for convenient access.
        '''
        # Wraps actor_root_state (shape: (num_envs, 13)).
        # The shape of this tensor is (num_actors, 13) and the data type is float32. 
        # You can use this tensor as-is, or you can create more convenient views or slices of the data using standard pytorch syntax:
        # root_positions = self.root_states[:, 0:3]
        # root_orientations = self.root_states[:, 3:7]
        # root_linvels = self.root_states[:, 7:10]
        # root_angvels = self.root_states[:, 10:13]
        self.root_states = gymtorch.wrap_tensor(actor_root_state) 
        # Extracts the quaternion (orientation) of the robot’s base (indices 3:7 of root_states).
        self.base_quat = self.root_states[:, 3:7]
        
        # Reshapes rigid_body_state_tensor into (num_envs, num_bodies, 13) for per-environment, per-body states.
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state_tensor).view(self.num_envs, -1, 13)
        # Extracts the positions and velocities of the robot’s feet from rigid_body_states.
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]
        
        # Wraps dof_state_tensor (shape: (num_envs * num_dof, 2) for position and velocity).
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        # Extract joint positions and velocities, reshaped to (num_envs, num_dof).
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        
        
        # Force sensors are attached to the feet (set in _create_envs), providing 6 values (3 forces, 3 torques) per foot.
        # Contact forces apply to all bodies, useful for detecting ground contact.  
        # Wraps force sensor data, reshaped to (num_envs, 4, 6) for forces and torques on the four feet.
        self.force_sensor_tensor = gymtorch.wrap_tensor(force_sensor_tensor).view(self.num_envs, 4, 6) # for feet only, see create_env()
        # Wraps contact forces, reshaped to (num_envs, num_bodies, 3) for x, y, z forces on all bodies.
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis

        # initialize some data used later on
        self.common_step_counter = 0 # Tracks the number of simulation steps.
        self.extras = {} # A dictionary for storing additional data (e.g., episode statistics).
        # A tensor representing gravity (e.g., [0, 0, -1] for z-up, repeated for each environment).
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1)) 
        # The forward direction ([1, 0, 0] along x-axis). Note this is a body direction and needs to be quat_apply into the global frame
        # e.g., the global forward direction is forward = quat_apply(self.base_quat, self.forward_vec)
        # This vector is used to calculate the global yaw angle
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        # Store computed torques and actions (shape: (num_envs, num_actions)).
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        # Proportional and derivative gains for PD control.
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) 
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        # Store currrent action and previous values for computing rates (e.g., action smoothness).
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_torques = torch.zeros_like(self.torques)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])

        ''''
        Implements domain randomization by randomizing motor strength and PD gains across environments to improve policy robustness.
        '''
        str_rng = self.cfg.domain_rand.motor_strength_range
        kp_str_rng = self.cfg.domain_rand.kp_range
        kd_str_rng = self.cfg.domain_rand.kd_range
        # Random scaling factor for motor torques (shape: (num_envs, num_actions)).
        self.motor_strength = (str_rng[1] - str_rng[0]) * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) + str_rng[0]
        # Random scaling for proportional and derivative gains.
        self.kp_factor = (kp_str_rng[1] - kp_str_rng[0]) * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) + kp_str_rng[0]
        self.kd_factor = (kd_str_rng[1] - kd_str_rng[0]) * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) + kd_str_rng[0]
        
        # Stores external forces applied to bodies (e.g., for pushing the robot).
        self.disturbance = torch.zeros(self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device, requires_grad=False)

        # Stores a history of proprioceptive observations (if enabled).
        if self.cfg.env.history_encoding:
             self.obs_history_buf = torch.zeros(self.num_envs, self.cfg.env.history_len, self.cfg.env.n_proprio, device=self.device, dtype=torch.float)
        # Stores a history of actions (shape: (num_envs, history_len, num_dofs)).
        self.action_history_buf = torch.zeros(self.num_envs, self.cfg.env.history_len, self.num_dofs, device=self.device, dtype=torch.float)
        # Stores a history of foot contact states
        self.contact_buf = torch.zeros(self.num_envs, self.cfg.env.contact_buf_len, 4, device=self.device, dtype=torch.float)

        # store commands x vel, y vel, yaw vel, heading
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False)
        # Scales for normalizing commands in observations.  
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,)
        # Tracks how long each foot has been off the ground.
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        # Tracks previous foot contact states.
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        # Linear and angular velocities in the robot’s base frame.
        # note: self.root_states are in the global frame. To transform into the body frame, quat_rotate_inverse should be used.
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec) # Gravity vector in the base frame, accounting for orientation.
      
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points() # Points around the robot for sampling terrain heights (if enabled).
        self.base_height_points = self._init_base_height_points() # Points for measuring the base’s height relative to the terrain.

        self.measured_heights = 0
        self.feet_heights = 0
        self.feet_local_heights = torch.zeros(self.num_envs,12,dtype=torch.float, device=self.device, requires_grad=False)

        # Sets default joint positions and PD controller gains.
        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.default_start_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            start_angle = self.cfg.init_state.start_joint_angles[name]

            self.default_dof_pos[i] = angle
            self.default_start_pos[i] = start_angle

            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")

        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
        self.default_start_pos = self.default_start_pos.unsqueeze(0)

        # Initializes a buffer for storing depth images if the camera is enabled.
        if self.cfg.depth.use_camera:
            self.depth_buffer = torch.zeros(self.num_envs,  
                                            self.cfg.depth.buffer_len, 
                                            self.cfg.depth.resized[1], 
                                            self.cfg.depth.resized[0]).to(self.device)
        
        # Initialize the lag buffer for time delay compensation.
        # The lag buffer is used to store the last few actions for each environment, allowing the simulation to account for time delays in control.
        # This is useful for simulating real-world scenarios where there might be a delay between sending commands and receiving feedback.    
        self.lag_buffer = torch.zeros(self.num_envs,self.cfg.domain_rand.lag_timesteps,self.num_actions,device=self.device,requires_grad=False)
        
        '''
        # Sets up tensors for modeling the robot’s gait (trot) and phase.
        '''
        # Track the phase and time of each foot’s gait cycle (shape: (num_envs, 4)).
        self.phase = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device,
                                        requires_grad=False) 
        self.phase_time = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device,
                                        requires_grad=False)
        self.frequency = 2. # Gait frequency (2 Hz).
        # Defines phase offsets for a trot gait (e.g., [pi, 0, 0, pi] for diagonal pairs).
        self.trot_gait = torch.zeros(1, 4, dtype=torch.float, device=self.device,requires_grad=False)
        self.trot_gait[:,0] = torch.pi
        self.trot_gait[:,-1] = torch.pi
        # print(self.trot_gait)
        # Contact patterns for trot gait (e.g., [1, 0, 0, 1] means FL and RR feet are in contact).
        self.trot_pattern1 = torch.tensor([1.,0,0,1.],dtype=torch.float, device=self.device,requires_grad=False).view(1,-1)
        self.trot_pattern2 = torch.tensor([0.,1.,1.,0.],dtype=torch.float, device=self.device,requires_grad=False).view(1,-1)

    # this is called in create_sim
    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment, 
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot; initialize some buffers
        """
        
     
        # Loads the robot’s URDF or MJCF model into the simulation.
        # 从配置对象 self.cfg 中读取资产文件的路径模板（例如 "{ROOT_DIR}/assets/robots/robot.urdf"）。
        # 使用 format() 方法将 {ROOT_DIR} 替换为实际的根目录路径（ROOT_DIR 是预先定义的全局变量，如项目根目录）
        asset_path = self.cfg.asset.file.format(ROOT_DIR=ROOT_DIR)
        asset_root = os.path.dirname(asset_path) # 从完整路径中提取​​目录部分​​（即去掉文件名）。
        asset_file = os.path.basename(asset_path) # 从完整路径中提取​​文件名部分​​（含扩展名）。
        # Defines a set of properties for assets imported into Gym. See Config for explaination
        asset_options = gymapi.AssetOptions() 
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode # 
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints 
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
        
        # Retrieves metadata and properties of the loaded robot model.
        self.num_dof = self.gym.get_asset_dof_count(robot_asset) # Returns the number of degrees of freedom (e.g., 12 for a quadruped with 3 joints per leg).
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset) # Returns the number of rigid bodies (e.g., torso, thighs, feet).
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset) # Gets properties like joint limits, stiffness, and damping.
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset) # Gets properties like friction and restitution for collision shapes.

        # save body names from the asset
        # Stores names of rigid bodies and DOFs, and identifies foot bodies.
        body_names = self.gym.get_asset_rigid_body_names(robot_asset) # Returns names like torso, FL_thigh, FR_foot.
        self.dof_names = self.gym.get_asset_dof_names(robot_asset) # Returns names like FL_hip_joint, FR_calf_joint.
        # Updates with the actual counts.
        self.num_bodies = len(body_names) 
        self.num_dofs = len(self.dof_names) 
        # Filters body names containing self.cfg.asset.foot_name (e.g., "foot"), identifying foot bodies (e.g., ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]).
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s] 
        # Attaches force sensors to the robot’s feet to measure contact forces.
        for s in ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]: # Loops through specific foot names (FR_foot, etc.).
            feet_idx = self.gym.find_asset_rigid_body_index(robot_asset, s) # Gets the index of each foot in the asset’s rigid body list.
            sensor_pose = gymapi.Transform(gymapi.Vec3(0.0, 0.0, 0.0)) # Defines the sensor’s position relative to the foot (here, at the foot’s origin).
            self.gym.create_asset_force_sensor(robot_asset, feet_idx, sensor_pose) # Creates a force sensor on a body at the provided position
        
        
        # Identifies bodies whose contacts with the ground are penalized (affecting rewards) or cause episode termination.
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        
        # Defines the initial pose (position and orientation) of the robot.
        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform() # Represents a transform in the system: p [x,y,z], r [x,y,z,w]
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3]) # Sets the position component of the robot’s base (first 3 elements: x, y, z).

        # Sets up the spatial arrangement of environments and defines their bounds.
        self._get_env_origins() # A method that computes self.env_origins, a tensor of initial positions for each environment (e.g., arranged in a grid).
        # Define the bounding box for each environment (here, set to [0, 0, 0], meaning no bounds, as environments are spaced by env_origins).
        env_lower = gymapi.Vec3(0., 0., 0.)  
        env_upper = gymapi.Vec3(0., 0., 0.)
        
        # Initializes lists and tensors to store environment and actor handles, camera data, and mass parameters.
        self.actor_handles = [] # Stores handles for each robot actor.
        self.envs = [] # Stores handles for each environment.
        self.cam_handles = [] # Store camera handles and tensors (for depth cameras, if enabled).
        self.cam_tensors = []
        # Stores randomized mass parameters (shape: (num_envs, 4), possibly for mass and center-of-mass offsets).
        # 这是特权信息, mass, com_x,com_y,com_z
        self.mass_params_tensor = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False) 

        print("Creating env...")
        # Creates each environment and positions the robot with slight randomization.
        for i in range(self.num_envs):
            # create env instance
            # Creates an environment with the specified bounds and grid size
            # int(np.sqrt(self.num_envs)) 直接决定了多个环境实例（environments）在全局仿真空间中的2D网格排列方式​​
            # 表示​​每行（row）排列的环境数量​​，所有环境会被自动排列成一个2D网格（类似棋盘）。
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs))) 
            
            # Base position for environment i.
            pos = self.env_origins[i].clone()
            # Adds a small random offset to the x and y coordinates of the robot’s initial position.
            pos[:2] += torch_rand_float(-1., 1., (2,1), device=self.device).squeeze(1)
            # 这个是为了让机器人直接站立。原代码没有这个会让机器人先趴在地面上（姿态很奇怪）
            pos[2] = self.cfg.init_state.pos[2]  
            # Updates the robot’s initial position.
            start_pose.p = gymapi.Vec3(*pos)
            
            # Customizes collision shapes and joint properties, then adds the robot to the environment.
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i) # randomizes properties like friction or restitution for environment i.
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props) # Applies these properties to the asset.
            #Adds the robot to the environment with the specified pose, name, collision group, and filter.
            # self.cfg.asset.self_collisions: Enables/disables self-collisions (e.g., leg-to-leg contact).
            # Last argument 0: Collision filter (typically 0 for default).
            # param1 (Env) – Environment Handle.
            # param2 (Asset) – Asset Handle
            # param3 (isaacgym.gymapi.Transform) – transform transform of where the actor will be initially placed
            # param4 (str) – name of the actor
            # param5 (int) – collision group that actor will be part of. The actor will not collide with anything outside of the same collisionGroup
            # param6 (int) – bitwise filter for elements in the same collisionGroup to mask off collision
            # param7 (int) – segmentation ID used in segmentation camera sensors
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i) # 目前只是设置dof的限制
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            
            
            # Customizes rigid body properties (e.g., mass, center of mass) and attaches a camera.
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle) # Retrieves properties like mass and inertia.
            # 如果mass, com 加入了随机化，这里可以改变mass, com
            # # return 的 mass_params 是实际加入的mass com
            body_props, mass_params = self._process_rigid_body_props(body_props, i) 
            self.mass_params_tensor[i, :] = torch.from_numpy(mass_params).to(self.device).to(torch.float)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)
            
            # Appends env_handle and actor_handle to their respective lists.
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)
            # Attaches a depth camera to the robot (if enabled in cfg).
            self.attach_camera(i, env_handle, actor_handle)
            
        # Sets friction and restitution coefficients for each environment, with optional randomization.
        # These tensors are used for priv information
        if self.cfg.domain_rand.randomize_friction:
            self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).to(torch.float).squeeze(-1)
        else:
            friction_coeffs_tensor = torch.ones(self.num_envs,1)*rigid_shape_props_asset[0].friction
            self.friction_coeffs_tensor = friction_coeffs_tensor.to(self.device).to(torch.float)
        if self.cfg.domain_rand.randomize_restitution:
            self.restitution_coeffs_tensor = self.restitution_coeffs.to(self.device).to(torch.float).squeeze(-1)
        else:
            restitution_coeffs_tensor = torch.ones(self.num_envs,1)*rigid_shape_props_asset[0].restitution
            self.restitution_coeffs_tensor = restitution_coeffs_tensor.to(self.device).to(torch.float)

        
        # Randomizes control lag (simulated delay in action application) for domain randomization.
        if self.cfg.domain_rand.randomize_lag_timesteps: # If True, assigns a random lag (0 to lag_timesteps-1) to each environment.
            self.num_envs_indexes = list(range(0,self.num_envs))
            self.randomized_lag = [random.randint(0,self.cfg.domain_rand.lag_timesteps-1) for i in range(self.num_envs)]
            self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1,1)/(self.cfg.domain_rand.lag_timesteps-1) # Normalizes lags to [0, 1] (shape: (num_envs, 1)).
            self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
            self.randomized_lag_tensor.requires_grad_ = False # Ensures the tensor isn’t used for gradient computation.
        else:
            self.num_envs_indexes = list(range(0,self.num_envs))
            self.randomized_lag = [self.cfg.domain_rand.lag_timesteps-1 for i in range(self.num_envs)]
            self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1,1)/(self.cfg.domain_rand.lag_timesteps-1)
            self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
            self.randomized_lag_tensor.requires_grad_ = False

        # Stores indices of feet, penalized, and termination contact bodies for use in simulation.
        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False) # Indices of foot bodies (in all bodies) (e.g., [10, 11, 12, 13] for FR, FL, RR, RL feet).
        for i in range(len(feet_names)):
            # print(feet_names[i])
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False) # Indices of bodies whose contact incurs a reward penalty.
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i]) 

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False) # Indices of bodies whose contact terminates the episode.
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def reindex(self,tensor):
        #sim2real purpose
        return tensor[:,[3,4,5,0,1,2,9,10,11,6,7,8]]
    
    def reindex_feet(self,tensor):
        return tensor[:,[1,0,3,2]]

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        Key Inputs:
            actions: A PyTorch tensor of shape (num_envs, num_actions_per_env), where num_envs is the number of parallel environments (e.g., 100), and num_actions_per_env is the number of action dimensions.
        Key Outputs:
            self.obs_buf: Observations for the policy (e.g., joint states, velocities).
            self.privileged_obs_buf: Privileged observations (e.g., ground truth data not available to the policy, used for asymmetric actor-critic methods).
            self.rew_buf: Rewards for each environment.
            self.cost_buf: Costs (penalties) for each environment.
            self.reset_buf: Flags indicating which environments should reset (e.g., due to episode termination).
            self.extras: Additional data (e.g., depth images from cameras).
        """

        # Updates the action history buffer by appending the new actions and removing the oldest actions, maintaining a fixed history length.
        self.action_history_buf = torch.cat([self.action_history_buf[:, 1:].clone(), actions[:, None, :].clone()], dim=1)

        # Reindexes the actions to match the real robot
        # reindexed actions could be used for the issac gym robot
        # the naive actions could be directly used for the real robot via go2 sdk
        actions = self.reindex(actions)
        actions = actions.to(self.device)


        self.global_counter += 1    # Increments a global step counter to track the total number of RL steps.
        
        # Clips the actions to a specified range to prevent extreme values, then stores them.
        clip_actions = self.cfg.normalization.clip_actions 
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # step physics and render each frame
        self.render()

        # Advances the physics simulation for decimation sub-steps, applying torques derived from the actions.
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            # Populates Host buffers for the simulation from Device values
            # Retrieves simulation results (e.g., new states, contact forces), ensuring data is ready for the next step.
            self.gym.fetch_results(self.sim, True) 
            # Updates the degree-of-freedom (DOF) state tensor (e.g., joint positions, velocities), making them available for observation computation.
            self.gym.refresh_dof_state_tensor(self.sim)
        
        # Calls a method to perform post-simulation tasks, such as computing observations, rewards, costs, and reset flags.    
        self.post_physics_step()

        # Clips observation buffers to a specified range to prevent extreme values.
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)

        if self.cfg.depth.use_camera and self.global_counter % self.cfg.depth.update_interval == 0:
            self.extras["depth"] = self.depth_buffer[:, -2]  # have already selected last one
        else:
            self.extras["depth"] = None
 
        return self.obs_buf,self.privileged_obs_buf,self.rew_buf,self.cost_buf,self.reset_buf, self.extras
    
    def compute_observations(self):
        
        # Builds the base observation tensor by concatenating scaled robot states, commands, and the most recent action.
        # Note: 正如action那里，observation这里也要reindex。再次强调：training这里reindex的目的是为了deploy的时候直接用go2 sdk
        obs_buf =torch.cat((self.base_lin_vel * self.obs_scales.lin_vel,
                            self.base_ang_vel  * self.obs_scales.ang_vel,
                            self.projected_gravity,
                            self.commands[:, :3] * self.commands_scale, # 这里只计算了x,y,angular vel
                            self.reindex((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos),
                            self.reindex(self.dof_vel * self.obs_scales.dof_vel),
                            # gait-related terms 
                            # torch.norm(self.commands[:, :3] * self.commands_scale,dim=-1,keepdim=True)*torch.sin(self.phase),
                            # torch.norm(self.commands[:, :3] * self.commands_scale,dim=-1,keepdim=True)*torch.cos(self.phase),
                            #self.reindex_feet(self.contact_filt.float()-0.5),
                            # self.reindex(self.action_history_buf[:,-1])),dim=-1)
                            self.action_history_buf[:,-1]),dim=-1)

        # Creates a noise vector to add random perturbations to obs_buf, matching the observation structure.
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec = torch.cat((torch.zeros(3),
                               torch.ones(3) * noise_scales.ang_vel * noise_level,
                               torch.ones(3) * noise_scales.gravity * noise_level,
                               torch.zeros(3),
                               torch.ones(
                                   12) * noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos,
                               torch.ones(
                                   12) * noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel,
                            #    torch.zeros(4),
                            #    torch.zeros(4),
                               #torch.ones(4) * noise_scales.contact_states * noise_level,
                               #torch.zeros(4),
                               torch.zeros(self.num_actions),
                               ), dim=0)
        
        if self.cfg.noise.add_noise:
            # torch.rand_like(obs_buf): Uniform random values in [0, 1], shape (num_envs, 48).
            # 2 * torch.rand_like(obs_buf) - 1: Scales to [-1, 1].
            obs_buf += (2 * torch.rand_like(obs_buf) - 1) * noise_vec.to(self.device)

        # Builds a privileged observation tensor with information unavailable at deployment, used for privileged learning (e.g., teacher policy).
        
        priv_latent = torch.cat((
            #self.base_lin_vel * self.obs_scales.lin_vel,
            self.reindex_feet(self.contact_filt.float()-0.5), # 4 
            self.randomized_lag_tensor, # 1
            #self.base_ang_vel  * self.obs_scales.ang_vel,
            # self.base_lin_vel * self.obs_scales.lin_vel,
            self.mass_params_tensor,
            self.friction_coeffs_tensor,
            self.restitution_coeffs_tensor,
            self.motor_strength, 
            self.kp_factor,
            self.kd_factor), dim=-1)
        
        # add perceptive inputs if not blind
        if self.cfg.terrain.measure_heights:
            #priv_latent = torch.cat([priv_latent,self.feet_local_heights],dim=-1)
            # Appends terrain heights (if enabled), privileged observations, and flattened observation history to form the final obs_buf.
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.)*self.obs_scales.height_measurements
            self.obs_buf = torch.cat([obs_buf, heights, priv_latent, self.obs_history_buf.view(self.num_envs, -1)], dim=-1)

            print('self.obs_buf shape:', self.obs_buf.shape)
            print('obs_buf shape:', obs_buf.shape)
            print('heights shape:', heights.shape)
            print('priv_latent shape:', priv_latent.shape)
            print('obs_history_buf shape:', self.obs_history_buf.view(self.num_envs, -1).shape)

        else:
            self.obs_buf = torch.cat([obs_buf, priv_latent, self.obs_history_buf.view(self.num_envs, -1)], dim=-1)

        # update buffer
        # torch.where(...): Selects reset (stack) for new episodes, append (cat) otherwise.
        self.obs_history_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None], 
            torch.stack([obs_buf] * self.cfg.env.history_len, dim=1),
            torch.cat([
                self.obs_history_buf[:, 1:],
                obs_buf.unsqueeze(1)
            ], dim=1)
        )

        # Updates the contact history buffer, resetting it for new episodes or appending the latest contact states.
        self.contact_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None], 
            torch.stack([self.contact_filt.float()] * self.cfg.env.contact_buf_len, dim=1),
            torch.cat([
                self.contact_buf[:, 1:],
                self.contact_filt.float().unsqueeze(1)
            ], dim=1)
        )

        if self.cfg.terrain.include_act_obs_pair_buf:
            # add to full observation history and action history to obs
            pure_obs_hist = self.obs_history_buf[:,:,:-self.num_actions].reshape(self.num_envs,-1)
            act_hist = self.action_history_buf.view(self.num_envs,-1)
            self.obs_buf = torch.cat([self.obs_buf,pure_obs_hist,act_hist], dim=-1)
    
    #------------- Callbacks --------------
    def post_physics_step(self):
        """ check terminations, compute observations and rewards and costs
            calls self._post_physics_step_callback() for common computations
            calls self._draw_debug_vis() if needed
            Context: 
                    Called at the end of the physics simulation loop in the self.step method (after decimation sub-steps), 
                    ensuring all simulation states are up-to-date before computing RL outputs. 
                    It builds on parameters from _parse_cfg (e.g., max_episode_length, reward_scales) and interacts with the terrain from _create_trimesh.
            Key Outputs (via instance variables):
                    self.obs_buf: Observations for the RL policy.
                    self.rew_buf: Rewards for each environment.
                    self.cost_buf: Costs (penalties) for each environment.
                    self.reset_buf: Flags indicating which environments need resetting.
                    Updated state tensors (e.g., root_states, contact_forces) and buffers (e.g., depth_buffer).
            Integration: 
                    Uses simulation states updated in step (via gym.simulate, refresh_dof_state_tensor), torques from _compute_torques, and terrain data from _create_trimesh.
        """
        
        # Updates simulation state tensors to reflect the latest physics simulation results.
        self.gym.refresh_actor_root_state_tensor(self.sim) # Updates self.root_states
        self.gym.refresh_net_contact_force_tensor(self.sim) # Updates self.contact_forces
        self.gym.refresh_rigid_body_state_tensor(self.sim) # Updates self.rigid_body_states
        self.gym.refresh_force_sensor_tensor(self.sim)  # Updates self.force_sensor_tensor

        # Increments counters tracking episode and global step progress.
        # A tensor of shape (num_envs,), tracking the number of steps in each environment’s current episode.
        # Incremented by 1 each step, reset to 0 when an environment resets (in reset_idx).
        # Used to check for episode termination (e.g., episode_length_buf >= max_episode_length).
        self.episode_length_buf += 1 
        # self.common_step_counter: A scalar tracking the total number of step calls across all episodes.
        # Similar to global_counter in step, used for scheduling tasks (e.g., domain randomization, logging).   
        self.common_step_counter += 1

        # prepare quantities
        # Computes robot base orientation and transforms velocities and gravity into the base frame.
        # Tensor of shape (num_envs, 4), storing the base’s quaternion [qw, qx, qy, qz].
        # Copied from root_states[:, 3:7] (quaternion part of root state).
        self.base_quat[:] = self.root_states[:, 3:7]
        # Tensor of shape (num_envs, 3), storing linear velocity [vx, vy, vz] in the base frame.
        # quat_rotate_inverse: Transforms world-frame linear velocity (root_states[:, 7:10]) to the base frame using the inverse quaternion rotation.
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        # Tensor of shape (num_envs, 3), storing angular velocity [wx, wy, wz] in the base frame.
        # quat_rotate_inverse: Transforms world-frame  velocity to the base frame using the inverse quaternion rotation.
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        # Tensor of shape (num_envs, 3), storing the gravity vector [0, 0, -9.81] (or similar) in the base frame.
        # Transformed to base frame to reflect the robot’s orientation (e.g., gravity appears tilted if the robot is tilted).
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        
        # Extracts positions and velocities of the robot’s feet from rigid body states.
        # Note: these are in the global frame.
        # rigid_body_state_tensor: Tensor[num_envs,num_bodies,13]
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]

        #self.roll, self.pitch, self.yaw = euler_from_quaternion(self.base_quat)
        # Detects foot contacts with the terrain and applies a filter to smooth contact detection.
        # Boolean tensor of shape (num_envs, num_feet), True if the z-force exceeds 1.0 N (indicating contact with the terrain).
        contact = self.contact_forces[:, self.feet_indices, 2] > 1. # 2: Extracts z-axis (vertical) forces for the feet
        # Filtered contact state, shape (num_envs, num_feet), True if the current or previous step had contact (logical OR).
        self.contact_filt = torch.logical_or(contact, self.last_contacts) 
        # Previous contact state, shape (num_envs, num_feet), used for filtering.
        self.last_contacts = contact

        # Calls a callback method for additional post-simulation computations.
        # prepare many items for the following termination, reward, cost and others
        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        self.compute_cost()
        # Extracts indices of environments to reset (where reset_buf == 1), shape (num_resets,).
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        self.update_depth_buffer()
        self.compute_observations()

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_torques[:] = self.torques[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()
            
    #------------- Cameras --------------
    def attach_camera(self, i, env_handle, actor_handle):
        if self.cfg.depth.use_camera:
            config = self.cfg.depth
            camera_props = gymapi.CameraProperties()
            camera_props.width = self.cfg.depth.original[0]
            camera_props.height = self.cfg.depth.original[1]
            camera_props.enable_tensors = True
            camera_horizontal_fov = self.cfg.depth.horizontal_fov
            camera_props.horizontal_fov = camera_horizontal_fov

            camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
            self.cam_handles.append(camera_handle)

            local_transform = gymapi.Transform()

            camera_position = np.copy(config.position)
            camera_angle = np.random.uniform(config.angle[0],config.angle[1])

            local_transform.p = gymapi.Vec3(*camera_position)
            local_transform.r = gymapi.Quat.from_euler_zyx(0, np.radians(camera_angle), 0)
            root_handle = self.gym.get_actor_root_rigid_body_handle(env_handle, actor_handle)

            self.gym.attach_camera_to_body(camera_handle, env_handle, root_handle, local_transform, gymapi.FOLLOW_TRANSFORM)

    def update_depth_buffer(self):
        if not self.cfg.depth.use_camera:
            return 
        # not meet the requirement of update
        if self.global_counter % self.cfg.depth.update_interval != 0:
            return 
        self.gym.step_graphics(self.sim) # required to render in headless mode
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)

        for i in range(self.num_envs):
            depth_image_ = self.gym.get_camera_image_gpu_tensor(self.sim, 
                                                                self.envs[i], 
                                                                self.cam_handles[i],
                                                                gymapi.IMAGE_DEPTH)
            depth_image = gymtorch.wrap_tensor(depth_image_)
            depth_image = self.process_depth_image(depth_image, i)

            init_flag = self.episode_length_buf <= 1
            if init_flag[i]:
                self.depth_buffer[i] = torch.stack([depth_image] * self.cfg.depth.buffer_len, dim=0)
            else:
                self.depth_buffer[i] = torch.cat([self.depth_buffer[i, 1:], depth_image.to(self.device).unsqueeze(0)], dim=0)
        
        self.gym.end_access_image_tensors(self.sim)

    def normalize_depth_image(self, depth_image):
        depth_image = depth_image * -1
        depth_image = (depth_image - self.cfg.depth.near_clip) / (self.cfg.depth.far_clip - self.cfg.depth.near_clip)  - 0.5
        return depth_image
    
    def process_depth_image(self, depth_image, env_id):
        # These operations are replicated on the hardware
        depth_image = self.crop_depth_image(depth_image)
        depth_image += self.cfg.depth.dis_noise * 2 * (torch.rand(1)-0.5)[0]
        depth_image = torch.clip(depth_image, -self.cfg.depth.far_clip, -self.cfg.depth.near_clip)
        depth_image = self.resize_transform(depth_image[None, :]).squeeze()
        depth_image = self.normalize_depth_image(depth_image)
        return depth_image

    def crop_depth_image(self, depth_image):
        # crop 30 pixels from the left and right and and 20 pixels from bottom and return croped image
        return depth_image[:-2, 4:-4]

    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
            
            Performs preparatory computations after the physics simulation but before the main RL computations in post_physics_step. 
            It updates commands, phase information, terrain measurements, and applies domain randomization to enhance policy robustness.
            Context: 
                Called within post_physics_step after refreshing simulation state tensors (e.g., root_states, contact_forces) 
                and computing base-frame quantities (e.g., base_quat, base_lin_vel). 
                It prepares data needed for check_termination, compute_reward, compute_cost, and compute_observations.
            Key Tasks:
                Resample commands for environments at specific intervals.
                Update phase information.
                Adjust angular velocity commands based on heading (if enabled).
                Measure terrain and foot heights (if enabled).
                Apply random pushes or disturbances to robots (if enabled).
        """
        # Identifies environments due for command resampling and updates their commands.
        # self.episode_length_buf: Tensor of shape (num_envs,), tracking steps in each environment’s episode (incremented in post_physics_step).
        # self.cfg.commands.resampling_time: Time interval (in seconds) for resampling commands (e.g., 10.0s), set in cfg.
        # self.dt: Control time step (e.g., 0.02s, it is decimation * sim_para.dt), the interval between step calls.
        # int(self.cfg.commands.resampling_time / self.dt): Converts resampling time to control steps
        # self.episode_length_buf % ... == 0: Boolean tensor, True for environments where the episode step is a multiple of the resampling interval.
        # nonzero(as_tuple=False).flatten(): Extracts indices of environments to resample, shape (num_resample,).
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids) # A method that updates self.commands for the specified env_ids.
        self._process_phase() 

        # Update Heading Command
        # Adjusts the angular velocity command (commands[:, 2]) to track a target heading if heading control is enabled.
        if self.cfg.commands.heading_command:
            # Tensor of shape (num_envs, 4), the robot’s base orientation (from post_physics_step).
            # self.forward_vec: A constant tensor (e.g., [1.0, 0.0, 0.0]), the robot’s forward direction in its base frame ( defined in _init_buffers).
            # quat_apply: Rotates forward_vec to the world frame, yielding the robot’s forward direction, shape (num_envs, 3).
            forward = quat_apply(self.base_quat, self.forward_vec)
            # Computes the robot’s current yaw angle (in radians), shape (num_envs,).
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            # Tensor of shape (num_envs, num_commands)for [vx, vy, wz, heading]).
            # wrap_to_pi(self.commands[:, 3] - heading): Computes the heading error, wrapping it to [-π, π] to avoid large angles (e.g., 2π → 0).
            # 0.5 * wrap_to_pi(...): Scales the error by 0.5 to compute a proportional angular velocity (acting like a P-controller).
            # torch.clip(..., -1., 1.): Limits the angular velocity to [-1, 1] rad/s for safety.
            self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -1., 1.)

        # Measures terrain and foot heights for environments where height measurements are enabled.
        if self.cfg.terrain.measure_heights:
            # 机器人周围的地形高度
            self.measured_heights = self._get_heights()
            # 这里的feet height是相对于地形的高度（比地面高的高度值）
            self.feet_heights = self._get_feet_heights()
            # 机器人脚相对于机器人本体的高度（在机器人坐标系下）
            self.feet_body_frame_height = self._get_feet_local_heights()
        
        # Push Robots (Domain Randomization)
        # 物理上其实应该加力或者力矩，但是这里只是出现“结果”，即把机器人的速度施加一个干扰    
        if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()

        if self.cfg.domain_rand.disturbance and (self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
            self._disturbance_robots()

    def _process_phase(self):
        """Updates the phase variables (phase_time and phase) for all actors in the environment to track the progression of a periodic gait cycle, specifically a trot gait. 
        These phase values are used to coordinate leg movements for stable and natural locomotion."""
        # self.phase_time: The normalized phase time (in [0, 1]), tracking the current point in the gait cycle.
        self.phase_time = torch.fmod(self.frequency*self.dt + self.phase_time,1.0)
        self.phase = 2*torch.pi*self.phase_time+self.trot_gait
    
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
            
            作用​​：在环境创建时，修改或随机化刚体形状的物理属性（每个环境的属性可以不同）。
            ​​核心参数​​：
                props：当前环境中所有刚体形状的属性列表（类型为 gymapi.RigidShapeProperties）。
                env_id：当前环境的ID（从0开始）。
            ​​返回值​​：修改后的刚体属性列表。
        """
        # 随机化摩擦力（Friction）
        if self.cfg.domain_rand.randomize_friction:
            # 初始化阶段（env_id == 0）
            # ​​分桶策略​​：生成64个随机摩擦系数（friction_buckets），范围由 friction_range 指定（如 [0.5, 1.5]）。
            # ​​分配桶ID​​：为每个环境随机分配一个桶ID（bucket_ids），共 self.num_envs 个。
            # ​​存储系数​​：根据桶ID从 friction_buckets 中取出对应的摩擦系数，存入 self.friction_coeffs。
            if env_id==0: 
                # prepare friction randomization
                #  # 初始化随机摩擦系数
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(friction_range[0], friction_range[1], (num_buckets,1), device='cpu')
                self.friction_coeffs = friction_buckets[bucket_ids]
     
            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        
        # 随机化弹性系数（Restitution）​
        if self.cfg.domain_rand.randomize_restitution:
            if env_id==0:
                # prepare friction randomization
                restitution_range = self.cfg.domain_rand.restitution_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                restitution_buckets = torch_rand_float(restitution_range[0], restitution_range[1], (num_buckets,1), device='cpu')
                self.restitution_coeffs = restitution_buckets[bucket_ids]
     
            for s in range(len(props)):
                props[s].restitution = self.restitution_coeffs[env_id]

        return props
    
    def _process_rigid_body_props(self, props, env_id):
     
        if self.cfg.domain_rand.randomize_base_mass:
            rng_mass = self.cfg.domain_rand.added_mass_range
            rand_mass = np.random.uniform(rng_mass[0], rng_mass[1], size=(1, ))
            props[0].mass += rand_mass
        else:
            rand_mass = np.zeros((1, ))
        
        if self.cfg.domain_rand.randomize_base_com:
            rng_com = self.cfg.domain_rand.added_com_range
            rand_com = np.random.uniform(rng_com[0], rng_com[1], size=(3, )) # x,y,z
            props[0].com += gymapi.Vec3(*rand_com)
        else:
            rand_com = np.zeros(3)
        mass_params = np.concatenate([rand_mass, rand_com])

        return props, mass_params
    
    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        return props
    
    def _low_pass_action_filter(self, actions):
        actons_filtered = self.last_actions * 0.2 + actions * 0.8
        return actons_filtered
    
    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
            
        domain rand 细节：
            1  time delay 2 kp kd 3 motor strength
        """
        
        # Applies a low-pass filter to the actions to smooth them, reducing jitter or high-frequency oscillations.
        if self.cfg.control.use_filter:
            actions = self._low_pass_action_filter(actions)

        # pd controller
        actions_scaled = actions[:, :12] * self.cfg.control.action_scale
        actions_scaled[:, [0, 3, 6, 9]] *= self.cfg.control.hip_scale_reduction

        # if self.cfg.domain_rand.randomize_lag_timesteps:
        #     self.lag_buffer = self.lag_buffer[1:] + [actions_scaled.clone()]
        #     joint_pos_target = self.lag_buffer[0] + self.default_dof_pos
        # else:
        #     joint_pos_target = actions_scaled + self.default_dof_pos

        # Applies action lag for domain randomization (if enabled) or directly computes joint position targets.
        
        if self.cfg.domain_rand.randomize_lag_timesteps:
            # here, lag_buffer: A tensor of shape (num_envs, lag_length, num_dofs, storing a history of scaled actions.
            # note we need to reshape actions_scaled to (num_envs, 1, 12) for concatenation.
            self.lag_buffer = torch.cat([self.lag_buffer[:,1:,:].clone(),actions_scaled.unsqueeze(1).clone()],dim=1)
            # Selects a delayed action for each environment, shape (num_envs, 12).
            # default_dof_pos: specifying the default joint positions
            joint_pos_target = self.lag_buffer[self.num_envs_indexes,self.randomized_lag,:] + self.default_dof_pos 
        else:
            joint_pos_target = actions_scaled + self.default_dof_pos

        # joint_pos_target = torch.clamp(joint_pos_target,self.dof_pos-1,self.dof_pos+1)

        control_type = self.cfg.control.control_type
        if control_type=="P":
            if not self.cfg.domain_rand.randomize_kpkd:  # TODO add strength to gain directly
                torques = self.p_gains*(joint_pos_target- self.dof_pos) - self.d_gains*self.dof_vel
            else:
                torques = self.kp_factor * self.p_gains*(joint_pos_target - self.dof_pos) - self.kd_factor * self.d_gains*self.dof_vel
        elif control_type=="V":
            torques = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        
        torques = torques * self.motor_strength
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def check_termination(self):
        """ Check if environments need to be reset
        """
        # Sets reset_buf to True for environments where any specified rigid body experiences contact forces exceeding 1.0 Newton, indicating a failure state (e.g., fall or collision).
        # self.contact_forces: Tensor of contact forces, shape (num_envs, num_bodies, 3)
        # self.termination_contact_indices: List of body indices (e.g., [0, 1, 2]) where excessive forces trigger termination. This is defined in Config
        # torch.norm(..., dim=-1): Computes the Euclidean norm of each force vector, shape (num_envs, len(termination_contact_indices)).
        # > 1.: Creates a boolean tensor, True where the force magnitude exceeds 1.0 Newton, shape (num_envs, len(termination_contact_indices)).
        # torch.any(..., dim=1): Checks if any body in each environment has excessive force, reducing to shape (num_envs,).
        # True if at least one specified body has a contact force norm > 1.0.   
        # self.reset_buf: Boolean tensor, shape (num_envs,), set to True for environments needing reset due to contact violations.
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
                                   dim=1)
        
        # Sets time_out_buf to True for environments that exceed the maximum episode length, indicating a time-out termination.
        self.time_out_buf = self.episode_length_buf > self.max_episode_length  # no terminal reward for time-outs
        
        # Updates reset_buf to include environments that need resetting due to either contact force violations or time-outs.
        self.reset_buf |= self.time_out_buf

    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_cost(self):
        self.cost_buf[:] = 0
        for i in range(len(self.cost_functions)):
            name = self.cost_names[i]
            cost = self.cost_functions[i]() * self.dt #self.cost_scales[name]
            self.cost_buf[:,i] += cost
            self.cost_episode_sums[name] += cost
    
    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        
        if len(env_ids) == 0:
            return
        
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
            self._update_command_curriculum(env_ids)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)

        # reset buffers
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.last_torques[env_ids] = 0.
        self.last_root_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.obs_history_buf[env_ids, :, :] = 0.
        self.contact_buf[env_ids, :, :] = 0.
        self.action_history_buf[env_ids, :, :] = 0.

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        for key in self.cost_episode_sums.keys():
            self.extras["episode"]['cost_'+ key] = torch.mean(self.cost_episode_sums[key][env_ids]) / self.max_episode_length_s
            self.cost_episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        # for i in range(len(self.lag_buffer)):
        #     self.lag_buffer[i][env_ids, :] = 0
        self.lag_buffer[env_ids,:,:] = 0
        self.phase[env_ids,:] = 0
        self.phase_time[env_ids,:] = 0
    
    def reset(self):
        """ Reset all robots"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs,_,_, _, _,_= self.step(
            torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs
    
    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position (x,y) random aroun the env origin
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel
        # random orientation
        self.root_states[env_ids, 3:7] = random_quat(torch_rand_float(0, 1, (len(env_ids), 4), device=self.device))
        # random height
        self.root_states[env_ids, 2:3] += torch_rand_float(0, 0.2, (len(env_ids), 1), device=self.device) 
        
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    
    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        if self.cfg.depth.use_camera:
            self.graphics_device_id = self.sim_device_id # required in headless mode
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)
    
    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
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
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
            Creates a triangle mesh (trimesh) terrain in the Isaac Gym simulation, 
            using vertices and triangles defined in self.terrain, and configures its physical properties (e.g., friction, restitution).
        """
        # Creates a TriangleMeshParams object to configure the trimesh terrain. 
        # A class provided by Isaac Gym to specify properties of a triangle mesh, such as vertex and triangle counts, transform, and physical properties.
        tm_params = gymapi.TriangleMeshParams() 
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]
        tm_params.transform.p.x = -self.terrain.cfg.border_size 
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)   
        self.height_samples = torch.tensor(self.terrain.heightsamples).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums 
        # 这个主要用于后续调用，来判断是否update课程
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}
        
    def _prepare_cost_function(self):
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.cost_scales.keys()):
            scale = self.cost_scales[key]
            if scale==0:
                self.cost_scales.pop(key) 
            # else:
            #     self.cost_scales[key] *= self.dt

        self.cost_functions = []
        self.cost_names = []
        self.cost_k_values = []
        self.cost_d_values_tensor = []

        for name,scale in self.cost_scales.items():
            self.cost_names.append(name)
            name = '_cost_' + name
            print('cost name:',name)
            print('cost k value:',scale)
            self.cost_functions.append(getattr(self, name))
            self.cost_k_values.append(float(scale))

        for name,value in self.cost_d_values.items():
            print('cost name:',name)
            print('cost d value:',value)
            self.cost_d_values_tensor.append(float(value))

        self.cost_k_values = torch.FloatTensor(self.cost_k_values).view(1,-1).to(self.device)
        self.cost_d_values_tensor = torch.FloatTensor(self.cost_d_values_tensor).view(1,1,-1).to(self.device)

        self.cost_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                                  for name in self.cost_scales.keys()}

    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
            为多个并行环境设置初始坐标原点（env_origins），决定每个环境中机器人的起始位置。
            ​地形模式​​（heightfield/trimesh）：根据预设地形平台定义原点。
            ​网格模式​​（默认）：将环境均匀排列在2D网格上。
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True # 标记使用地形自定义原点
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False) # 初始化​​：创建形状为(num_envs, 3)的全零张量，存储每个环境的(x, y, z)原点坐标。
            
            # 地形难度控制​
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level # 允许的最大地形难度等级（从配置中读取）。
            if not self.cfg.terrain.curriculum: max_init_level = self.cfg.terrain.num_rows - 1 # ​​无课程学习时​​：直接使用最大地形行数num_rows - 1（即所有地形均可用）。
            
            # 随机分配地形等级和类型​
            # 为每个环境随机分配一个地形难度等级（0到max_init_level）。
            self.terrain_levels = torch.randint(0, max_init_level+1, (self.num_envs,), device=self.device) 
            #将环境均匀分配到不同地形类型（列）。
            self.terrain_types = torch.div(torch.arange(self.num_envs, device=self.device), (self.num_envs/self.cfg.terrain.num_cols), rounding_mode='floor').to(torch.long) 
            self.max_terrain_level = self.cfg.terrain.num_rows
            # 设置地形原点​
            # 从地形数据中加载所有可能的原点坐标（形状为(num_rows, num_cols, 3)）
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            # 根据terrain_levels和terrain_types选择每个环境的原点。
            # num_rows 对应难度等级，num_cols 对应地形类型。
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.
    
    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt # The time interval at which the RL policy outputs actions. Often, self.cfg.control.decimation=4, and self.sim_params.dt = 0.005, so the frequency is 50Hz(0.02s).
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.cost_scales = class_to_dict(self.cfg.costs.scales)
        self.cost_d_values = class_to_dict(self.cfg.costs.d_values)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        
        # global counter 是否该类似这个
        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu().numpy()
            heights = self.measured_heights[i].cpu().numpy()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
        # draw depth image with window created by cv2
        if self.cfg.depth.use_camera:
            window_name = "Depth Image"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image", self.depth_buffer[self.lookat_id, -1].cup().numpy() + 0.5)
            cv2.waitKey(1) 
    
    def _init_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        
        该函数的目的是在机器人或仿真环境中初始化测量高度的采样点（在基坐标系下）。返回的结果是一个张量，其形状为 (num_envs, num_height_points, 3)，其中：
        num_envs 表示环境的数量；
        num_height_points 表示每个环境中测量高度的点数；
        3 指每个点在三维空间中的坐标值 (x, y, z)，不过在此函数中只有x与y被赋值，z默认值为0
        """
        
        # 从配置文件中获取 self.cfg.terrain.measured_points_y 与 self.cfg.terrain.measured_points_x 数组，将其转换为 PyTorch 张量。
        # 指定 device=self.device，保证张量存储在期望的设备（例如 GPU）上，并且通过设置 requires_grad=False 表示这些张量不需要梯度计算。
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        # 使用 torch.meshgrid 生成二维网格，其中 grid_x 存储 x 坐标的重复值，而 grid_y 存储 y 坐标的重复值。
        grid_x, grid_y = torch.meshgrid(x, y)
        # 使用 numel() 方法获取 grid_x 中所有元素的数量，这个值就是采样点的总数，并存入 self.num_height_points。
        self.num_height_points = grid_x.numel()
        # 创建一个全 0 张量 points，形状为 (num_envs, num_height_points, 3)，用于存储所有环境中每个测量点的三维坐标信息。
        # 这里 num_envs 表示环境数量，而 3 表示每个采样点(对应 x, y, z 三个分量)，注意，这里的x,y都是相对于身体坐标系而言的。
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten() # 通过调用 flatten() 方法，将生成的网格转换为一维数组，进而将 x 坐标值赋给 points 张量中第三个维度的索引 0（表示 x 轴）。
        points[:, :, 1] = grid_y.flatten() # 同理，将 y 坐标值赋给 points 张量中第三个维度的索引 1（表示 y 轴）。
        return points
    
    def _init_base_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_base_height_points, 3)
        本函数用于初始化在基坐标系下采样高度测量点的三维坐标数据。
            返回的张量形状为 (num_envs, self.num_base_height_points, 3)，其中：
            num_envs 表示环境的数量。
            self.num_base_height_points 是各个环境中采样点的总数。
            3 表示每个点在三维空间中的坐标存储形式，依次为 x、y、z 坐标。
        """
        y = torch.tensor([-0.2, -0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15, 0.2], device=self.device, requires_grad=False)
        x = torch.tensor([-0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_base_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points
    
    def _get_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw
            Heights are stored in self.measured_heights (via _post_physics_step_callback) and used in:
            compute_observations (e.g., included in obs_buf for terrain perception).
            compute_reward (e.g., penalizing foot clearance below terrain).

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        
        # # Returns zero heights for a flat plane or raises an error for no terrain.
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")
        
        # Transforms the predefined height_points to world coordinates by applying the robot’s yaw rotation and base position offset.
        # self.base_quat: Tensor of shape (num_envs, 4), the robot’s base orientation (from post_physics_step).
        # .repeat(1, self.num_height_points): Repeats quaternions for each height point, shape (num_envs, num_height_points * 4)
        # self.height_points: Tensor of sampling points relative to the robot’s base, shape (num_envs, num_height_points, 3). Note: the z here are all zero
        # quat_apply_yaw: A utility function that rotates vectors by the yaw component of a quaternion, ignoring roll and pitch.
        # self.root_states[:, :3]: Robot base position [x, y, z], shape (num_envs, 3)
        # points = rotated_points + base_position: Offsets rotated points by the robot’s position, yielding world coordinates, shape (num_envs, num_height_points, 3).

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)

        
        # Converts world-coordinate points to indices in the height_samples grid, ensuring valid access.
        # 给定世界坐标(x,y)，获得高度height
        # self.terrain.cfg.border_size: An offset (meters, e.g., 25.0) for the terrain’s coordinate system, ensuring points align with the heightfield grid.
        # points += border_size: Shifts points to account for the terrain’s border, shape (num_envs, num_height_points, 3). The border is also used in terrain generation, see Terrain class's add_terrain_to_map
        points += self.terrain.cfg.border_size
        # self.terrain.cfg.horizontal_scale: The real-world distance (meters) per grid cell in height_samples
        # points / horizontal_scale: Converts world coordinates (meters) to grid indices (unitless).
        points = (points/self.terrain.cfg.horizontal_scale).long()
        # Extracts x-coordinates and y-coordinates, shape (num_envs * num_height_points,)
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        # Clips x/y-indices toto avoid out-of-bounds access (reserving one index for interpolation).
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        # Interpolates terrain heights at the sampled points using a conservative minimum of nearby grid points.
        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        # heights: Shape (num_envs * num_height_points,), containing interpolated heights.
        # .view(self.num_envs, -1): Reshapes to (num_envs, num_height_points), restoring the per-environment structure.
        # self.terrain.cfg.vertical_scale: The real-world height (meters) per unit in height_samples (e.g., 0.01m).
        # heights * vertical_scale: Converts heights from heightfield units to meters.
        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
    
    def _get_feet_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        
        # Returns zero heights for a flat plane or raises an error for no terrain.
        # eturns foot z-coordinates for a flat plane or raises an error for no terrain.
        if self.cfg.terrain.mesh_type == 'plane':
            return self.feet_pos[:, :, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        # Selects foot positions as sampling points for terrain height queries.
        if env_ids:
            points = self.feet_pos[env_ids].clone()
        else:
            points = self.feet_pos.clone()

        # Converts foot positions to indices in the height_samples grid, ensuring valid access.
        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        # Interpolates terrain heights at foot positions by averaging three nearby grid points.
        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        # heights = torch.min(heights1, heights2)
        # heights = torch.min(heights, heights3)
        heights = (heights1 + heights2 + heights3) / 3
        # Reshapes the heights tensor and scales it to real-world units.
        heights = heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        # Computes the height of each foot above the terrain by subtracting terrain heights from foot z-coordinates.
        feet_height =  self.feet_pos[:, :, 2] - heights

        return feet_height
    
    def _get_feet_local_heights(self, env_ids=None):
        '''
        Computes the z-coordinate (height) of each foot in the robot’s body frame by transforming foot positions from world coordinates to the base frame, 
        accounting for the robot’s position and orientation. 
        These heights are used for terrain-aware locomotion, typically in observations or rewards.
        '''
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])

        return footpos_in_body_frame[:,:,2].view(self.num_envs,-1)
    
    #------------ curriculum ----------------
    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device) # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _disturbance_robots(self):
        """ Random add disturbance force to the robots.
        """
        
        # Generates random force vectors for each environment within the specified range. Shape: (num_envs, 3)
        disturbance = torch_rand_float(self.cfg.domain_rand.disturbance_range[0], self.cfg.domain_rand.disturbance_range[1], (self.num_envs, 3), device=self.device)
        # self.disturbance: A tensor storing forces for all rigid bodies in each environment, shape (num_envs, num_bodies, 3), defined in _init_buffers
        self.disturbance[:, 0, :] = disturbance
        # Applies the disturbance forces to the simulation’s rigid bodies in the local coordinate space.
        # apply_rigid_body_force_tensors: Applies forces and/or torques to rigid bodies for the immediate timestep, in Newtons.
        self.gym.apply_rigid_body_force_tensors(self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance), space=gymapi.CoordinateSpace.LOCAL_SPACE)

    def _resample_commands(self, env_ids):
        """ Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        # set small commands to zero
        # self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.1).unsqueeze(1)
    
    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        
        # Calculates the Euclidean distance traveled by each robot in the x-y plane from its environment’s origin.
        distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        # robots that walked far enough progress to harder terains
        # self.terrain.env_length: Length of the terrain along the x-axis (defined in Config)
        # Boolean tensor, shape (len(env_ids),), True where the robot traveled more than half the terrain length.
        # Tensor indicating which environments qualify for harder terrains (e.g., higher terrain_levels).
        move_up = distance > self.terrain.env_length / 2
        # robots that walked less than half of their required distance go to simpler terrains
        # torch.norm(self.commands[env_ids, :2], dim=1): Magnitude of commanded velocity (sqrt(vx^2 + vy^2)), shape (len(env_ids),).
        # torch.norm(...) * self.max_episode_length_s: Expected distance if the robot perfectly followed the command for the entire episode, shape (len(env_ids),).
        # * 0.5: Half the expected distance as the threshold for regression (e.g., to allow partial success).
        # * ~move_up: Ensures robots that qualified for move_up don’t also qualify for move_down (logical AND with NOT move_up).
        # move_down: Tensor indicating which environments regress to easier terrains, shape (len(env_ids),).
        move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
        
        # Adjusts terrain_levels for reset environments, incrementing for move_up and decrementing for move_down.
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # Robots that solve the last level are sent to a random one
        # torch.where(condition, if_true, if_false): Selects random levels for condition=True, clipped levels otherwise.
        # Ensures terrain_levels stay within valid bounds, randomizing levels for robots that exceed the maximum and clipping negative levels to zero.
        # self.max_terrain_level: Maximum terrain level
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                   torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                   torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        
        # Updates the origin positions of reset environments to match their new terrain levels and types.
        # row : terrain level; column : terrain type
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
    
    def _update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.1, -self.cfg.commands.max_backward_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.1, 0., self.cfg.commands.max_forward_curriculum)
            self.command_ranges["lin_vel_y"][0] = np.clip(self.command_ranges["lin_vel_y"][0] - 0.1, -self.cfg.commands.max_lat_curriculum, 0.)
            self.command_ranges["lin_vel_y"][1] = np.clip(self.command_ranges["lin_vel_y"][1] + 0.1, 0., self.cfg.commands.max_lat_curriculum)


    def _get_base_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return self.root_states[:, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_base_height_points), self.base_height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_base_height_points), self.base_height_points) + (self.root_states[:, :3]).unsqueeze(1)


        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)
        # heights = (heights1 + heights2 + heights3) / 3

        base_height =  heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - base_height, dim=1)

        return base_height

    #------------ reward functions----------------
    def _reward_lin_vel_z_up(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_ang_vel_xy_up(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_orientation_up(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_base_height_up(self):
        # Penalize base height away from target
        base_height = self._get_base_heights()
        return torch.square(base_height - self.cfg.rewards.base_height_target)*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_foot_clearance_up(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        #no_contact = 1.*(self.contact_filt == 0)

        clearance_reward = height_error * foot_leteral_vel 
        
        return torch.sum(clearance_reward, dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_foot_slide_up(self):
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        
        cost_slide = torch.sum(self.contact_filt * foot_leteral_vel, dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)
        return cost_slide
    
    def _reward_stumble_up(self):
        # Penalize feet hitting vertical surfaces

        return torch.clamp(-self.projected_gravity[:,2],0,1)*(torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1))
    
    def _reward_collision_up(self):
        # Penalize collisions on selected bodies
        return torch.clamp(-self.projected_gravity[:,2],0,1)*torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_foot_mirror_up(self):
        diff1 = torch.sum(torch.square(self.dof_pos[:,[0,1,2]] - self.dof_pos[:,[9,10,11]]),dim=-1)
        diff2 = torch.sum(torch.square(self.dof_pos[:,[3,4,5]] - self.dof_pos[:,[6,7,8]]),dim=-1)
        return 0.5*torch.clamp(-self.projected_gravity[:,2],0,1)*(diff1 + diff2)
    
    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.clamp(-self.projected_gravity[:,2],0,1)*torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  100).clip(min=0.), dim=1)

    
    def _reward_upward(self):
        return 1 - self.projected_gravity[:,2]
    
    def _reward_has_contact(self):
        contact_filt = 1.*self.contact_filt
        return(torch.norm(self.commands[:, :2], dim=1) < 0.1)*torch.sum(contact_filt,dim=-1)/4 
    
    def _reward_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (torch.norm(self.commands[:, :2], dim=1) < 0.1)

    def _reward_stand_nice(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (1 - self.projected_gravity[:,2]) * (torch.norm(self.commands[:, :2], dim=1) < 0.1)
    
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])
    
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
    
    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    # def _reward_base_height(self):
    #     # Penalize base height away from target
    #     base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
    #     return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = self._get_base_heights()
        return torch.square(base_height - self.cfg.rewards.base_height_target)
    
    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)
    
    def _reward_powers(self):
        # Penalize torques
        return torch.sum(torch.abs(self.torques)*torch.abs(self.dof_vel), dim=1)
        #return torch.sum(torch.multiply(self.torques, self.dof_vel), dim=1)

    def _reward_powers_dist(self):
        # Penalize power dist
        return torch.var(self.torques*self.dof_vel, dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)
    
    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    
    def _reward_action_smoothness(self):
        return  torch.sum(torch.square(self.action_history_buf[:,-1,:] - 2*self.action_history_buf[:,-2,:]+self.action_history_buf[:,-3,:]), dim=1)
    
    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)
    
    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw) 
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
        #rew_airTime = torch.sum((self.feet_air_time - 0.3) * first_contact, dim=1)
        #rew_airTime = torch.sum((self.feet_air_time - 0.2) * first_contact, dim=1)
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime
    
    def _reward_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)
    
    def _reward_vertical_contact(self):
        return torch.sum(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2),dim=-1)
        
    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)
    
    # def _reward_foot_clearance(self):
    #     foot_height = torch.mean(self.foot_positions[:, :, 2].unsqueeze(1).repeat(1,self.num_height_points,1) - self.measured_heights.unsqueeze(2), dim=1)
    #     foot_xy_vel = torch.norm(self.foot_velocities[:,:,:2],dim=-1)
    #     target_height = 0.1 + 0.02
    #     rew_foot_clearance = torch.sum(torch.square(target_height - foot_height) * foot_xy_vel,dim=-1)
    #     return rew_foot_clearance

     
    # def _reward_foot_clearance(self):
    #     cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
    #     footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
    #     footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     for i in range(len(self.feet_indices)):
    #         footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
    #         footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
    #     height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
    #     foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
    #     return torch.sum(height_error * foot_leteral_vel, dim=1)

    def _reward_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        #no_contact = 1.*(self.contact_filt == 0)

        clearance_reward = height_error * foot_leteral_vel 
        
        return torch.sum(clearance_reward, dim=1)
    
    def _reward_foot_slide(self):
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        
        cost_slide = torch.sum(self.contact_filt * foot_leteral_vel, dim=1)
        return cost_slide
    
    def _reward_foot_clearance_hippos(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        hip_pos_scale = (1 + torch.abs(self.dof_pos[:, [0, 3, 6, 9]]))
        return torch.sum(hip_pos_scale * height_error * foot_leteral_vel, dim=1)
    
    def _reward_foot_regular(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        #height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error = torch.exp(-1*(footpos_in_body_frame[:, :, 2] + self.cfg.rewards.base_height_target)/(0.025*self.cfg.rewards.base_height_target)).view(self.num_envs, -1)
        no_contact = 1.*(self.contact_filt == 0)
        return torch.sum(torch.clamp(height_error,0,1) * no_contact, dim=1)
    
    def _reward_hip_pos(self):
        #return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - self.default_dof_pos[:, [0, 3, 6, 9]]), dim=1)
        # flag = 1.*(torch.abs(self.commands[:,1]) == 0)
        # return flag * torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - torch.zeros_like(self.dof_pos[:, [0, 3, 6, 9]])), dim=1)
        return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - torch.zeros_like(self.dof_pos[:, [0, 3, 6, 9]])), dim=1)
    
    def _reward_phase_contact(self):
        contact_goal = 1.*(torch.sin(self.phase) > 0.0)
        return torch.mean(torch.abs(1.*self.contact_filt - contact_goal),dim=1)
    
    def _reward_phase_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_point_flag = 1.*(torch.sin(self.phase) < 0.0)

        return torch.mean(height_point_flag * height_error, dim=1)
    
    def _reward_foot_swing_clearance(self):
        # treat foot as swing when no contact
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        no_contact = 1.*(self.contact_filt == 0)

        return torch.sum(height_error * no_contact, dim=1)
    
    
    # def _reward_foot_clearance(self):
    #     cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
    #     footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
    #     footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     for i in range(len(self.feet_indices)):
    #         footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
    #         footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
    #     height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
    #     foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)

    #     contact = self.contact_forces[:, self.feet_indices, 2] > 1.
    #     contact_filt = torch.logical_or(contact, self.last_contacts) 
    #     self.last_contacts = contact
 
    #     foot_leteral_vel = foot_leteral_vel * (1 + contact_filt)

    #     return torch.sum(height_error * foot_leteral_vel, dim=1)
    
    def _reward_foot_width_equlity(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        return 1.*(torch.abs(self.commands[:,1]) == 0)*torch.square(width_1 - width_2)
    
    def _reward_foot_dia_enforce(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        dia_1 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,0,:] - footpos_in_body_frame[:,2,:]),dim=-1))
        dia_2 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,1,:] - footpos_in_body_frame[:,3,:]),dim=-1))

        return (torch.square(dia_1 - 0.51) + torch.square(dia_2 - 0.51))/2
    
    def _reward_foot_width_cons(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        return (torch.square(width_1 - 0.3) + torch.square(width_2 - 0.3))/2.
    
    
    def _reward_hip_pos(self):
        #return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - self.default_dof_pos[:, [0, 3, 6, 9]]), dim=1)
        flag = 1.*(torch.abs(self.commands[:,1]) == 0)
        return flag * torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - torch.zeros_like(self.dof_pos[:, [0, 3, 6, 9]])), dim=1)
        #return flag * 1.*(torch.abs(torch.sum(self.dof_pos[:, [0, 3, 6, 9]],dim=-1)) > 0.0)

    def _reward_foot_mirror(self):
        diff1 = torch.sum(torch.square(self.dof_pos[:,[0,1,2]] - self.dof_pos[:,[9,10,11]]),dim=-1)
        diff2 = torch.sum(torch.square(self.dof_pos[:,[3,4,5]] - self.dof_pos[:,[6,7,8]]),dim=-1)
        return 0.5*(diff1 + diff2)
    
    def _reward_trot_contact(self):
        contact_filt = 1.*self.contact_filt
        pattern_match1 = torch.mean(torch.abs(contact_filt - self.trot_pattern1),dim=-1)
        pattern_match2 = torch.mean(torch.abs(contact_filt - self.trot_pattern2),dim=-1)
        pattern_match_flag = 1.*(pattern_match1*pattern_match2 > 0)
        return pattern_match_flag*(torch.norm(self.commands[:, :2], dim=1) > 0.1)
    
    #------------ cost functions----------------
    """
    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    """
    def _cost_feet_contact_forces(self):
        # penalize high contact forces
        return 1.0*(torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  100).clip(min=0.), dim=1) > 0)

    def _cost_torque_limit(self):
        # constaint torque over limit
        #return 1.*(torch.sum(1.*(torch.abs(self.torques) > self.torque_limits*self.cfg.rewards.soft_torque_limit),dim=1)>0.0)
        # return 1.*(torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)>0.0)
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)
    
    def _cost_pos_limit(self):
        # upper_limit = 1.*(self.dof_pos > self.dof_pos_limits[:, 1])
        # lower_limit = 1.*(self.dof_pos < self.dof_pos_limits[:, 0])
        # out_limit = 1.*(torch.sum(upper_limit + lower_limit,dim=1) > 0.0)
        # return out_limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        # return 1.*(torch.sum(out_of_limits, dim=1)>0.0)
        return torch.sum(out_of_limits, dim=1)
   
    def _cost_dof_vel_limits(self):
        # return 1.*(torch.sum(1.*(torch.abs(self.dof_vel) > self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit),dim=1) > 0.0)
        # return 1.*(torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)>0.0)
         return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _cost_vel_smoothness(self):
        return torch.mean(torch.max(torch.zeros_like(self.dof_vel),torch.abs(self.dof_vel) - (self.dof_vel_limits/2.)),dim=1)
    
    def _cost_acc_smoothness(self):
        acc = (self.last_dof_vel - self.dof_vel) / self.dt
        acc_limit = self.dof_vel_limits/(2.*self.dt)
        return 0.1*torch.mean(torch.max(torch.zeros_like(acc),torch.abs(acc) - acc_limit),dim=1)
    
    def _cost_collision(self):
        return  torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _cost_feet_contact_forces(self):
        # penalize high contact forces
        return 1.*(torch.sum(1.*(torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) > self.cfg.rewards.max_contact_force), dim=1) > 0.0)
        # return torch.mean(torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1))
    
    def _cost_stumble(self):
        # Penalize feet hitting vertical surfaces
        return 1.*(torch.sum(1.*(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2])), dim=1) > 0.0)

    def _cost_base_height(self):
        # Penalize base height away from target
        # base_height = self._get_base_heights()
        # return 1.*(torch.abs(base_height) < self.cfg.rewards.base_height_target) #+ 1.*(torch.abs(base_height) > self.cfg.rewards.base_height_target) 
        # base_height = self._get_base_heights()
        # return torch.square(base_height - self.cfg.rewards.base_height_target)
        base_height = self._get_base_heights()
        # return 1.*(torch.square(base_height - self.cfg.rewards.base_height_target) > 0.0) 
        return 100*torch.square(base_height - self.cfg.rewards.base_height_target)
    
    
    def _cost_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
       
        first_contact = (self.feet_air_time > 0.) * self.contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.2) * first_contact, dim=1)
        rew_airTime *= torch.norm(self.commands[:, :2], dim=1) > 0.1 #no reward for zero command
        self.feet_air_time *= ~self.contact_filt
        return torch.max(torch.zeros_like(rew_airTime),-1.*rew_airTime)#1.*(rew_airTime < 0.0)
    
    def _cost_ang_vel_xy(self):
        ang_vel_xy = 0.01*torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
        return ang_vel_xy
    
    def _cost_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])
    
    def _cost_torques(self):
        # Penalize torques
        torque_squres = 0.0001*torch.sum(torch.square(self.torques),dim=1)
        return torque_squres
    
    def _cost_action_rate(self):
        action_rate = 0.01*torch.sum(torch.square(self.last_actions - self.actions), dim=1)
        return action_rate
    
    def _cost_walking_style(self):
        # number of contact must greater than 2 at each frame
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        return 1.*(torch.sum(1.*contact_filt,dim=-1) < 3.)
    
    def _cost_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_start_pos), dim=1) * (torch.norm(self.commands[:, :2], dim=1) < 0.1)
    
    def _cost_hip_pos(self):
        #return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - self.default_dof_pos[:, [0, 3, 6, 9]]), dim=1)
        # return flag * torch.mean(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - torch.zeros_like(self.dof_pos[:, [0, 3, 6, 9]])), dim=1)
        return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - 0.0),dim=-1)
    
    def _cost_feet_height(self):
        # Reward high steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact

        foot_heights_cost = torch.sum(torch.square(self.dof_pos[:,[2,5,8,11]] - (-2.0)) * (~contact_filt),dim=1)
 
        return foot_heights_cost
    
    def _cost_contact_force_xy(self):
        contact_xy_force_norm = torch.mean(torch.norm(self.contact_forces[:, self.feet_indices, :2],dim=-1),dim=-1)
        return contact_xy_force_norm

    def _cost_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _cost_default_pos(self):
        return torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1)
    
    def _cost_feet_slip(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        foot_velocities = torch.square(torch.norm(self.foot_velocities[:, :, 0:2], dim=2).view(self.num_envs, -1))
        rew_slip = torch.mean(contact_filt * foot_velocities, dim=1)
        return rew_slip
    
    def _cost_feet_contact_velocity(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact

        foot_velocities = torch.square(self.foot_velocities[:, :, 2].view(self.num_envs, -1))
        rew_contact_force = torch.mean(contact_filt * foot_velocities, dim=1)
        return rew_contact_force
    
    def _cost_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        return torch.sum(height_error * foot_leteral_vel, dim=1)
    
    def _cost_foot_swing_clearance(self):
        # treat foot as swing when no contact
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error *= ~self.contact_filt

        return 10*torch.sum(height_error, dim=1)
    
    def _cost_foot_swing_clearance_cum(self):
        # treat foot as swing when no contact
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        no_contact = 1.*(1.*self.contact_filt == 0)

        return torch.mean(torch.abs(footpos_in_body_frame[:, :, 2]) * no_contact, dim=1)
    
    def _cost_foot_slide(self):
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        
        cost_slide = torch.mean(self.contact_filt * foot_leteral_vel, dim=1)
        return cost_slide
    
    def _cost_trot_contact(self):
        contact_filt = 1.*self.contact_filt
        pattern_match1 = torch.mean(torch.abs(contact_filt - self.trot_pattern1),dim=-1)
        pattern_match2 = torch.mean(torch.abs(contact_filt - self.trot_pattern2),dim=-1)
        pattern_match_flag = 1.*(pattern_match1*pattern_match2 > 0)
        return pattern_match_flag*(torch.norm(self.commands[:, :2], dim=1) > 0.1)
    
    def _cost_phase_contact(self):
        contact_goal = 1.*(torch.sin(self.phase) > 0.0)
        return 1.*(torch.mean(torch.abs(1.*self.contact_filt - contact_goal),dim=1) > 0.0)
    
    def _cost_phase_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_point_flag = 1.*(torch.sin(self.phase) < 0.0)

        return torch.sum(height_point_flag* height_error, dim=1)
    
    def _cost_phase_foot_min_height(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        heights = -1*footpos_in_body_frame[:, :, 2]
        height_point_flag = 1.*(torch.sin(self.phase) < 0.0)

        return torch.mean(height_point_flag* heights, dim=1)
    
    def _cost_foot_width(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        less_width = (1.*(width_1 < 0.28) + 1.*(width_2 < 0.28))/2
        greater_width = (1.*(width_1 > 0.31) + 1.*(width_2 < 0.31))/2

        return (less_width + greater_width)/2

    def _cost_foot_width_equlity(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        return torch.square(width_1 - width_2)

    def _cost_powers_dist(self):
        # Penalize power dist
        return 10e-5*torch.var(self.torques*self.dof_vel, dim=1)
    
    def _cost_idol_contact(self):
        contact_filt = 1.*self.contact_filt
        sum_contact_filt_flag = 1.*(torch.sum(contact_filt,dim=-1) < 4)
        idol_flag = 1.*(torch.norm(self.commands[:, :2], dim=1) < 0.1)
        return idol_flag*sum_contact_filt_flag
    
    def _cost_idol_hip(self):
        idol_flag = 1.*(torch.norm(self.commands[:, :2], dim=1) < 0.1)
        return idol_flag*torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - 0.0),dim=-1)
    
    def _cost_foot_dia_enforce(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        dia_1 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,0,:] - footpos_in_body_frame[:,2,:]),dim=-1))
        dia_2 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,1,:] - footpos_in_body_frame[:,3,:]),dim=-1))

        return (torch.square(dia_1 - 0.51) + torch.square(dia_2 - 0.51))/2
    
    def _cost_foot_regular(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        #height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error = torch.clamp(torch.exp(footpos_in_body_frame[:, :, 2]/(0.025*self.cfg.rewards.base_height_target)).view(self.num_envs, -1),0,1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        return torch.sum(height_error * foot_leteral_vel, dim=1)
    
    def _cost_foot_nocontact_regular(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
      
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        #height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error = torch.clamp(torch.exp(footpos_in_body_frame[:, :, 2]/(0.025*self.cfg.rewards.base_height_target)).view(self.num_envs, -1),0,1)
        height_error *= ~self.contact_filt
        return torch.mean(height_error, dim=1)
    
    def _cost_foot_mirror(self):
        diff1 = torch.sum(torch.square(self.dof_pos[:,[0,1,2]] - self.dof_pos[:,[9,10,11]]),dim=-1)
        diff2 = torch.sum(torch.square(self.dof_pos[:,[3,4,5]] - self.dof_pos[:,[6,7,8]]),dim=-1)
        return 0.05*(diff1 + diff2)
    
    def _cost_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (torch.norm(self.commands[:, :2], dim=1) < 0.1)




    
    
    
    

    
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
# import torchvision
import cv2

# config
from configs.config import Go2Config
from global_config import ROOT_DIR

'''
This defines the Go2Env class, which is a custom environment for simulating a quadruped robot. It inherits from BaseEnv, a base class likely provided by the Isaac Gym framework or a custom library. The __init__ method initializes the environment with configuration and simulation parameters.
Arguments:
    cfg: A configuration object (see Go2Config) specifying environment settings, such as robot properties, reward functions, and terrain details.
    sim_params: Parameters for the physics simulation, like gravity or time step, defined by Isaac Gym’s gymapi.SimParams.
    physics_engine: Specifies the physics engine (e.g., PhysX, required to be gymapi.SIM_PHYSX).
    sim_device: The device for simulation (e.g., 'cuda' for GPU or 'cpu').
    headless: A boolean indicating whether to run without graphical rendering (useful for faster training).
'''
class Go2Env(BaseEnv):
    def __init__(self, cfg: Go2Config, sim_params, physics_engine, sim_device, headless):
        """ Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None # store terrain height data
        self.debug_viz = False # A flag for enabling debug visualizations
        self.init_done = False # A flag to track whether initialization is complete
        # A method that processes the configuration file, extracting and setting up parameters like time steps, observation scales, and reward scales.
        self._parse_cfg(self.cfg)  
        # Calls the parent class (BaseEnv) constructor to perform its initialization, setting up the simulation environment and some buffers.
        # Note: it will call create_sim().
        # Note: # The following limits are implemented in create_envs
        # self.dof_pos_limits 
        # self.dof_vel_limits 
        # self.torque_limits 
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless) 

        '''
        Sets up a transform to resize depth images captured by the robot’s camera. 
        The torchvision.transforms.Resize function resizes images to the dimensions specified in cfg.depth.resized (e.g., [width, height]), 
        using bicubic interpolation for smooth resizing.
        '''
        # self.resize_transform = torchvision.transforms.Resize((self.cfg.depth.resized[1], self.cfg.depth.resized[0]), 
        #                                                       interpolation=torchvision.transforms.InterpolationMode.BICUBIC)
        # If the simulation is not headless (i.e., rendering is enabled), this sets the camera’s position and look-at point for visualization.
        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)

        # Initializes PyTorch tensors to store simulation states.
        self._init_buffers()
        # Sets up reward functions for RL training based on the configuration.
        self._prepare_reward_function()
        # Sets up cost functions, possibly for safety constraints or additional penalties.
        self._prepare_cost_function()
        self.init_done = True # Marks initialization as complete.
        self.global_counter = 0 # Initializes a counter for tracking env simulation steps. 注意和每个env里面的episode step区别开

        # self.reset_idx(torch.arange(self.num_envs, device=self.device))
        # self.post_physics_step()

    #------------ enviorment core ----------------
    # Initializes PyTorch tensors to store simulation states (e.g., robot positions, velocities, forces) and other quantities used during training.
    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        The robot has 12 DOFs (3 per leg: hip, thigh, calf for front-left (FL), front-right (FR), rear-left (RL), rear-right (RR)).
        Isaac Gym and Unitree Go2 SDK use different joint orderings, so the code includes a reindex method to align them.
            isaac gym order:
                0 FL_hip_joint 3
                1 FL_thigh_joint 4
                2 FL_calf_joint 5
                3 FR_hip_joint 0 
                4 FR_thigh_joint 1
                5 FR_calf_joint 2 
                6 RL_hip_joint 9 
                7 RL_thigh_joint 10
                8 RL_calf_joint 11
                9 RR_hip_joint 6 
                10 RR_thigh_joint 7
                11 RR_calf_joint 8
            unitree go2 sdk order:
                3 FR_hip_joint 0
                4 FR_thigh_joint 1
                5 FR_calf_joint 2
                0 FL_hip_joint 3
                1 FL_thigh_joint 4
                2 FL_calf_joint 5
                9 RR_hip_joint 6
                10 RR_thigh_joint 7
                11 RR_calf_joint 8
                6 RL_hip_joint 9
                7 RL_thigh_joint 10
                8 RL_calf_joint 11
        """
        
        '''
        # Retrieves tensors from Isaac Gym that store the simulation’s state.
        # get gym GPU state tensors 
        A Gym actor can consists of one or more rigid bodies. 
        All actors have a root body. The root state tensor holds the state of all the actor root bodies in the simulation. 
        The state of each root body is represented using 13 floats with the same layout as GymRigidBodyState: 
        3 floats for position, 4 floats for quaternion, 3 floats for linear velocity, and 3 floats for angular velocity.
        '''
        # Retrieves buffer for Actor root states. The buffer has shape (num_actors, 13). State for each actor root contains position([0:3]), rotation([3:7]), linear velocity([7:10]), and angular velocity([10:13]).
        # Example: For a simulation with 100 robots (num_envs=100), actor_root_state might be a tensor of shape (100, 13) containing each robot’s position and velocity.
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim) 
        # Joint states (position and velocity) for all DOFs.
        # Retrieves Degree-of-Freedom state buffer. Buffer has shape (num_dofs, 2). Each DOF state contains 0: position and 1: velocity.
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        # Contact forces on all rigid bodies (e.g., when feet touch the ground).
        # Retrieves buffer for net contract forces. The buffer has shape (num_rigid_bodies, 3). Each contact force state contains one value for each X, Y, Z axis.
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        # Forces from specific sensors (e.g., on feet).
        # force_sensor is created in create_envs
        # Retrieves buffer for force sensors. The buffer has shape (num_force_sensors, 6). Each force sensor state has forces (3) and torques (3) data.
        force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        # States of all rigid bodies (e.g., position, velocity of each leg segment).
        # Retrieves buffer for Rigid body states. The buffer has shape (num_rigid_bodies, 13). State for each rigid body contains position([0:3]), rotation([3:7]), linear velocity([7:10]), and angular velocity([10:13]).
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        
        # Updates the tensors with the latest simulation data. 
        # Isaac Gym requires explicit refreshing to ensure tensors reflect the current state after simulation steps.
        # This function will fill the tensor with the latest values from the physics engine. 
        # All the views or slices you created from this tensor will update automatically, since they all refer to the same memory buffer. 
        # Generally, you’ll want to do this after each call to gym.simulate
        # Example: After moving the robot’s joints, refresh_dof_state_tensor updates dof_state_tensor with new joint positions and velocities.
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        ''''
        # raw Isaac Gym tensors are not very useful by themselves, wrap it in a PyTorch Tensor object, using the provided gymtorch interop module.
        # create some wrapper tensors for different slices
        # Wraps raw Isaac Gym tensors into PyTorch tensors using gymtorch.wrap_tensor for easier manipulation and reshapes them for convenient access.
        '''
        # Wraps actor_root_state (shape: (num_envs, 13)).
        # The shape of this tensor is (num_actors, 13) and the data type is float32. 
        # You can use this tensor as-is, or you can create more convenient views or slices of the data using standard pytorch syntax:
        # root_positions = self.root_states[:, 0:3]
        # root_orientations = self.root_states[:, 3:7]
        # root_linvels = self.root_states[:, 7:10]
        # root_angvels = self.root_states[:, 10:13]
        self.root_states = gymtorch.wrap_tensor(actor_root_state) 
        # Extracts the quaternion (orientation) of the robot’s base (indices 3:7 of root_states).
        self.base_quat = self.root_states[:, 3:7]
        
        # Reshapes rigid_body_state_tensor into (num_envs, num_bodies, 13) for per-environment, per-body states.
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state_tensor).view(self.num_envs, -1, 13)
        # Extracts the positions and velocities of the robot’s feet from rigid_body_states.
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]
        
        # Wraps dof_state_tensor (shape: (num_envs * num_dof, 2) for position and velocity).
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        # Extract joint positions and velocities, reshaped to (num_envs, num_dof).
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        
        
        # Force sensors are attached to the feet (set in _create_envs), providing 6 values (3 forces, 3 torques) per foot.
        # Contact forces apply to all bodies, useful for detecting ground contact.  
        # Wraps force sensor data, reshaped to (num_envs, 4, 6) for forces and torques on the four feet.
        self.force_sensor_tensor = gymtorch.wrap_tensor(force_sensor_tensor).view(self.num_envs, 4, 6) # for feet only, see create_env()
        # Wraps contact forces, reshaped to (num_envs, num_bodies, 3) for x, y, z forces on all bodies.
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(self.num_envs, -1, 3) # shape: num_envs, num_bodies, xyz axis

        # initialize some data used later on
        self.common_step_counter = 0 # Tracks the number of simulation steps.
        self.extras = {} # A dictionary for storing additional data (e.g., episode statistics).
        # A tensor representing gravity (e.g., [0, 0, -1] for z-up, repeated for each environment).
        self.gravity_vec = to_torch(get_axis_params(-1., self.up_axis_idx), device=self.device).repeat((self.num_envs, 1)) 
        # The forward direction ([1, 0, 0] along x-axis). Note this is a body direction and needs to be quat_apply into the global frame
        # e.g., the global forward direction is forward = quat_apply(self.base_quat, self.forward_vec)
        # This vector is used to calculate the global yaw angle
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.forward = quat_apply(self.base_quat, self.forward_vec)
        # attack is the sum of forward vectors for each pair of robots
        forward = self.forward.view(self.num_envs//self.num_robots, self.num_robots, 3)
        # Create circular shift: next robot for each robot (last robot wraps to first)
        forward_next = torch.roll(forward, shifts=-1, dims=1)
        # Sum each robot's forward with next robot's forward
        self.attack = (forward + forward_next).view(self.num_envs, 3)

        # Store computed torques and actions (shape: (num_envs, num_actions)).
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        # Proportional and derivative gains for PD control.
        self.p_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) 
        self.d_gains = torch.zeros(self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        # Store currrent action and previous values for computing rates (e.g., action smoothness).
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_torques = torch.zeros_like(self.torques)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])

        ''''
        Implements domain randomization by randomizing motor strength and PD gains across environments to improve policy robustness.
        '''
        str_rng = self.cfg.domain_rand.motor_strength_range
        kp_str_rng = self.cfg.domain_rand.kp_range
        kd_str_rng = self.cfg.domain_rand.kd_range
        # Random scaling factor for motor torques (shape: (num_envs, num_actions)).
        self.motor_strength = (str_rng[1] - str_rng[0]) * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) + str_rng[0]
        # Random scaling for proportional and derivative gains.
        self.kp_factor = (kp_str_rng[1] - kp_str_rng[0]) * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) + kp_str_rng[0]
        self.kd_factor = (kd_str_rng[1] - kd_str_rng[0]) * torch.rand(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False) + kd_str_rng[0]
        
        # Stores external forces applied to bodies (e.g., for pushing the robot).
        self.disturbance = torch.zeros(self.num_envs, self.num_bodies, 3, dtype=torch.float, device=self.device, requires_grad=False)

        # Stores a history of proprioceptive observations (if enabled).
        if self.cfg.env.history_encoding:
             self.obs_history_buf = torch.zeros(self.num_envs, self.cfg.env.history_len, self.cfg.env.n_proprio + 187, device=self.device, dtype=torch.float)
        # Stores a history of actions (shape: (num_envs, history_len, num_dofs)).
        self.action_history_buf = torch.zeros(self.num_envs, self.cfg.env.history_len, self.num_dofs, device=self.device, dtype=torch.float)
        # Stores a history of foot contact states
        self.contact_buf = torch.zeros(self.num_envs, self.cfg.env.contact_buf_len, 4, device=self.device, dtype=torch.float)

        # hunting command
        if self.cfg.commands.hunting:
            self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False)
            self.center_of_robots = torch.zeros(self.num_games, self.num_robots, 3, dtype=torch.float, device=self.device, requires_grad=False)
            
            self.target = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
            self.game_targets = torch.zeros(self.num_games, 3, dtype=torch.float, device=self.device, requires_grad=False)
            self.hunting_targets = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_target = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_target_norm = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.target_norm_ratio = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

            self.formation = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_formation = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_formation_norm = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.formation_norm_ratio = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_formation_target = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_formation_error = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)

            self.base_relative_a = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_relative_b = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_relative_a_norm = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.base_relative_b_norm = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.relative_a_norm_ratio = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.relative_b_norm_ratio = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

            self.commands_scale = torch.tensor([self.obs_scales.x_pos, self.obs_scales.y_pos, self.obs_scales.heading], device=self.device, requires_grad=False,)
            
            self.reached = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.encircle = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            self.formation_reward = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)

        self.nav_rew_ten = torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
        # # velocity tracking command
        # else:
        #     self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False)
        #     self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,)
        # Tracks how long each foot has been off the ground.
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        # Tracks previous foot contact states.
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        # Linear and angular velocities in the robot’s base frame.
        # note: self.root_states are in the global frame. To transform into the body frame, quat_rotate_inverse should be used.
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec) # Gravity vector in the base frame, accounting for orientation.
      
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points() # Points around the robot for sampling terrain heights (if enabled).
        self.base_height_points = self._init_base_height_points() # Points for measuring the base’s height relative to the terrain.

        self.measured_heights = 0
        self.feet_heights = 0
        self.feet_local_heights = torch.zeros(self.num_envs,12,dtype=torch.float, device=self.device, requires_grad=False)
        self.exploration_flag = self.cfg.rewards.exploration_flag

        # Sets default joint positions and PD controller gains.
        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.default_start_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            start_angle = self.cfg.init_state.start_joint_angles[name]

            self.default_dof_pos[i] = angle
            self.default_start_pos[i] = start_angle

            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.
                self.d_gains[i] = 0.
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")

        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)
        self.default_start_pos = self.default_start_pos.unsqueeze(0)

        # Initializes a buffer for storing depth images if the camera is enabled.
        if self.cfg.depth.use_camera:
            self.depth_buffer = torch.zeros(self.num_envs,  
                                            self.cfg.depth.buffer_len, 
                                            self.cfg.depth.resized[1], 
                                            self.cfg.depth.resized[0]).to(self.device)
        
        # Initialize the lag buffer for time delay compensation.
        # The lag buffer is used to store the last few actions for each environment, allowing the simulation to account for time delays in control.
        # This is useful for simulating real-world scenarios where there might be a delay between sending commands and receiving feedback.    
        self.lag_buffer = torch.zeros(self.num_envs,self.cfg.domain_rand.lag_timesteps,self.num_actions,device=self.device,requires_grad=False)
        
        '''
        # Sets up tensors for modeling the robot’s gait (trot) and phase.
        '''
        # Track the phase and time of each foot’s gait cycle (shape: (num_envs, 4)).
        self.phase = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device,
                                        requires_grad=False) 
        self.phase_time = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device,
                                        requires_grad=False)
        self.frequency = 2. # Gait frequency (2 Hz).
        # Defines phase offsets for a trot gait (e.g., [pi, 0, 0, pi] for diagonal pairs).
        self.trot_gait = torch.zeros(1, 4, dtype=torch.float, device=self.device,requires_grad=False)
        self.trot_gait[:,0] = torch.pi
        self.trot_gait[:,-1] = torch.pi
        # print(self.trot_gait)
        # Contact patterns for trot gait (e.g., [1, 0, 0, 1] means FL and RR feet are in contact).
        self.trot_pattern1 = torch.tensor([1.,0,0,1.],dtype=torch.float, device=self.device,requires_grad=False).view(1,-1)
        self.trot_pattern2 = torch.tensor([0.,1.,1.,0.],dtype=torch.float, device=self.device,requires_grad=False).view(1,-1)

    # this is called in create_sim
    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment, 
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot; initialize some buffers
        """
        
     
        # Loads the robot’s URDF or MJCF model into the simulation.
        # 从配置对象 self.cfg 中读取资产文件的路径模板（例如 "{ROOT_DIR}/assets/robots/robot.urdf"）。
        # 使用 format() 方法将 {ROOT_DIR} 替换为实际的根目录路径（ROOT_DIR 是预先定义的全局变量，如项目根目录）
        asset_path = self.cfg.asset.file.format(ROOT_DIR=ROOT_DIR)
        asset_root = os.path.dirname(asset_path) # 从完整路径中提取​​目录部分​​（即去掉文件名）。
        asset_file = os.path.basename(asset_path) # 从完整路径中提取​​文件名部分​​（含扩展名）。
        # Defines a set of properties for assets imported into Gym. See Config for explaination
        asset_options = gymapi.AssetOptions() 
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode # 
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints 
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
        
        # Retrieves metadata and properties of the loaded robot model.
        self.num_dof = self.gym.get_asset_dof_count(robot_asset) # Returns the number of degrees of freedom (e.g., 12 for a quadruped with 3 joints per leg).
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset) # Returns the number of rigid bodies (e.g., torso, thighs, feet).
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset) # Gets properties like joint limits, stiffness, and damping.
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset) # Gets properties like friction and restitution for collision shapes.

        # save body names from the asset
        # Stores names of rigid bodies and DOFs, and identifies foot bodies.
        body_names = self.gym.get_asset_rigid_body_names(robot_asset) # Returns names like torso, FL_thigh, FR_foot.
        self.dof_names = self.gym.get_asset_dof_names(robot_asset) # Returns names like FL_hip_joint, FR_calf_joint.
        # Updates with the actual counts.
        self.num_bodies = len(body_names) 
        self.num_dofs = len(self.dof_names) 
        # Filters body names containing self.cfg.asset.foot_name (e.g., "foot"), identifying foot bodies (e.g., ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]).
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s] 
        # Attaches force sensors to the robot’s feet to measure contact forces.
        for s in ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]: # Loops through specific foot names (FR_foot, etc.).
            feet_idx = self.gym.find_asset_rigid_body_index(robot_asset, s) # Gets the index of each foot in the asset’s rigid body list.
            sensor_pose = gymapi.Transform(gymapi.Vec3(0.0, 0.0, 0.0)) # Defines the sensor’s position relative to the foot (here, at the foot’s origin).
            self.gym.create_asset_force_sensor(robot_asset, feet_idx, sensor_pose) # Creates a force sensor on a body at the provided position
        
        
        # Identifies bodies whose contacts with the ground are penalized (affecting rewards) or cause episode termination.
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

        
        # Defines the initial pose (position and orientation) of the robot.
        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform() # Represents a transform in the system: p [x,y,z], r [x,y,z,w]
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3]) # Sets the position component of the robot’s base (first 3 elements: x, y, z).

        # Sets up the spatial arrangement of environments and defines their bounds.
        self._get_env_origins() # A method that computes self.env_origins, a tensor of initial positions for each environment (e.g., arranged in a grid).
        # Define the bounding box for each environment (here, set to [0, 0, 0], meaning no bounds, as environments are spaced by env_origins).
        env_lower = gymapi.Vec3(0., 0., 0.)  
        env_upper = gymapi.Vec3(0., 0., 0.)
        
        # Initializes lists and tensors to store environment and actor handles, camera data, and mass parameters.
        self.actor_handles = [] # Stores handles for each robot actor.
        self.envs = [] # Stores handles for each environment.
        self.cam_handles = [] # Store camera handles and tensors (for depth cameras, if enabled).
        self.cam_tensors = []
        # Stores randomized mass parameters (shape: (num_envs, 4), possibly for mass and center-of-mass offsets).
        # 这是特权信息, mass, com_x,com_y,com_z
        self.mass_params_tensor = torch.zeros(self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False) 

        print("Creating env...")
        # Creates each environment and positions the robot with slight randomization.
        for _ in range(int(self.num_envs / self.num_robots)):
            # create env instance
            # Creates an environment with the specified bounds and grid size
            # int(np.sqrt(self.num_envs)) 直接决定了多个环境实例（environments）在全局仿真空间中的2D网格排列方式​​
            # 表示​​每行（row）排列的环境数量​​，所有环境会被自动排列成一个2D网格（类似棋盘）。
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            self.envs.append(env_handle)
            colors = .5 + .5 * np.random.random((self.num_games, 3))
            color_list = [gymapi.Vec3(c[0], c[1], c[2]) for c in colors]

        j = 0
        for i in range(self.num_envs):
            # Base position for environment i.
            pos = self.env_origins[i].clone()
            if (i+1) % 1 == 0:
                pos[:2] += torch_rand_float(-1.1, -0.5, (2,1), device=self.device).squeeze(1)
            elif (i+1) % 2 == 0:
                pos[:2] += torch_rand_float(-0.3, 0.3, (2,1), device=self.device).squeeze(1)
            elif (i+1) % 3 == 0:
                pos[:2] += torch_rand_float(0.5, 1.1, (2,1), device=self.device).squeeze(1)
            pos[2] = self.cfg.init_state.pos[2]     # 这个是为了让机器人直接站立。原代码没有这个会让机器人先趴在地面上（姿态很奇怪）
            start_pose.p = gymapi.Vec3(*pos)        # Updates the robot’s initial position.
            
            # Customizes collision shapes and joint properties, then adds the robot to the environment.
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i) # randomizes properties like friction or restitution for environment i.
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props) # Applies these properties to the asset.
            #Adds the robot to the environment with the specified pose, name, collision group, and filter.
            # self.cfg.asset.self_collisions: Enables/disables self-collisions (e.g., leg-to-leg contact).
            # Last argument 0: Collision filter (typically 0 for default).
            # param1 (Env) – Environment Handle.
            # param2 (Asset) – Asset Handle
            # param3 (isaacgym.gymapi.Transform) – transform transform of where the actor will be initially placed
            # param4 (str) – name of the actor
            # param5 (int) – collision group that actor will be part of. The actor will not collide with anything outside of the same collisionGroup
            # param6 (int) – bitwise filter for elements in the same collisionGroup to mask off collision
            # param7 (int) – segmentation ID used in segmentation camera sensors
            actor_handle = self.gym.create_actor(self.envs[j], robot_asset, start_pose, self.cfg.asset.name, j, self.cfg.asset.self_collisions, 0)
            self.gym.set_rigid_body_color(self.envs[j], actor_handle, 0, gymapi.MESH_VISUAL_AND_COLLISION, color_list[j])
            dof_props = self._process_dof_props(dof_props_asset, i) # 目前只是设置dof的限制
            self.gym.set_actor_dof_properties(self.envs[j], actor_handle, dof_props)
            
            # Customizes rigid body properties (e.g., mass, center of mass) and attaches a camera.
            body_props = self.gym.get_actor_rigid_body_properties(self.envs[j], actor_handle) # Retrieves properties like mass and inertia.
            # 如果mass, com 加入了随机化，这里可以改变mass, com
            # # return 的 mass_params 是实际加入的mass com
            body_props, mass_params = self._process_rigid_body_props(body_props, i) 
            self.mass_params_tensor[i, :] = torch.tensor(mass_params.tolist(), dtype=torch.float, device=self.device)
            self.gym.set_actor_rigid_body_properties(self.envs[j], actor_handle, body_props, recomputeInertia=True)
            # Attaches a depth camera to the robot (if enabled in cfg).
            self.attach_camera(i, self.envs[j], actor_handle)

            # Appends actor_handle to their respective lists.
            self.actor_handles.append(actor_handle)
            if i>0 and (i+1) % self.num_robots == 0:
                j += 1
            
        # Sets friction and restitution coefficients for each environment, with optional randomization.
        # These tensors are used for priv information
        if self.cfg.domain_rand.randomize_friction:
            self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).to(torch.float).squeeze(-1)
        else:
            friction_coeffs_tensor = torch.ones(self.num_envs,1)*rigid_shape_props_asset[0].friction
            self.friction_coeffs_tensor = friction_coeffs_tensor.to(self.device).to(torch.float)
        if self.cfg.domain_rand.randomize_restitution:
            self.restitution_coeffs_tensor = self.restitution_coeffs.to(self.device).to(torch.float).squeeze(-1)
        else:
            restitution_coeffs_tensor = torch.ones(self.num_envs,1)*rigid_shape_props_asset[0].restitution
            self.restitution_coeffs_tensor = restitution_coeffs_tensor.to(self.device).to(torch.float)

        
        # Randomizes control lag (simulated delay in action application) for domain randomization.
        if self.cfg.domain_rand.randomize_lag_timesteps: # If True, assigns a random lag (0 to lag_timesteps-1) to each environment.
            self.num_envs_indexes = list(range(0,self.num_envs))
            self.randomized_lag = [random.randint(0,self.cfg.domain_rand.lag_timesteps-1) for i in range(self.num_envs)]
            self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1,1)/(self.cfg.domain_rand.lag_timesteps-1) # Normalizes lags to [0, 1] (shape: (num_envs, 1)).
            self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
            self.randomized_lag_tensor.requires_grad_ = False # Ensures the tensor isn’t used for gradient computation.
        else:
            self.num_envs_indexes = list(range(0,self.num_envs))
            self.randomized_lag = [self.cfg.domain_rand.lag_timesteps-1 for i in range(self.num_envs)]
            self.randomized_lag_tensor = torch.FloatTensor(self.randomized_lag).view(-1,1)/(self.cfg.domain_rand.lag_timesteps-1)
            self.randomized_lag_tensor = self.randomized_lag_tensor.to(self.device)
            self.randomized_lag_tensor.requires_grad_ = False

        # Stores indices of feet, penalized, and termination contact bodies for use in simulation.
        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False) # Indices of foot bodies (in all bodies) (e.g., [10, 11, 12, 13] for FR, FL, RR, RL feet).
        for i in range(len(feet_names)):
            print(feet_names[i])
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False) # Indices of bodies whose contact incurs a reward penalty.
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i]) 

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False) # Indices of bodies whose contact terminates the episode.
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

    def reindex(self,tensor):
        #sim2real purpose
        return tensor[:,[3,4,5,0,1,2,9,10,11,6,7,8]]
    
    def reindex_feet(self,tensor):
        return tensor[:,[1,0,3,2]]

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        Key Inputs:
            actions: A PyTorch tensor of shape (num_envs, num_actions_per_env), where num_envs is the number of parallel environments (e.g., 100), and num_actions_per_env is the number of action dimensions.
        Key Outputs:
            self.obs_buf: Observations for the policy (e.g., joint states, velocities).
            self.privileged_obs_buf: Privileged observations (e.g., ground truth data not available to the policy, used for asymmetric actor-critic methods).
            self.rew_buf: Rewards for each environment.
            self.cost_buf: Costs (penalties) for each environment.
            self.reset_buf: Flags indicating which environments should reset (e.g., due to episode termination).
            self.extras: Additional data (e.g., depth images from cameras).
        """

        # Updates the action history buffer by appending the new actions and removing the oldest actions, maintaining a fixed history length.
        self.action_history_buf = torch.cat([self.action_history_buf[:, 1:].clone(), actions[:, None, :].clone()], dim=1)

        # Reindexes the actions to match the real robot
        # reindexed actions could be used for the issac gym robot
        # the naive actions could be directly used for the real robot via go2 sdk
        actions = self.reindex(actions)
        actions = actions.to(self.device)


        self.global_counter += 1    # Increments a global step counter to track the total number of RL steps.
        
        # Clips the actions to a specified range to prevent extreme values, then stores them.
        clip_actions = self.cfg.normalization.clip_actions 
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # step physics and render each frame
        self.render()

        # Advances the physics simulation for decimation sub-steps, applying torques derived from the actions.
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            # Populates Host buffers for the simulation from Device values
            # Retrieves simulation results (e.g., new states, contact forces), ensuring data is ready for the next step.
            self.gym.fetch_results(self.sim, True) 
            # Updates the degree-of-freedom (DOF) state tensor (e.g., joint positions, velocities), making them available for observation computation.
            self.gym.refresh_dof_state_tensor(self.sim)
        
        # Calls a method to perform post-simulation tasks, such as computing observations, rewards, costs, and reset flags.    
        self.post_physics_step()

        # Clips observation buffers to a specified range to prevent extreme values.
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)

        if self.cfg.depth.use_camera and self.global_counter % self.cfg.depth.update_interval == 0:
            self.extras["depth"] = self.depth_buffer[:, -2]  # have already selected last one
        else:
            self.extras["depth"] = None
 
        return self.obs_buf,self.privileged_obs_buf,self.rew_buf,self.cost_buf,self.reset_buf, self.extras
    
    def compute_observations(self):
        # Builds the base observation tensor by concatenating scaled robot states, commands, and the most recent action.
        # Note: 正如action那里，observation这里也要reindex。再次强调：training这里reindex的目的是为了deploy的时候直接用go2 sdk
        obs_buf =torch.cat((self.base_lin_vel * self.obs_scales.lin_vel,
                            self.base_ang_vel  * self.obs_scales.ang_vel,
                            self.projected_gravity,
                            self.commands[:, :2], # 这里只计算了x,y
                            self.reindex((self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos),
                            self.reindex(self.dof_vel * self.obs_scales.dof_vel),
                            # gait-related terms 
                            # torch.norm(self.commands[:, :3] * self.commands_scale,dim=-1,keepdim=True)*torch.sin(self.phase),
                            # torch.norm(self.commands[:, :3] * self.commands_scale,dim=-1,keepdim=True)*torch.cos(self.phase),
                            #self.reindex_feet(self.contact_filt.float()-0.5),
                            # self.reindex(self.action_history_buf[:,-1])),dim=-1)
                            self.action_history_buf[:,-1],
                            self.target_norm_ratio * 2,
                            self.base_relative_a_norm[:, :2],
                            self.base_relative_b_norm[:, :2],
                            self.relative_a_norm_ratio * 2,
                            self.relative_b_norm_ratio * 2,
                            ),dim=-1)

        # Creates a noise vector to add random perturbations to obs_buf, matching the observation structure.
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec = torch.cat((torch.zeros(3),
                               torch.ones(3) * noise_scales.ang_vel * noise_level,
                               torch.ones(3) * noise_scales.gravity * noise_level,
                               torch.ones(2) * noise_scales.hunting * noise_level,
                               torch.ones(
                                   12) * noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos,
                               torch.ones(
                                   12) * noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel,
                            #    torch.zeros(4),
                            #    torch.zeros(4),
                               #torch.ones(4) * noise_scales.contact_states * noise_level,
                               #torch.zeros(4),
                               torch.zeros(self.num_actions),
                               torch.ones(1) * noise_scales.ratio * noise_level,
                               torch.ones(4) * noise_scales.hunting * noise_level,
                               torch.ones(2) * noise_scales.ratio * noise_level), dim=0)


        if self.cfg.noise.add_noise:
            # torch.rand_like(obs_buf): Uniform random values in [0, 1], shape (num_envs, 48).
            # 2 * torch.rand_like(obs_buf) - 1: Scales to [-1, 1].
            obs_buf += (2 * torch.rand_like(obs_buf) - 1) * noise_vec.to(self.device)

        # Builds a privileged observation tensor with information unavailable at deployment, used for privileged learning (e.g., teacher policy).
        
        priv_latent = torch.cat((
            #self.base_lin_vel * self.obs_scales.lin_vel,
            self.reindex_feet(self.contact_filt.float()-0.5), # 4 
            self.randomized_lag_tensor, # 1
            #self.base_ang_vel  * self.obs_scales.ang_vel,
            # self.base_lin_vel * self.obs_scales.lin_vel,
            self.mass_params_tensor,
            self.friction_coeffs_tensor,
            self.restitution_coeffs_tensor,
            self.motor_strength, 
            self.kp_factor,
            self.kd_factor), dim=-1)
        
        # add perceptive inputs if not blind
        if self.cfg.terrain.measure_heights:
            #priv_latent = torch.cat([priv_latent,self.feet_local_heights],dim=-1)
            # Appends terrain heights (if enabled), privileged observations, and flattened observation history to form the final obs_buf.
            self.obstacle_mask = (self.measured_heights > (300 * self.terrain.cfg.vertical_scale)).float()
            self.heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1., 1.)*self.obs_scales.height_measurements
            self.obs_buf = torch.cat([obs_buf, self.obstacle_mask, priv_latent, self.obs_history_buf.view(self.num_envs, -1)], dim=-1)
            self.privileged_obs_buf = torch.cat([obs_buf, self.heights, priv_latent], dim=-1)
        else:
            self.obs_buf = torch.cat([obs_buf, priv_latent, self.obs_history_buf.view(self.num_envs, -1)], dim=-1)

        # update buffer
        # torch.where(...): Selects reset (stack) for new episodes, append (cat) otherwise.
        obs_buf_with_height = torch.cat([obs_buf, self.obstacle_mask], dim=-1)

        self.obs_history_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None], 
            torch.stack([obs_buf_with_height] * self.cfg.env.history_len, dim=1),
            torch.cat([
                self.obs_history_buf[:, 1:],
                obs_buf_with_height.unsqueeze(1)
            ], dim=1)
        )
        # Updates the contact history buffer, resetting it for new episodes or appending the latest contact states.
        self.contact_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None], 
            torch.stack([self.contact_filt.float()] * self.cfg.env.contact_buf_len, dim=1),
            torch.cat([
                self.contact_buf[:, 1:],
                self.contact_filt.float().unsqueeze(1)
            ], dim=1)
        )

        if self.cfg.terrain.include_act_obs_pair_buf:
            # add to full observation history and action history to obs
            pure_obs_hist = self.obs_history_buf[:,:,:-self.num_actions].reshape(self.num_envs,-1)
            act_hist = self.action_history_buf.view(self.num_envs,-1)
            self.obs_buf = torch.cat([self.obs_buf,pure_obs_hist,act_hist], dim=-1)
    
    #------------- Callbacks --------------
    def post_physics_step(self):
        """ check terminations, compute observations and rewards and costs
            calls self._post_physics_step_callback() for common computations
            calls self._draw_debug_vis() if needed
            Context: 
                    Called at the end of the physics simulation loop in the self.step method (after decimation sub-steps), 
                    ensuring all simulation states are up-to-date before computing RL outputs. 
                    It builds on parameters from _parse_cfg (e.g., max_episode_length, reward_scales) and interacts with the terrain from _create_trimesh.
            Key Outputs (via instance variables):
                    self.obs_buf: Observations for the RL policy.
                    self.rew_buf: Rewards for each environment.
                    self.cost_buf: Costs (penalties) for each environment.
                    self.reset_buf: Flags indicating which environments need resetting.
                    Updated state tensors (e.g., root_states, contact_forces) and buffers (e.g., depth_buffer).
            Integration: 
                    Uses simulation states updated in step (via gym.simulate, refresh_dof_state_tensor), torques from _compute_torques, and terrain data from _create_trimesh.
        """
        
        # Updates simulation state tensors to reflect the latest physics simulation results.
        self.gym.refresh_actor_root_state_tensor(self.sim) # Updates self.root_states
        self.gym.refresh_net_contact_force_tensor(self.sim) # Updates self.contact_forces
        self.gym.refresh_rigid_body_state_tensor(self.sim) # Updates self.rigid_body_states
        self.gym.refresh_force_sensor_tensor(self.sim)  # Updates self.force_sensor_tensor

        # Increments counters tracking episode and global step progress.
        # A tensor of shape (num_envs,), tracking the number of steps in each environment’s current episode.
        # Incremented by 1 each step, reset to 0 when an environment resets (in reset_idx).
        # Used to check for episode termination (e.g., episode_length_buf >= max_episode_length).
        self.episode_length_buf += 1 
        self.game_length_buf += 1
        # self.common_step_counter: A scalar tracking the total number of step calls across all episodes.
        # Similar to global_counter in step, used for scheduling tasks (e.g., domain randomization, logging).   
        self.common_step_counter += 1

        # prepare quantities
        # Computes robot base orientation and transforms velocities and gravity into the base frame.
        # Tensor of shape (num_envs, 4), storing the base’s quaternion [qw, qx, qy, qz].
        # Copied from root_states[:, 3:7] (quaternion part of root state).
        self.base_quat[:] = self.root_states[:, 3:7]
        # Tensor of shape (num_envs, 3), storing linear velocity [vx, vy, vz] in the base frame.
        # quat_rotate_inverse: Transforms world-frame linear velocity (root_states[:, 7:10]) to the base frame using the inverse quaternion rotation.
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        # Tensor of shape (num_envs, 3), storing angular velocity [wx, wy, wz] in the base frame.
        # quat_rotate_inverse: Transforms world-frame  velocity to the base frame using the inverse quaternion rotation.
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        # Tensor of shape (num_envs, 3), storing the gravity vector [0, 0, -9.81] (or similar) in the base frame.
        # Transformed to base frame to reflect the robot’s orientation (e.g., gravity appears tilted if the robot is tilted).
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        # Triangle formation
        self.center_of_robots = torch.mean(self.root_states[:, 0:3].view(self.num_games, self.num_robots, 3), dim=1).repeat_interleave(self.num_robots, dim=0)
        self.formation = self.center_of_robots - self.root_states[:, 0:3]
        
        form = self.formation.view(self.num_games, self.num_robots, 3)
        relative = form[:, :, :3] - torch.roll(form[:, :, :3], -1, dims=1)
        relative = torch.cat((relative[:, :, :3], -torch.roll(relative[:, :, :3], -1, dims=1)), dim=2).view(self.num_envs, 6)
        self.base_relative_a = quat_rotate_inverse(self.base_quat, relative[:, :3])[:, :2]
        self.base_relative_b = quat_rotate_inverse(self.base_quat, relative[:, 3:])[:, :2]
        self.base_relative_a_norm = self.base_relative_a[:, :2] / (torch.norm(self.base_relative_a[:, :2], dim=1, keepdim=True) + 1e-6) # observation
        self.base_relative_b_norm = self.base_relative_b[:, :2] / (torch.norm(self.base_relative_b[:, :2], dim=1, keepdim=True) + 1e-6) # observation
        self.relative_a_norm_ratio = 1 / (1 + torch.exp(-(torch.norm(self.base_relative_a[:, :2], dim=1, keepdim=True) - self.cfg.commands.ranges.edges))) # observation
        self.relative_b_norm_ratio = 1 / (1 + torch.exp(-(torch.norm(self.base_relative_b[:, :2], dim=1, keepdim=True) - self.cfg.commands.ranges.edges))) # observation

        norm = torch.norm(self.formation[:, :2], dim=1, keepdim=True)
        self.base_formation = quat_rotate_inverse(self.base_quat, self.formation)[:, :2]
        self.base_formation_norm = self.base_formation[:, :2] / (norm + 1e-6) # observation
        self.formation_norm_ratio = norm / 10 # observation
        self.base_formation_target = self.base_formation_norm[:, :2] * self.cfg.commands.ranges.radius # reward
        self.base_formation_error = self.formation[:, :2] - self.base_formation_target # reward

        self.target = self.hunting_targets[:, 0:3] - self.root_states[:, 0:3]
        self.base_target[:, :2] = quat_rotate_inverse(self.base_quat, self.target)[:, :2]
        norm = torch.norm(self.base_target[:, :2], dim=1, keepdim=True)
        self.base_target_norm[:, :2] = self.base_target[:, :2] / (norm + 1e-6) # observation
        self.target_norm_ratio = 1 / (1 + torch.exp(-(norm - self.cfg.commands.ranges.radius))) # observation

        # Extracts positions and velocities of the robot’s feet from rigid body states.
        # Note: these are in the global frame.
        # rigid_body_state_tensor: Tensor[num_envs,num_bodies,13]
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]

        #self.roll, self.pitch, self.yaw = euler_from_quaternion(self.base_quat)
        # Detects foot contacts with the terrain and applies a filter to smooth contact detection.
        # Boolean tensor of shape (num_envs, num_feet), True if the z-force exceeds 1.0 N (indicating contact with the terrain).
        contact = self.contact_forces[:, self.feet_indices, 2] > 1. # 2: Extracts z-axis (vertical) forces for the feet
        # Filtered contact state, shape (num_envs, num_feet), True if the current or previous step had contact (logical OR).
        self.contact_filt = torch.logical_or(contact, self.last_contacts) 
        # Previous contact state, shape (num_envs, num_feet), used for filtering.
        self.last_contacts = contact

        # Calls a callback method for additional post-simulation computations.
        # prepare many items for the following termination, reward, cost and others
        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        self.compute_cost()
        # Extracts indices of environments to reset (where reset_buf == 1), shape (num_resets,).
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        self.update_depth_buffer()
        self.compute_observations()

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_torques[:] = self.torques[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()
            
    #------------- Cameras --------------
    def attach_camera(self, i, env_handle, actor_handle):
        if self.cfg.depth.use_camera:
            config = self.cfg.depth
            camera_props = gymapi.CameraProperties()
            camera_props.width = self.cfg.depth.original[0]
            camera_props.height = self.cfg.depth.original[1]
            camera_props.enable_tensors = True
            camera_horizontal_fov = self.cfg.depth.horizontal_fov
            camera_props.horizontal_fov = camera_horizontal_fov

            camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
            self.cam_handles.append(camera_handle)

            local_transform = gymapi.Transform()

            camera_position = np.copy(config.position)
            camera_angle = np.random.uniform(config.angle[0],config.angle[1])

            local_transform.p = gymapi.Vec3(*camera_position)
            local_transform.r = gymapi.Quat.from_euler_zyx(0, np.radians(camera_angle), 0)
            root_handle = self.gym.get_actor_root_rigid_body_handle(env_handle, actor_handle)

            self.gym.attach_camera_to_body(camera_handle, env_handle, root_handle, local_transform, gymapi.FOLLOW_TRANSFORM)

    def update_depth_buffer(self):
        if not self.cfg.depth.use_camera:
            return 
        # not meet the requirement of update
        if self.global_counter % self.cfg.depth.update_interval != 0:
            return 
        self.gym.step_graphics(self.sim) # required to render in headless mode
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)

        for i in range(self.num_envs):
            depth_image_ = self.gym.get_camera_image_gpu_tensor(self.sim, 
                                                                self.envs[i], 
                                                                self.cam_handles[i],
                                                                gymapi.IMAGE_DEPTH)
            depth_image = gymtorch.wrap_tensor(depth_image_)
            depth_image = self.process_depth_image(depth_image, i)

            init_flag = self.episode_length_buf <= 1
            if init_flag[i]:
                self.depth_buffer[i] = torch.stack([depth_image] * self.cfg.depth.buffer_len, dim=0)
            else:
                self.depth_buffer[i] = torch.cat([self.depth_buffer[i, 1:], depth_image.to(self.device).unsqueeze(0)], dim=0)
        
        self.gym.end_access_image_tensors(self.sim)

    def normalize_depth_image(self, depth_image):
        depth_image = depth_image * -1
        depth_image = (depth_image - self.cfg.depth.near_clip) / (self.cfg.depth.far_clip - self.cfg.depth.near_clip)  - 0.5
        return depth_image
    
    def process_depth_image(self, depth_image, env_id):
        # These operations are replicated on the hardware
        depth_image = self.crop_depth_image(depth_image)
        depth_image += self.cfg.depth.dis_noise * 2 * (torch.rand(1)-0.5)[0]
        depth_image = torch.clip(depth_image, -self.cfg.depth.far_clip, -self.cfg.depth.near_clip)
        # depth_image = self.resize_transform(depth_image[None, :]).squeeze()
        depth_image = self.normalize_depth_image(depth_image)
        return depth_image

    def crop_depth_image(self, depth_image):
        # crop 30 pixels from the left and right and and 20 pixels from bottom and return croped image
        return depth_image[:-2, 4:-4]

    def set_camera(self, position, lookat):
        """ Set camera position and direction
        """
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
            
            Performs preparatory computations after the physics simulation but before the main RL computations in post_physics_step. 
            It updates commands, phase information, terrain measurements, and applies domain randomization to enhance policy robustness.
            Context: 
                Called within post_physics_step after refreshing simulation state tensors (e.g., root_states, contact_forces) 
                and computing base-frame quantities (e.g., base_quat, base_lin_vel). 
                It prepares data needed for check_termination, compute_reward, compute_cost, and compute_observations.
            Key Tasks:
                Update commands for environments at specific intervals.
                Update phase information.
                Adjust angular velocity commands based on heading (if enabled).
                Measure terrain and foot heights (if enabled).
                Apply random pushes or disturbances to robots (if enabled).
        """
        # Identifies environments due for command resampling and updates their commands.
        # self.episode_length_buf: Tensor of shape (num_envs,), tracking steps in each environment’s episode (incremented in post_physics_step).
        # self.cfg.commands.resampling_time: Time interval (in seconds) for resampling commands (e.g., 10.0s), set in cfg.
        # self.dt: Control time step (e.g., 0.02s, it is decimation * sim_para.dt), the interval between step calls.
        # int(self.cfg.commands.resampling_time / self.dt): Converts resampling time to control steps
        # self.episode_length_buf % ... == 0: Boolean tensor, True for environments where the episode step is a multiple of the resampling interval.
        # nonzero(as_tuple=False).flatten(): Extracts indices of environments to resample, shape (num_resample,).
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._update_commands(env_ids) # A method that updates self.commands for the specified env_ids.
        self._process_phase() 

        # Update Heading Command
        # Adjusts the angular velocity command (commands[:, 2]) to track a target heading if heading control is enabled.
        # if self.cfg.commands.heading_command:
        #     # Tensor of shape (num_envs, 4), the robot’s base orientation (from post_physics_step).
        #     # self.forward_vec: A constant tensor (e.g., [1.0, 0.0, 0.0]), the robot’s forward direction in its base frame ( defined in _init_buffers).
        #     # quat_apply: Rotates forward_vec to the world frame, yielding the robot’s forward direction, shape (num_envs, 3).
        #     forward = quat_apply(self.base_quat, self.forward_vec)
        #     # Computes the robot’s current yaw angle (in radians), shape (num_envs,).
        #     heading = torch.atan2(forward[:, 1], forward[:, 0])
        #     # Tensor of shape (num_envs, num_commands)for [vx, vy, wz, heading]).
        #     # wrap_to_pi(self.commands[:, 3] - heading): Computes the heading error, wrapping it to [-π, π] to avoid large angles (e.g., 2π → 0).
        #     # 0.5 * wrap_to_pi(...): Scales the error by 0.5 to compute a proportional angular velocity (acting like a P-controller).
        #     # torch.clip(..., -1., 1.): Limits the angular velocity to [-1, 1] rad/s for safety.
        #     self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 2] - heading), -1., 1.)

        # Measures terrain and foot heights for environments where height measurements are enabled.
        if self.cfg.terrain.measure_heights:
            # 机器人周围的地形高度
            self.measured_heights = self._get_heights()
            # 这里的feet height是相对于地形的高度（比地面高的高度值）
            self.feet_heights = self._get_feet_heights()
            # 机器人脚相对于机器人本体的高度（在机器人坐标系下）
            self.feet_body_frame_height = self._get_feet_local_heights()
        
        # Push Robots (Domain Randomization)
        # 物理上其实应该加力或者力矩，但是这里只是出现“结果”，即把机器人的速度施加一个干扰    
        if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()

        if self.cfg.domain_rand.disturbance and (self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
            self._disturbance_robots()

    def _process_phase(self):
        """Updates the phase variables (phase_time and phase) for all actors in the environment to track the progression of a periodic gait cycle, specifically a trot gait. 
        These phase values are used to coordinate leg movements for stable and natural locomotion."""
        # self.phase_time: The normalized phase time (in [0, 1]), tracking the current point in the gait cycle.
        self.phase_time = torch.fmod(self.frequency*self.dt + self.phase_time,1.0)
        self.phase = 2*torch.pi*self.phase_time+self.trot_gait
    
    def _process_rigid_shape_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
            
            作用​​：在环境创建时，修改或随机化刚体形状的物理属性（每个环境的属性可以不同）。
            ​​核心参数​​：
                props：当前环境中所有刚体形状的属性列表（类型为 gymapi.RigidShapeProperties）。
                env_id：当前环境的ID（从0开始）。
            ​​返回值​​：修改后的刚体属性列表。
        """
        # 随机化摩擦力（Friction）
        if self.cfg.domain_rand.randomize_friction:
            # 初始化阶段（env_id == 0）
            # ​​分桶策略​​：生成64个随机摩擦系数（friction_buckets），范围由 friction_range 指定（如 [0.5, 1.5]）。
            # ​​分配桶ID​​：为每个环境随机分配一个桶ID（bucket_ids），共 self.num_envs 个。
            # ​​存储系数​​：根据桶ID从 friction_buckets 中取出对应的摩擦系数，存入 self.friction_coeffs。
            if env_id==0: 
                # prepare friction randomization
                #  # 初始化随机摩擦系数
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(friction_range[0], friction_range[1], (num_buckets,1), device='cpu')
                self.friction_coeffs = friction_buckets[bucket_ids]
     
            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        
        # 随机化弹性系数（Restitution）​
        if self.cfg.domain_rand.randomize_restitution:
            if env_id==0:
                # prepare friction randomization
                restitution_range = self.cfg.domain_rand.restitution_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                restitution_buckets = torch_rand_float(restitution_range[0], restitution_range[1], (num_buckets,1), device='cpu')
                self.restitution_coeffs = restitution_buckets[bucket_ids]
     
            for s in range(len(props)):
                props[s].restitution = self.restitution_coeffs[env_id]

        return props
    
    def _process_rigid_body_props(self, props, env_id):
     
        if self.cfg.domain_rand.randomize_base_mass:
            rng_mass = self.cfg.domain_rand.added_mass_range
            rand_mass = np.random.uniform(rng_mass[0], rng_mass[1], size=(1, ))
            props[0].mass += rand_mass
        else:
            rand_mass = np.zeros((1, ))
        
        if self.cfg.domain_rand.randomize_base_com:
            rng_com = self.cfg.domain_rand.added_com_range
            rand_com = np.random.uniform(rng_com[0], rng_com[1], size=(3, )) # x,y,z
            props[0].com += gymapi.Vec3(*rand_com)
        else:
            rand_com = np.zeros(3)
        mass_params = np.concatenate([rand_mass, rand_com])

        return props, mass_params
    
    def _process_dof_props(self, props, env_id):
        """ Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id==0:
            self.dof_pos_limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False)
            self.dof_vel_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            self.torque_limits = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                self.dof_vel_limits[i] = props["velocity"][i].item()
                self.torque_limits[i] = props["effort"][i].item()
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
        return props
    
    def _low_pass_action_filter(self, actions):
        actons_filtered = self.last_actions * 0.2 + actions * 0.8
        return actons_filtered
    
    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
            
        domain rand 细节：
            1  time delay 2 kp kd 3 motor strength
        """
        
        # Applies a low-pass filter to the actions to smooth them, reducing jitter or high-frequency oscillations.
        if self.cfg.control.use_filter:
            actions = self._low_pass_action_filter(actions)

        # pd controller
        actions_scaled = actions[:, :12] * self.cfg.control.action_scale
        actions_scaled[:, [0, 3, 6, 9]] *= self.cfg.control.hip_scale_reduction

        # if self.cfg.domain_rand.randomize_lag_timesteps:
        #     self.lag_buffer = self.lag_buffer[1:] + [actions_scaled.clone()]
        #     joint_pos_target = self.lag_buffer[0] + self.default_dof_pos
        # else:
        #     joint_pos_target = actions_scaled + self.default_dof_pos

        # Applies action lag for domain randomization (if enabled) or directly computes joint position targets.
        
        if self.cfg.domain_rand.randomize_lag_timesteps:
            # here, lag_buffer: A tensor of shape (num_envs, lag_length, num_dofs, storing a history of scaled actions.
            # note we need to reshape actions_scaled to (num_envs, 1, 12) for concatenation.
            self.lag_buffer = torch.cat([self.lag_buffer[:,1:,:].clone(),actions_scaled.unsqueeze(1).clone()],dim=1)
            # Selects a delayed action for each environment, shape (num_envs, 12).
            # default_dof_pos: specifying the default joint positions
            joint_pos_target = self.lag_buffer[self.num_envs_indexes,self.randomized_lag,:] + self.default_dof_pos 
        else:
            joint_pos_target = actions_scaled + self.default_dof_pos

        # joint_pos_target = torch.clamp(joint_pos_target,self.dof_pos-1,self.dof_pos+1)

        control_type = self.cfg.control.control_type
        if control_type=="P":
            if not self.cfg.domain_rand.randomize_kpkd:  # TODO add strength to gain directly
                torques = self.p_gains*(joint_pos_target- self.dof_pos) - self.d_gains*self.dof_vel
            else:
                torques = self.kp_factor * self.p_gains*(joint_pos_target - self.dof_pos) - self.kd_factor * self.d_gains*self.dof_vel
        elif control_type=="V":
            torques = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        
        torques = torques * self.motor_strength
        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def check_termination(self):
        """ Check if environments need to be reset
        """
        # Sets reset_buf to True for environments where any specified rigid body experiences contact forces exceeding 1.0 Newton, indicating a failure state (e.g., fall or collision).
        # self.contact_forces: Tensor of contact forces, shape (num_envs, num_bodies, 3)
        # self.termination_contact_indices: List of body indices (e.g., [0, 1, 2]) where excessive forces trigger termination. This is defined in Config
        # torch.norm(..., dim=-1): Computes the Euclidean norm of each force vector, shape (num_envs, len(termination_contact_indices)).
        # > 1.: Creates a boolean tensor, True where the force magnitude exceeds 1.0 Newton, shape (num_envs, len(termination_contact_indices)).
        # torch.any(..., dim=1): Checks if any body in each environment has excessive force, reducing to shape (num_envs,).
        # True if at least one specified body has a contact force norm > 1.0.   
        # self.reset_buf: Boolean tensor, shape (num_envs,), set to True for environments needing reset due to contact violations.
        # self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.,
        #                            dim=1)
        
        # # Sets time_out_buf to True for environments that exceed the maximum episode length, indicating a time-out termination.
        # self.time_out_buf = self.episode_length_buf > self.max_episode_length  # no terminal reward for time-outs
        
        # # Updates reset_buf to include environments that need resetting due to either contact force violations or time-outs.
        # self.reset_buf = self.time_out_buf

        self.game_out_buf = self.game_length_buf > self.max_episode_length  # no terminal reward for time-outs
        self.time_out_buf = self.game_out_buf.repeat_interleave(self.num_robots, dim=0) # repeat for each robot in the game
        self.reset_buf = self.time_out_buf

    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            # print('reward name:',name)
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_cost(self):
        self.cost_buf[:] = 0
        for i in range(len(self.cost_functions)):
            name = self.cost_names[i]
            cost = self.cost_functions[i]() * self.dt #self.cost_scales[name]
            self.cost_buf[:,i] += cost
            self.cost_episode_sums[name] += cost
    
    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._update_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        
        if len(env_ids) == 0:
            return
        game_ids = self.game_out_buf.nonzero(as_tuple=False).flatten() # game ids that need to be reset

        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids, game_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
            self._update_command_curriculum(env_ids)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        # reset buffers
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.last_torques[env_ids] = 0.
        self.last_root_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 0
        self.obs_history_buf[env_ids, :, :] = 0.
        self.contact_buf[env_ids, :, :] = 0.
        self.action_history_buf[env_ids, :, :] = 0.

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        for key in self.cost_episode_sums.keys():
            self.extras["episode"]['cost_'+ key] = torch.mean(self.cost_episode_sums[key][env_ids]) / self.max_episode_length_s
            self.cost_episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        #if self.cfg.commands.curriculum:
            #self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        # for i in range(len(self.lag_buffer)):
        #     self.lag_buffer[i][env_ids, :] = 0
        self.lag_buffer[env_ids,:,:] = 0
        self.phase[env_ids,:] = 0
        self.phase_time[env_ids,:] = 0
        self.nav_rew_ten[env_ids] = 0
        # reset hunting targets when robot is reset, and update commands for the reset robots.
        
        self._resample_hunting_targets(env_ids, game_ids)
        self._update_commands(env_ids)

    def reset(self):
        """ Reset all robots"""
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        obs,_,_, _, _,_= self.step(
            torch.zeros(self.num_envs, self.num_actions, device=self.device, requires_grad=False))
        return obs
    
    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position (x,y) random aroun the env origin
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            # self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
            mask1 = (env_ids + 1) % 3 == 1
            mask2 = (env_ids + 1) % 3 == 2
            mask3 = (env_ids + 1) % 3 == 0
            if mask1.any():
                self.root_states[env_ids[mask1], :2] += torch_rand_float(-1.2, -0.6, (mask1.sum(), 2), device=self.device)
            if mask2.any():
                self.root_states[env_ids[mask2], :2] += torch_rand_float(-0.4, 0.4, (mask2.sum(), 2), device=self.device)
            if mask3.any():
                self.root_states[env_ids[mask3], :2] += torch_rand_float(0.6, 1.2, (mask3.sum(), 2), device=self.device)
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel
        # random orientation
        self.root_states[env_ids, 3:7] = random_quat(torch_rand_float(0, 1, (len(env_ids), 4), device=self.device))
        # random height
        self.root_states[env_ids, 2:3] += torch_rand_float(0, 0.2, (len(env_ids), 1), device=self.device) 
        
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    
    def _reset_dofs(self, env_ids):
        """ Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dof), device=self.device)
        self.dof_vel[env_ids] = 0.

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,
                                              gymtorch.unwrap_tensor(self.dof_state),
                                              gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        if self.cfg.depth.use_camera:
            self.graphics_device_id = self.sim_device_id # required in headless mode
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def _create_ground_plane(self):
        """ Adds a ground plane to the simulation, sets friction and restitution based on the cfg.
        """
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)
    
    def _create_heightfield(self):
        """ Adds a heightfield terrain to the simulation, sets parameters based on the cfg.
        """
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
        """ Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
            Creates a triangle mesh (trimesh) terrain in the Isaac Gym simulation, 
            using vertices and triangles defined in self.terrain, and configures its physical properties (e.g., friction, restitution).
        """
        # Creates a TriangleMeshParams object to configure the trimesh terrain. 
        # A class provided by Isaac Gym to specify properties of a triangle mesh, such as vertex and triangle counts, transform, and physical properties.
        tm_params = gymapi.TriangleMeshParams() 
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]
        tm_params.transform.p.x = -self.terrain.cfg.border_size 
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        self.gym.add_triangle_mesh(self.sim, self.terrain.vertices.flatten(order='C'), self.terrain.triangles.flatten(order='C'), tm_params)   
        self.height_samples = torch.tensor(self.terrain.heightsamples, dtype=torch.int16).view(self.terrain.tot_rows, self.terrain.tot_cols).to(self.device)
        self.terrain.obstacles_tensor = self.terrain.obstacles_tensor.to(self.device)

    def _prepare_reward_function(self):
        """ Prepares a list of reward functions, whcih will be called to compute the total reward.
            Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key) 
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums 
        # 这个主要用于后续调用，来判断是否update课程
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}
        
    def _prepare_cost_function(self):
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.cost_scales.keys()):
            scale = self.cost_scales[key]
            if scale==0:
                self.cost_scales.pop(key) 
            # else:
            #     self.cost_scales[key] *= self.dt

        self.cost_functions = []
        self.cost_names = []
        self.cost_k_values = []
        self.cost_d_values_tensor = []

        for name,scale in self.cost_scales.items():
            self.cost_names.append(name)
            name = '_cost_' + name
            print('cost name:',name)
            print('cost k value:',scale)
            self.cost_functions.append(getattr(self, name))
            self.cost_k_values.append(float(scale))

        for name,value in self.cost_d_values.items():
            print('cost name:',name)
            print('cost d value:',value)
            self.cost_d_values_tensor.append(float(value))

        self.cost_k_values = torch.FloatTensor(self.cost_k_values).view(1,-1).to(self.device)
        self.cost_d_values_tensor = torch.FloatTensor(self.cost_d_values_tensor).view(1,1,-1).to(self.device)

        self.cost_episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                                  for name in self.cost_scales.keys()}

    def _get_env_origins(self):
        """ Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
            Otherwise create a grid.
            为多个并行环境设置初始坐标原点（env_origins），决定每个环境中机器人的起始位置。
            ​地形模式​​（heightfield/trimesh）：根据预设地形平台定义原点。
            ​网格模式​​（默认）：将环境均匀排列在2D网格上。
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True # 标记使用地形自定义原点
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False) # 初始化​​：创建形状为(num_envs, 3)的全零张量，存储每个环境的(x, y, z)原点坐标。
            
            # 地形难度控制​
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level # 允许的最大地形难度等级（从配置中读取）。
            if not self.cfg.terrain.curriculum or self.cfg.terrain.play: max_init_level = self.cfg.terrain.num_rows - 1 # ​​无课程学习时​​：直接使用最大地形行数num_rows - 1（即所有地形均可用）。
            
            # 随机分配地形等级和类型​
            # 为每个环境随机分配一个地形难度等级（0到max_init_level），但限制为偶数
            max_even_level = (max_init_level // 2) * 2  # Ensure max level is even
            random_even_levels = torch.randint(0, max_even_level//2 + 1, (self.num_games,), device=self.device) * 2
            self.terrain_levels = random_even_levels.repeat_interleave(self.num_robots)

            #将环境均匀分配到不同地形类型（列）。
            self.terrain_types = torch.div(torch.arange(self.num_games, device=self.device), (self.num_games/self.cfg.terrain.num_cols), rounding_mode='floor').repeat_interleave(self.num_robots).to(torch.long) 
            self.max_terrain_level = self.cfg.terrain.num_rows
            # 设置地形原点​
            # 从地形数据中加载所有可能的原点坐标（形状为(num_rows, num_cols, 3)）
            self.terrain_origins = torch.tensor(self.terrain.env_origins.tolist(), dtype=torch.float, device=self.device)
            # 根据terrain_levels和terrain_types选择每个环境的原点。
            # num_rows 对应难度等级，num_cols 对应地形类型。
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]
        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs]
            self.env_origins[:, 2] = 0.
    
    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt # The time interval at which the RL policy outputs actions. Often, self.cfg.control.decimation=4, and self.sim_params.dt = 0.005, so the frequency is 50Hz(0.02s).
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.cost_scales = class_to_dict(self.cfg.costs.scales)
        self.cost_d_values = class_to_dict(self.cfg.costs.d_values)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
        
        # global counter 是否该类似这个
        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_debug_vis(self):
        """ Draws visualizations for dubugging (slows down simulation a lot).
            Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.clear_lines(self.viewer)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        for i in range(self.num_envs):
            base_pos = (self.root_states[i, :3]).cpu()
            heights = self.measured_heights[i].cpu()
            height_points = quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu()
            for j in range(heights.shape[0]):
                x = height_points[j, 0] + base_pos[0]
                y = height_points[j, 1] + base_pos[1]
                z = heights[j]
                sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)
        # draw depth image with window created by cv2
        if self.cfg.depth.use_camera:
            window_name = "Depth Image"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image", self.depth_buffer[self.lookat_id, -1].cup() + 0.5)
            cv2.waitKey(1) 

    def _draw_goals(self):
        """ Draw destination in viewer
        """
        sphere_geom = gymutil.WireframeSphereGeometry(0.1, 8, 8, None, color=(1, 0, 0))
        for i in range(min(len(self.hunting_targets), len(self.envs))):
            goal = self.hunting_targets[i]
            pose = gymapi.Transform(gymapi.Vec3(goal[0], goal[1], goal[2]), r=None)
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], pose)   
        
    def _init_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        
        该函数的目的是在机器人或仿真环境中初始化测量高度的采样点（在基坐标系下）。返回的结果是一个张量，其形状为 (num_envs, num_height_points, 3)，其中：
        num_envs 表示环境的数量；
        num_height_points 表示每个环境中测量高度的点数；
        3 指每个点在三维空间中的坐标值 (x, y, z)，不过在此函数中只有x与y被赋值，z默认值为0
        """
        
        # 从配置文件中获取 self.cfg.terrain.measured_points_y 与 self.cfg.terrain.measured_points_x 数组，将其转换为 PyTorch 张量。
        # 指定 device=self.device，保证张量存储在期望的设备（例如 GPU）上，并且通过设置 requires_grad=False 表示这些张量不需要梯度计算。
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        # 使用 torch.meshgrid 生成二维网格，其中 grid_x 存储 x 坐标的重复值，而 grid_y 存储 y 坐标的重复值。
        grid_x, grid_y = torch.meshgrid(x, y)
        # 使用 numel() 方法获取 grid_x 中所有元素的数量，这个值就是采样点的总数，并存入 self.num_height_points。
        self.num_height_points = grid_x.numel()
        # 创建一个全 0 张量 points，形状为 (num_envs, num_height_points, 3)，用于存储所有环境中每个测量点的三维坐标信息。
        # 这里 num_envs 表示环境数量，而 3 表示每个采样点(对应 x, y, z 三个分量)，注意，这里的x,y都是相对于身体坐标系而言的。
        points = torch.zeros(self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False)
        
        forward_mask = (torch.abs(grid_y) <= 0.3) & ( grid_x >= 0.) & (grid_x < 0.5)
        forward_indices_2d = torch.nonzero(forward_mask, as_tuple=True)
        self.forward_indices = forward_indices_2d[0] * grid_y.size(1) + forward_indices_2d[1]

        points[:, :, 0] = grid_x.flatten() # 通过调用 flatten() 方法，将生成的网格转换为一维数组，进而将 x 坐标值赋给 points 张量中第三个维度的索引 0（表示 x 轴）。
        points[:, :, 1] = grid_y.flatten() # 同理，将 y 坐标值赋给 points 张量中第三个维度的索引 1（表示 y 轴）。
        
        # Initialize heights tensor
        self.heights = torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        self.obstacle_mask = torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        return points
    
    def _init_base_height_points(self):
        """ Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_base_height_points, 3)
        本函数用于初始化在基坐标系下采样高度测量点的三维坐标数据。
            返回的张量形状为 (num_envs, self.num_base_height_points, 3)，其中：
            num_envs 表示环境的数量。
            self.num_base_height_points 是各个环境中采样点的总数。
            3 表示每个点在三维空间中的坐标存储形式，依次为 x、y、z 坐标。
        """
        y = torch.tensor([-0.2, -0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15, 0.2], device=self.device, requires_grad=False)
        x = torch.tensor([-0.15, -0.1, -0.05, 0., 0.05, 0.1, 0.15], device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y)

        self.num_base_height_points = grid_x.numel()
        points = torch.zeros(self.num_envs, self.num_base_height_points, 3, device=self.device, requires_grad=False)
        points[:, :, 0] = grid_x.flatten()
        points[:, :, 1] = grid_y.flatten()
        return points
    
    def _get_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw
            Heights are stored in self.measured_heights (via _post_physics_step_callback) and used in:
            compute_observations (e.g., included in obs_buf for terrain perception).
            compute_reward (e.g., penalizing foot clearance below terrain).

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        
        # # Returns zero heights for a flat plane or raises an error for no terrain.
        if self.cfg.terrain.mesh_type == 'plane':
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")
        
        # Transforms the predefined height_points to world coordinates by applying the robot’s yaw rotation and base position offset.
        # self.base_quat: Tensor of shape (num_envs, 4), the robot’s base orientation (from post_physics_step).
        # .repeat(1, self.num_height_points): Repeats quaternions for each height point, shape (num_envs, num_height_points * 4)
        # self.height_points: Tensor of sampling points relative to the robot’s base, shape (num_envs, num_height_points, 3). Note: the z here are all zero
        # quat_apply_yaw: A utility function that rotates vectors by the yaw component of a quaternion, ignoring roll and pitch.
        # self.root_states[:, :3]: Robot base position [x, y, z], shape (num_envs, 3)
        # points = rotated_points + base_position: Offsets rotated points by the robot’s position, yielding world coordinates, shape (num_envs, num_height_points, 3).

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (self.root_states[:, :3]).unsqueeze(1)

        
        # Converts world-coordinate points to indices in the height_samples grid, ensuring valid access.
        # 给定世界坐标(x,y)，获得高度height
        # self.terrain.cfg.border_size: An offset (meters, e.g., 25.0) for the terrain’s coordinate system, ensuring points align with the heightfield grid.
        # points += border_size: Shifts points to account for the terrain’s border, shape (num_envs, num_height_points, 3). The border is also used in terrain generation, see Terrain class's add_terrain_to_map
        points += self.terrain.cfg.border_size
        # self.terrain.cfg.horizontal_scale: The real-world distance (meters) per grid cell in height_samples
        # points / horizontal_scale: Converts world coordinates (meters) to grid indices (unitless).
        points = (points/self.terrain.cfg.horizontal_scale).long()
        # Extracts x-coordinates and y-coordinates, shape (num_envs * num_height_points,)
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        # Clips x/y-indices toto avoid out-of-bounds access (reserving one index for interpolation).
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        # Interpolates terrain heights at the sampled points using a conservative minimum of nearby grid points.
        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        # heights: Shape (num_envs * num_height_points,), containing interpolated heights.
        # .view(self.num_envs, -1): Reshapes to (num_envs, num_height_points), restoring the per-environment structure.
        # self.terrain.cfg.vertical_scale: The real-world height (meters) per unit in height_samples (e.g., 0.01m).
        # heights * vertical_scale: Converts heights from heightfield units to meters.
        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
    
    def _get_feet_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        
        # Returns zero heights for a flat plane or raises an error for no terrain.
        # eturns foot z-coordinates for a flat plane or raises an error for no terrain.
        if self.cfg.terrain.mesh_type == 'plane':
            return self.feet_pos[:, :, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        # Selects foot positions as sampling points for terrain height queries.
        if env_ids:
            points = self.feet_pos[env_ids].clone()
        else:
            points = self.feet_pos.clone()

        # Converts foot positions to indices in the height_samples grid, ensuring valid access.
        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        # Interpolates terrain heights at foot positions by averaging three nearby grid points.
        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        # heights = torch.min(heights1, heights2)
        # heights = torch.min(heights, heights3)
        heights = (heights1 + heights2 + heights3) / 3
        # Reshapes the heights tensor and scales it to real-world units.
        heights = heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        # Computes the height of each foot above the terrain by subtracting terrain heights from foot z-coordinates.
        feet_height =  self.feet_pos[:, :, 2] - heights

        return feet_height
    
    def _get_feet_local_heights(self, env_ids=None):
        '''
        Computes the z-coordinate (height) of each foot in the robot’s body frame by transforming foot positions from world coordinates to the base frame, 
        accounting for the robot’s position and orientation. 
        These heights are used for terrain-aware locomotion, typically in observations or rewards.
        '''
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])

        return footpos_in_body_frame[:,:,2].view(self.num_envs,-1)
    
    #------------ curriculum ----------------
    def _push_robots(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] = torch_rand_float(-max_vel, max_vel, (self.num_envs, 2), device=self.device) # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _disturbance_robots(self):
        """ Random add disturbance force to the robots.
        """
        
        # Generates random force vectors for each environment within the specified range. Shape: (num_envs, 3)
        disturbance = torch_rand_float(self.cfg.domain_rand.disturbance_range[0], self.cfg.domain_rand.disturbance_range[1], (self.num_envs, 3), device=self.device)
        # self.disturbance: A tensor storing forces for all rigid bodies in each environment, shape (num_envs, num_bodies, 3), defined in _init_buffers
        self.disturbance[:, 0, :] = disturbance
        # Applies the disturbance forces to the simulation’s rigid bodies in the local coordinate space.
        # apply_rigid_body_force_tensors: Applies forces and/or torques to rigid bodies for the immediate timestep, in Newtons.
        self.gym.apply_rigid_body_force_tensors(self.sim, forceTensor=gymtorch.unwrap_tensor(self.disturbance), space=gymapi.CoordinateSpace.LOCAL_SPACE)

    def _resample_hunting_targets(self, env_ids, game_ids):
        """ Randommly select hunting targets of some environments

        Args:
            env_ids (List[int]): Environments ids for which new targets are needed
            game_ids (List[int]): Game ids for which new targets are needed
        """
        target_distance = torch_rand_float(self.cfg.commands.ranges.distance[0], self.cfg.commands.ranges.distance[1], (len(game_ids), 1), device=self.device)
        front_range = [np.pi/6, -np.pi/6]  # [30°, -30°] 
        back_range = [5*np.pi/6, 7*np.pi/6]  # [150°, 210°]
        back = torch.rand(len(game_ids), 1, device=self.device) < 0.5 
        front_angles = torch_rand_float(front_range[1], front_range[0], (len(game_ids), 1), device=self.device)
        back_angles = torch_rand_float(back_range[0], back_range[1], (len(game_ids), 1), device=self.device)
        target_direction = torch.where(back, front_angles, back_angles)
        self.game_targets[game_ids, 0:1] = self.root_states[game_ids * self.num_robots, 0:1] + target_distance * torch.cos(target_direction)
        self.game_targets[game_ids, 1:2] = self.root_states[game_ids * self.num_robots, 1:2] + target_distance * torch.sin(target_direction)
        self.hunting_targets[env_ids] = self.game_targets[game_ids].repeat_interleave(self.num_robots, dim=0)

        self.game_length_buf[env_ids // self.num_robots] = 0
        self.game_out_buf[env_ids // self.num_robots] = 0
        

        # target_distance = torch_rand_float(self.cfg.commands.ranges.distance[0], self.cfg.commands.ranges.distance[1], (len(env_ids), 1), device=self.device)  # Random distance between 2-5m
        # # target_direction = torch_rand_float(self.cfg.commands.ranges.direction[0], self.cfg.commands.ranges.direction[1], (len(env_ids), 1), device=self.device)  # Random angle

        # # Sample from two angle ranges: [45, -45] (front sectors) and [135, 225] (back sectors)
        # # Convert degrees to radians
        # front_range = [np.pi/6, -np.pi/6]  # [30°, -30°] 
        # back_range = [5*np.pi/6, 7*np.pi/6]  # [150°, 210°]

        # # Randomly choose between front and back sectors for each environment
        # use_front = torch.rand(len(env_ids), 1, device=self.device) < 0.5

        # # Sample angles from respective ranges
        # front_angles = torch_rand_float(front_range[1], front_range[0], (len(env_ids), 1), device=self.device)
        # back_angles = torch_rand_float(back_range[0], back_range[1], (len(env_ids), 1), device=self.device)

        # # Select appropriate angles based on the random choice
        # target_direction = torch.where(use_front, front_angles, back_angles)
        
        # # Calculate destination in world coordinates
        # self.hunting_targets[env_ids, 0:1] = self.root_states[env_ids, 0:1] + target_distance * torch.cos(target_direction)
        # self.hunting_targets[env_ids, 1:2] = self.root_states[env_ids, 1:2] + target_distance * torch.sin(target_direction)

        # self.init_distance_to_target[env_ids] = torch.norm(self.hunting_targets[env_ids, :2] - self.root_states[env_ids, :2], dim=1)

        if self.draw_goal:
            self.gym.clear_lines(self.viewer)
            self._draw_goals()


    def _update_commands(self, env_ids):
        """ Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        self.commands[env_ids, :2] = self.base_target_norm[env_ids, :2]

    def _update_terrain_curriculum(self, env_ids, game_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
            game_ids (List[int]): ids of games being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        
        # move_up = (torch.square(self.distance_to_hunting[env_ids]).squeeze() < 0.1)
        # move_down = (torch.square(self.distance_to_hunting[env_ids]).squeeze() >= 1.) * ~move_up
        move_up = self.encircle[game_ids * self.num_robots] > 0.8
        move_down = (self.encircle[game_ids * self.num_robots] < 0.4) * ~move_up
        
        # Adjusts terrain_levels for reset environments, incrementing for move_up and decrementing for move_down. 
        self.terrain_levels[env_ids] += 2 * move_up.repeat_interleave(self.num_robots) - 2 * move_down.repeat_interleave(self.num_robots)
        # Robots that solve the last level are sent to a random one
        # torch.where(condition, if_true, if_false): Selects random levels for condition=True, clipped levels otherwise.
        # Ensures terrain_levels stay within valid bounds, randomizing levels for robots that exceed the maximum and clipping negative levels to zero.
        # self.max_terrain_level: Maximum terrain level
        self.terrain_levels[env_ids] = torch.clip(self.terrain_levels[env_ids], 0, self.max_terrain_level - 1)

        # Updates the origin positions of reset environments to match their new terrain levels and types.
        # row : terrain level; column : terrain type
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
    
    def _update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if torch.mean(self.episode_sums["lin_vel"][env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["lin_vel"]:
            self.command_ranges["lin_vel"][0] = np.clip(self.command_ranges["lin_vel"][0] - 0.1, self.cfg.commands.min_speed_curriculum, 0.)
            self.command_ranges["lin_vel"][1] = np.clip(self.command_ranges["lin_vel"][1] + 0.1, 0., self.cfg.commands.max_speed_curriculum)

    # def _update_command_curriculum(self, env_ids):
    #     if not self.init_done:
    #         return

        # Initialize curriculum tensor if it doesn't exist
        if not hasattr(self, 'curriculum_values'):
            # Initialize with default values from config
            self.curriculum_values = torch.ones(self.num_envs, device=self.device, dtype=torch.float32) * self.cfg.commands.ranges.distance[0]

        distance = torch.norm(self.root_states[env_ids, :2] - self.hunting_targets[env_ids, :2], dim=-1)
        success_value = torch.tensor(0.5, device=self.device, dtype=torch.float32)
        neutral_value = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        failure_value = torch.tensor(-0.5, device=self.device, dtype=torch.float32)
        
        # Get the current curriculum values for these envs
        current_values = self.curriculum_values[env_ids]
        
        # Update based on performance
        distance_check = torch.where(
            distance <= current_values * 0.2,
            success_value,
            torch.where(
                (distance > current_values * 0.2) & (distance <= current_values * 0.8),
                neutral_value, 
                failure_value
            )
        )
        
        # Update and clip the curriculum values
        self.curriculum_values[env_ids] = torch.clamp(
            current_values + distance_check,
            min=1.0,
            max=5.0
        )
        
        # Update the command ranges based on the curriculum
        self.command_ranges["distance"][0] = self.curriculum_values.min().item()
        self.command_ranges["distance"][1] = self.curriculum_values.max().item()



    def _get_base_heights(self, env_ids=None):
        """ Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == 'plane':
            return self.root_states[:, 2].clone()
        elif self.cfg.terrain.mesh_type == 'none':
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(self.base_quat[env_ids].repeat(1, self.num_base_height_points), self.base_height_points[env_ids]) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_base_height_points), self.base_height_points) + (self.root_states[:, :3]).unsqueeze(1)


        points += self.terrain.cfg.border_size
        points = (points/self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0]-2)
        py = torch.clip(py, 0, self.height_samples.shape[1]-2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px+1, py]
        heights3 = self.height_samples[px, py+1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)
        # heights = (heights1 + heights2 + heights3) / 3

        base_height =  heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale
        base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - base_height, dim=1)

        return base_height

    #------------ reward functions----------------
    def _reward_lin_vel_z_up(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_ang_vel_xy_up(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_orientation_up(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)

    def _reward_base_height_up(self):
        # Penalize base height away from target
        base_height = self._get_base_heights()
        return torch.square(base_height - self.cfg.rewards.base_height_target)*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_foot_clearance_up(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        #no_contact = 1.*(self.contact_filt == 0)

        clearance_reward = height_error * foot_leteral_vel 
        
        return torch.sum(clearance_reward, dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)
    
    def _reward_foot_slide_up(self):
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        
        cost_slide = torch.sum(self.contact_filt * foot_leteral_vel, dim=1)*torch.clamp(-self.projected_gravity[:,2],0,1)
        return cost_slide
    
    def _reward_stumble_up(self):
        # Penalize feet hitting vertical surfaces

        return torch.clamp(-self.projected_gravity[:,2],0,1)*(torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1))
    
    def _reward_collision_up(self):
        # Penalize collisions on selected bodies
        return torch.clamp(-self.projected_gravity[:,2],0,1)*torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_foot_mirror_up(self):
        diff1 = torch.sum(torch.square(self.dof_pos[:,[0,1,2]] - self.dof_pos[:,[9,10,11]]),dim=-1)
        diff2 = torch.sum(torch.square(self.dof_pos[:,[3,4,5]] - self.dof_pos[:,[6,7,8]]),dim=-1)
        return 0.5*torch.clamp(-self.projected_gravity[:,2],0,1)*(diff1 + diff2)
    
    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.clamp(-self.projected_gravity[:,2],0,1)*torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  100).clip(min=0.), dim=1)

    
    def _reward_upward(self):
        return 1 - self.projected_gravity[:,2]
    
    def _reward_has_contact(self):
        contact_filt = 1.*self.contact_filt
        return(self.encircle > 0.9)*torch.sum(contact_filt,dim=-1)/4 
    
    def _reward_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (self.encircle > 0.97)

    def _reward_stand_nice(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (1 - self.projected_gravity[:,2]) * (self.encircle > 0.97)
    
    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])
    
    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
    
    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    # def _reward_base_height(self):
    #     # Penalize base height away from target
    #     base_height = torch.mean(self.root_states[:, 2].unsqueeze(1) - self.measured_heights, dim=1)
    #     return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = self._get_base_heights()
        return torch.square(base_height - self.cfg.rewards.base_height_target)
    
    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)
    
    def _reward_powers(self):
        # Penalize torques
        return torch.sum(torch.abs(self.torques)*torch.abs(self.dof_vel), dim=1)
        #return torch.sum(torch.multiply(self.torques, self.dof_vel), dim=1)

    def _reward_powers_dist(self):
        # Penalize power dist
        return torch.var(self.torques*self.dof_vel, dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)
    
    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)
    
    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
    
    def _reward_action_smoothness(self):
        return  torch.sum(torch.square(self.action_history_buf[:,-1,:] - 2*self.action_history_buf[:,-2,:]+self.action_history_buf[:,-3,:]), dim=1)
    
    def _reward_collision(self):
        # Penalize collisions on selected bodies
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf
    
    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)
    
    def _reward_no_obstacle_in_front(self):
        # Penalize obstacle in front
        forward_heights = self.obstacle_mask[:, self.forward_indices]
        num_y_points = len([y for y in self.cfg.terrain.measured_points_y if abs(y) <= 0.3])
        num_x_points = len([x for x in self.cfg.terrain.measured_points_x if 0 <= x < 0.5])
        forward_heights_2d = forward_heights.view(self.num_envs, num_x_points, num_y_points)
        obstacle_detected = (forward_heights_2d == 1.).any(dim=(1, 2))
        self.no_obstacle_in_front = 1. * (obstacle_detected)
        return self.no_obstacle_in_front
    
    def _reward_forward_motion_ratio(self):
        # Reward forward motion
        vel_norm = torch.norm(self.base_lin_vel[:, :2], dim=1)
        lin_vel = self.base_lin_vel[:, :2] / (vel_norm.unsqueeze(1) + 1e-6)
        cos_sim = torch.sum(lin_vel * self.forward_vec[:, :2], dim=1)
        forward = cos_sim > 0.75
        return forward * (1 - torch.exp(-torch.square(vel_norm)/0.25))

    def _reward_forward_with_no_obstacle(self):
        # Reward forward motion when there are no obstacles in front
        return self.no_obstacle_in_front * self.forward_motion_ratio

    # def _reward_ang_vel(self):
    #     # Allow angular velocity when there are obstacles in front
    #     forward_heights = self.heights[:, self.forward_indices]
    #     ang_vel = self.base_ang_vel[:, 2]*(forward_heights < -0.75)
    #     return torch.exp(-ang_vel/self.cfg.rewards.tracking_sigma)

    def _reward_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact
        first_contact = (self.feet_air_time > 0.) * contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.5) * first_contact, dim=1) # reward only on first contact with the ground
        #rew_airTime = torch.sum((self.feet_air_time - 0.3) * first_contact, dim=1)
        #rew_airTime = torch.sum((self.feet_air_time - 0.2) * first_contact, dim=1)
        rew_airTime *= self.encircle > 0.9 #no reward for zero command
        self.feet_air_time *= ~contact_filt
        return rew_airTime
    
    def _reward_stumble(self):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2]), dim=1)
    
    def _reward_vertical_contact(self):
        return torch.sum(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2),dim=-1)
        
    def _reward_feet_contact_forces(self):
        # penalize high contact forces
        return torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  self.cfg.rewards.max_contact_force).clip(min=0.), dim=1)
    
    # def _reward_foot_clearance(self):
    #     foot_height = torch.mean(self.foot_positions[:, :, 2].unsqueeze(1).repeat(1,self.num_height_points,1) - self.measured_heights.unsqueeze(2), dim=1)
    #     foot_xy_vel = torch.norm(self.foot_velocities[:,:,:2],dim=-1)
    #     target_height = 0.1 + 0.02
    #     rew_foot_clearance = torch.sum(torch.square(target_height - foot_height) * foot_xy_vel,dim=-1)
    #     return rew_foot_clearance

     
    # def _reward_foot_clearance(self):
    #     cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
    #     footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
    #     footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     for i in range(len(self.feet_indices)):
    #         footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
    #         footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
    #     height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
    #     foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
    #     return torch.sum(height_error * foot_leteral_vel, dim=1)

    def _reward_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        #no_contact = 1.*(self.contact_filt == 0)

        clearance_reward = height_error * foot_leteral_vel 
        
        return torch.sum(clearance_reward, dim=1)
    
    def _reward_foot_slide(self):
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        
        cost_slide = torch.sum(self.contact_filt * foot_leteral_vel, dim=1)
        return cost_slide
    
    def _reward_foot_clearance_hippos(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        hip_pos_scale = (1 + torch.abs(self.dof_pos[:, [0, 3, 6, 9]]))
        return torch.sum(hip_pos_scale * height_error * foot_leteral_vel, dim=1)
    
    def _reward_foot_regular(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        #height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error = torch.exp(-1*(footpos_in_body_frame[:, :, 2] + self.cfg.rewards.base_height_target)/(0.025*self.cfg.rewards.base_height_target)).view(self.num_envs, -1)
        no_contact = 1.*(self.contact_filt == 0)
        return torch.sum(torch.clamp(height_error,0,1) * no_contact, dim=1)
    
    def _reward_hip_pos(self):
        #return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - self.default_dof_pos[:, [0, 3, 6, 9]]), dim=1)
        flag = 1.*(self.encircle == 1.)
        return flag * torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - torch.zeros_like(self.dof_pos[:, [0, 3, 6, 9]])), dim=1)
    
    def _reward_phase_contact(self):
        contact_goal = 1.*(torch.sin(self.phase) > 0.0)
        return torch.mean(torch.abs(1.*self.contact_filt - contact_goal),dim=1)
    
    def _reward_phase_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_point_flag = 1.*(torch.sin(self.phase) < 0.0)

        return torch.mean(height_point_flag * height_error, dim=1)
    
    def _reward_foot_swing_clearance(self):
        # treat foot as swing when no contact
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        no_contact = 1.*(self.contact_filt == 0)

        return torch.sum(height_error * no_contact, dim=1)
    
    
    # def _reward_foot_clearance(self):
    #     cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
    #     footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
    #     footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
    #     for i in range(len(self.feet_indices)):
    #         footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
    #         footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
    #     height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
    #     foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)

    #     contact = self.contact_forces[:, self.feet_indices, 2] > 1.
    #     contact_filt = torch.logical_or(contact, self.last_contacts) 
    #     self.last_contacts = contact
 
    #     foot_leteral_vel = foot_leteral_vel * (1 + contact_filt)

    #     return torch.sum(height_error * foot_leteral_vel, dim=1)
    
    def _reward_foot_width_equlity(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        return 1.*(self.encircle == 1.)*torch.square(width_1 - width_2)
    
    def _reward_foot_dia_enforce(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        dia_1 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,0,:] - footpos_in_body_frame[:,2,:]),dim=-1))
        dia_2 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,1,:] - footpos_in_body_frame[:,3,:]),dim=-1))

        return (torch.square(dia_1 - 0.51) + torch.square(dia_2 - 0.51))/2
    
    def _reward_foot_width_cons(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        return (torch.square(width_1 - 0.3) + torch.square(width_2 - 0.3))/2.
    
    
    def _reward_hip_pos(self):
        #return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - self.default_dof_pos[:, [0, 3, 6, 9]]), dim=1)
        flag = 1.*(self.encircle == 1.)
        return flag * torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - torch.zeros_like(self.dof_pos[:, [0, 3, 6, 9]])), dim=1)
        #return flag * 1.*(torch.abs(torch.sum(self.dof_pos[:, [0, 3, 6, 9]],dim=-1)) > 0.0)

    def _reward_foot_mirror(self):
        diff1 = torch.sum(torch.square(self.dof_pos[:,[0,1,2]] - self.dof_pos[:,[9,10,11]]),dim=-1)
        diff2 = torch.sum(torch.square(self.dof_pos[:,[3,4,5]] - self.dof_pos[:,[6,7,8]]),dim=-1)
        return 0.5*(diff1 + diff2)
    
    def _reward_trot_contact(self):
        contact_filt = 1.*self.contact_filt
        pattern_match1 = torch.mean(torch.abs(contact_filt - self.trot_pattern1),dim=-1)
        pattern_match2 = torch.mean(torch.abs(contact_filt - self.trot_pattern2),dim=-1)
        pattern_match_flag = 1.*(pattern_match1*pattern_match2 > 0)
        return pattern_match_flag*(self.encircle > 0.9)

    #------------ reward functions for navigation ----------------

    def _reward_goal_reaching(self): # Task reward for reaching goal
        norm = torch.norm(self.target[:, :2], dim=1)
        self.reached = torch.clip(torch.exp(-torch.square(norm - self.cfg.commands.ranges.radius)*.5), 0., .7) /.7
        return self.reached
    
    def _reward_goal_direction(self): # Reward velocity in the direction of the goal, with cosine similarity more then 0.5
        vel_norm = torch.norm(self.base_lin_vel[:, :2], dim=1)
        vel_dir = self.base_lin_vel[:, :2] / (torch.norm(self.base_lin_vel[:, :2], dim=1, keepdim=True) + 1e-6)
        base_hunting = self.base_target[:, :2] - self.base_formation_target[:, :2]
        base_hunting_dir = base_hunting / (torch.norm(base_hunting, dim=1, keepdim=True) + 1e-6)
        heading = base_hunting_dir[:, 0] > 0.0
        cos_sim = torch.sum(base_hunting_dir * vel_dir, dim=1)
        direction = (cos_sim > 0.5).float() * heading
        return direction * (1 - torch.exp(-1*vel_norm/0.5))
    
    # def _reward_run(self):
    #     return

    def _reward_encircle(self):
        norm = torch.norm(self.target[:, :2], dim=1)
        target = self.target[:, :2] / (norm.unsqueeze(1) + 1e-6)
        formation_sum = torch.norm(torch.sum(target.view(self.num_games, self.num_robots, 2), dim=1), dim=1)
        encircle = torch.exp(-torch.square(formation_sum))
        single_reach = torch.clip(torch.exp(-torch.square(norm - self.cfg.commands.ranges.radius)/0.25), 0., .98) /.98
        team_reach = torch.mean(single_reach.view(self.num_games, self.num_robots), dim=1)
        self.encircle = (encircle * team_reach).repeat_interleave(self.num_robots)
        return self.encircle
    
    def _reward_not_completed(self):
        not_completed = (self.encircle < 0.8).float()
        return not_completed

    def _reward_completed(self):
        completed = (self.encircle >= 0.8).float()
        return completed

    def _reward_reform(self):
        a_dis = torch.clip(torch.norm(self.base_relative_a_norm[:, :2], dim=1) - self.cfg.commands.ranges.edges, max=0.)
        b_dis = torch.clip(torch.norm(self.base_relative_b_norm[:, :2], dim=1) - self.cfg.commands.ranges.edges, max=0.)
        reform = torch.exp(-torch.square(a_dis/0.25)) + torch.exp(-torch.square(b_dis/0.25))
        return reform

    def _reward_sub_encircle(self):
        norm = torch.norm(self.target[:, :2], dim=1)
        target = self.target[:, :2] / (norm.unsqueeze(1) + 1e-6)
        formation_sum = torch.norm(torch.sum(target.view(self.num_games, self.num_robots, 2), dim=1), dim=1)
        encircle = torch.exp(-torch.square(formation_sum)).repeat_interleave(self.num_robots)
        return encircle

    def _reward_hunting_direction(self): # Reward velocity in the direction of the goal, with cosine similarity more then 0.5
        target_force = self.base_target[:, :2] - (self.base_target_norm[:, :2] * self.cfg.commands.ranges.radius)
        target_force = target_force / torch.clip(torch.norm(target_force, dim=1).unsqueeze(1), min=1.)
        a_force = self.base_relative_a[:, :2] - (self.base_relative_a_norm[:, :2] * self.cfg.commands.ranges.edges)
        b_force = self.base_relative_b[:, :2] - (self.base_relative_b_norm[:, :2] * self.cfg.commands.ranges.edges)
        a_norm = torch.norm(self.base_relative_a[:, :2], dim=1).unsqueeze(1)
        b_norm = torch.norm(self.base_relative_b[:, :2], dim=1).unsqueeze(1)
        a_mask = a_norm < self.cfg.commands.ranges.edges
        b_mask = b_norm < self.cfg.commands.ranges.edges
        target_force = target_force + a_force * a_mask.float() + b_force * b_mask.float()
        # error = torch.norm(target_force, dim=1)
        # reward = torch.exp(-torch.square(error/0.25))
        target_force_norm = torch.norm(target_force, dim=1)
        target_force_dir = target_force / (target_force_norm.unsqueeze(1) + 1e-6)
        forward = target_force_dir[:, 0] > torch.abs(target_force_dir[:, 1])
        vel_dir = self.base_lin_vel[:, :2] / (torch.norm(self.base_lin_vel[:, :2], dim=1, keepdim=True) + 1e-6)
        cos_sim = torch.sum(target_force_dir * vel_dir, dim=1)
        return ((cos_sim > 0.1).float() * forward) * (1 - self.encircle)
    
    def _reward_too_close(self):
        norm_a = torch.norm(self.base_relative_a[:, :2], dim=1)
        norm_b = torch.norm(self.base_relative_b[:, :2], dim=1)
        too_close = (torch.clip(torch.exp(-torch.square(norm_a / 0.15)), 0., .8) / .8) + (torch.clip(torch.exp(-torch.square(norm_b / 0.15)), 0., .8) / .8)
        return too_close

    def _reward_stalling(self):

        # distance_check = torch.sqrt(torch.square(self.root_states[:, :2] - self.destiny[:, :2]), dim=1) > 0.5
        distance_check = (torch.norm(self.base_target[:, :2], dim=1) - self.cfg.commands.ranges.radius) > 0.25
        velocity_check = torch.norm(self.base_lin_vel[:, :2], dim=-1) < 0.1
        angular_velocity_check = torch.norm(self.base_ang_vel[:, :2], dim=-1) < 0.1
        stalling_check = distance_check & (velocity_check & angular_velocity_check) # stalling check is 1 if both conditions are true

        return stalling_check.float()
    
    #------------ reward functions for hunting ----------------

    # def _reward_formation(self):
    #     norm = torch.norm(self.formation[:, :2], dim=1, keepdim=True)
    #     sum = torch.norm(torch.sum((self.formation[:, :2] / (norm + 1e-6)).view(self.num_games, self.num_robots, 2), dim=1), dim=1)
    #     self.formation_reward = torch.exp(-torch.square(sum.repeat_interleave(self.num_robots)/0.25)) * (torch.abs((torch.norm(self.base_target[:, :2], dim=1) - self.cfg.commands.ranges.radius)) < 0.1)
    #     return self.formation_reward

    def _reward_sub_formation(self):
        norm = torch.norm(self.base_formation[:, :2], dim=1)
        error = norm - self.cfg.commands.ranges.radius
        return torch.exp(-torch.square(error/0.25)) * (torch.abs(torch.norm(self.base_target[:, :2], dim=1) - self.cfg.commands.ranges.radius) < 0.1)
    
    #------------ cost functions ----------------
    """
    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    """
    def _cost_feet_contact_forces(self):
        # penalize high contact forces
        return 1.0*(torch.sum((torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) -  100).clip(min=0.), dim=1) > 0)

    def _cost_torque_limit(self):
        # constaint torque over limit
        #return 1.*(torch.sum(1.*(torch.abs(self.torques) > self.torque_limits*self.cfg.rewards.soft_torque_limit),dim=1)>0.0)
        # return 1.*(torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)>0.0)
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)
    
    def _cost_pos_limit(self):
        # upper_limit = 1.*(self.dof_pos > self.dof_pos_limits[:, 1])
        # lower_limit = 1.*(self.dof_pos < self.dof_pos_limits[:, 0])
        # out_limit = 1.*(torch.sum(upper_limit + lower_limit,dim=1) > 0.0)
        # return out_limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.) # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.)
        # return 1.*(torch.sum(out_of_limits, dim=1)>0.0)
        return torch.sum(out_of_limits, dim=1)
   
    def _cost_dof_vel_limits(self):
        # return 1.*(torch.sum(1.*(torch.abs(self.dof_vel) > self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit),dim=1) > 0.0)
        # return 1.*(torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)>0.0)
         return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _cost_vel_smoothness(self):
        return torch.mean(torch.max(torch.zeros_like(self.dof_vel),torch.abs(self.dof_vel) - (self.dof_vel_limits/2.)),dim=1)
    
    def _cost_acc_smoothness(self):
        acc = (self.last_dof_vel - self.dof_vel) / self.dt
        acc_limit = self.dof_vel_limits/(2.*self.dt)
        return 0.1*torch.mean(torch.max(torch.zeros_like(acc),torch.abs(acc) - acc_limit),dim=1)
    
    def _cost_collision(self):
        return  torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
    
    def _cost_feet_contact_forces(self):
        # penalize high contact forces
        return 1.*(torch.sum(1.*(torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1) > self.cfg.rewards.max_contact_force), dim=1) > 0.0)
        # return torch.mean(torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1))
    
    def _cost_stumble(self):
        # Penalize feet hitting vertical surfaces
        return 1.*(torch.sum(1.*(torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2) >\
             5 *torch.abs(self.contact_forces[:, self.feet_indices, 2])), dim=1) > 0.0)

    def _cost_base_height(self):
        # Penalize base height away from target
        # base_height = self._get_base_heights()
        # return 1.*(torch.abs(base_height) < self.cfg.rewards.base_height_target) #+ 1.*(torch.abs(base_height) > self.cfg.rewards.base_height_target) 
        # base_height = self._get_base_heights()
        # return torch.square(base_height - self.cfg.rewards.base_height_target)
        base_height = self._get_base_heights()
        # return 1.*(torch.square(base_height - self.cfg.rewards.base_height_target) > 0.0) 
        return 100*torch.square(base_height - self.cfg.rewards.base_height_target)
    
    
    def _cost_feet_air_time(self):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
       
        first_contact = (self.feet_air_time > 0.) * self.contact_filt
        self.feet_air_time += self.dt
        rew_airTime = torch.sum((self.feet_air_time - 0.2) * first_contact, dim=1)
        rew_airTime *= (self.encircle > 0.9) #no reward for zero command
        self.feet_air_time *= ~self.contact_filt
        return torch.max(torch.zeros_like(rew_airTime),-1.*rew_airTime)#1.*(rew_airTime < 0.0)
    
    def _cost_ang_vel_xy(self):
        ang_vel_xy = 0.01*torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)
        return ang_vel_xy
    
    def _cost_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])
    
    def _cost_torques(self):
        # Penalize torques
        torque_squres = 0.0001*torch.sum(torch.square(self.torques),dim=1)
        return torque_squres
    
    def _cost_action_rate(self):
        action_rate = 0.01*torch.sum(torch.square(self.last_actions - self.actions), dim=1)
        return action_rate
    
    def _cost_walking_style(self):
        # number of contact must greater than 2 at each frame
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        return 1.*(torch.sum(1.*contact_filt,dim=-1) < 3.)
    
    def _cost_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_start_pos), dim=1) * (self.encircle > 0.97)
    
    def _cost_hip_pos(self):
        #return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - self.default_dof_pos[:, [0, 3, 6, 9]]), dim=1)
        # return flag * torch.mean(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - torch.zeros_like(self.dof_pos[:, [0, 3, 6, 9]])), dim=1)
        return torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - 0.0),dim=-1)
    
    def _cost_feet_height(self):
        # Reward high steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts) 
        self.last_contacts = contact

        foot_heights_cost = torch.sum(torch.square(self.dof_pos[:,[2,5,8,11]] - (-2.0)) * (~contact_filt),dim=1)
 
        return foot_heights_cost
    
    def _cost_contact_force_xy(self):
        contact_xy_force_norm = torch.mean(torch.norm(self.contact_forces[:, self.feet_indices, :2],dim=-1),dim=-1)
        return contact_xy_force_norm

    def _cost_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _cost_default_pos(self):
        return torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1)
    
    def _cost_feet_slip(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact
        foot_velocities = torch.square(torch.norm(self.foot_velocities[:, :, 0:2], dim=2).view(self.num_envs, -1))
        rew_slip = torch.mean(contact_filt * foot_velocities, dim=1)
        return rew_slip
    
    def _cost_feet_contact_velocity(self):
        contact = self.contact_forces[:, self.feet_indices, 2] > 1.
        contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact

        foot_velocities = torch.square(self.foot_velocities[:, :, 2].view(self.num_envs, -1))
        rew_contact_force = torch.mean(contact_filt * foot_velocities, dim=1)
        return rew_contact_force
    
    def _cost_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        return torch.sum(height_error * foot_leteral_vel, dim=1)
    
    def _cost_foot_swing_clearance(self):
        # treat foot as swing when no contact
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error *= ~self.contact_filt

        return 10*torch.sum(height_error, dim=1)
    
    def _cost_foot_swing_clearance_cum(self):
        # treat foot as swing when no contact
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)

        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        no_contact = 1.*(1.*self.contact_filt == 0)

        return torch.mean(torch.abs(footpos_in_body_frame[:, :, 2]) * no_contact, dim=1)
    
    def _cost_foot_slide(self):
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        
        cost_slide = torch.mean(self.contact_filt * foot_leteral_vel, dim=1)
        return cost_slide
    
    def _cost_trot_contact(self):
        contact_filt = 1.*self.contact_filt
        pattern_match1 = torch.mean(torch.abs(contact_filt - self.trot_pattern1),dim=-1)
        pattern_match2 = torch.mean(torch.abs(contact_filt - self.trot_pattern2),dim=-1)
        pattern_match_flag = 1.*(pattern_match1*pattern_match2 > 0)
        return pattern_match_flag*(self.encircle > 0.9)
    
    def _cost_phase_contact(self):
        contact_goal = 1.*(torch.sin(self.phase) > 0.0)
        return 1.*(torch.mean(torch.abs(1.*self.contact_filt - contact_goal),dim=1) > 0.0)
    
    def _cost_phase_foot_clearance(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_point_flag = 1.*(torch.sin(self.phase) < 0.0)

        return torch.sum(height_point_flag* height_error, dim=1)
    
    def _cost_phase_foot_min_height(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        heights = -1*footpos_in_body_frame[:, :, 2]
        height_point_flag = 1.*(torch.sin(self.phase) < 0.0)

        return torch.mean(height_point_flag* heights, dim=1)
    
    def _cost_foot_width(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        less_width = (1.*(width_1 < 0.28) + 1.*(width_2 < 0.28))/2
        greater_width = (1.*(width_1 > 0.31) + 1.*(width_2 < 0.31))/2

        return (less_width + greater_width)/2

    def _cost_foot_width_equlity(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        width_1 = torch.abs(footpos_in_body_frame[:,0,1] - footpos_in_body_frame[:,1,1])
        width_2 = torch.abs(footpos_in_body_frame[:,2,1] - footpos_in_body_frame[:,3,1])

        return torch.square(width_1 - width_2)

    def _cost_powers_dist(self):
        # Penalize power dist
        return 10e-5*torch.var(self.torques*self.dof_vel, dim=1)
    
    def _cost_idol_contact(self):
        contact_filt = 1.*self.contact_filt
        sum_contact_filt_flag = 1.*(torch.sum(contact_filt,dim=-1) < 4)
        idol_flag = 1.*(self.encircle < 0.9)
        return idol_flag*sum_contact_filt_flag
    
    def _cost_idol_hip(self):
        idol_flag = 1.*(self.encircle > 0.9)
        return idol_flag*torch.sum(torch.square(self.dof_pos[:, [0, 3, 6, 9]] - 0.0),dim=-1)
    
    def _cost_foot_dia_enforce(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        dia_1 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,0,:] - footpos_in_body_frame[:,2,:]),dim=-1))
        dia_2 = torch.sqrt(torch.sum(torch.square(footpos_in_body_frame[:,1,:] - footpos_in_body_frame[:,3,:]),dim=-1))

        return (torch.square(dia_1 - 0.51) + torch.square(dia_2 - 0.51))/2
    
    def _cost_foot_regular(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        cur_footvel_translated = self.feet_vel - self.root_states[:, 7:10].unsqueeze(1)
        footvel_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
            footvel_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footvel_translated[:, i, :])
        
        #height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error = torch.clamp(torch.exp(footpos_in_body_frame[:, :, 2]/(0.025*self.cfg.rewards.base_height_target)).view(self.num_envs, -1),0,1)
        foot_leteral_vel = torch.sqrt(torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)).view(self.num_envs, -1)
        return torch.sum(height_error * foot_leteral_vel, dim=1)
    
    def _cost_foot_nocontact_regular(self):
        cur_footpos_translated = self.feet_pos - self.root_states[:, 0:3].unsqueeze(1)
        footpos_in_body_frame = torch.zeros(self.num_envs, len(self.feet_indices), 3, device=self.device)
      
        for i in range(len(self.feet_indices)):
            footpos_in_body_frame[:, i, :] = quat_rotate_inverse(self.base_quat, cur_footpos_translated[:, i, :])
        
        #height_error = torch.square(footpos_in_body_frame[:, :, 2] - self.cfg.rewards.clearance_height_target).view(self.num_envs, -1)
        height_error = torch.clamp(torch.exp(footpos_in_body_frame[:, :, 2]/(0.025*self.cfg.rewards.base_height_target)).view(self.num_envs, -1),0,1)
        height_error *= ~self.contact_filt
        return torch.mean(height_error, dim=1)
    
    def _cost_foot_mirror(self):
        diff1 = torch.sum(torch.square(self.dof_pos[:,[0,1,2]] - self.dof_pos[:,[9,10,11]]),dim=-1)
        diff2 = torch.sum(torch.square(self.dof_pos[:,[3,4,5]] - self.dof_pos[:,[6,7,8]]),dim=-1)
        return 0.05*(diff1 + diff2)
    
    def _cost_stand_still(self):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * (self.formation_reward > 0.96)




    
    
    
    

    
