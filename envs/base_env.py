
'''
Imports the sys module, which provides functions and variables for interacting with the Python runtime environment. 
Here, it’s used to exit the program (sys.exit()) when the viewer window is closed.

Imports modules from NVIDIA’s Isaac Gym library:
gymapi: The core API for creating and managing simulations, environments, and viewers.
gymutil: A utility module for parsing command-line arguments and device strings.
gymtorch: A module for wrapping simulation data (e.g., robot states) as PyTorch tensors, enabling GPU-accelerated computations.
'''

import numpy as np
import time
from isaacgym import gymapi
from isaacgym import gymutil, gymtorch
import sys
import torch

'''
Defines a class BaseEnv. 
This class is a base for RL tasks, managing the simulation, environment buffers, and viewer for tasks like training the Go2 robot.
'''


class BaseEnv():
    '''
    Defines the constructor for BaseTask, taking several arguments:
            cfg: The configuration object (e.g., Go2Config), containing settings like num_envs, num_observations.
            sim_params: Simulation parameters (e.g., time step, gravity) for Isaac Gym.
            physics_engine: The physics engine to use (e.g., PhysX).
            sim_device: The device for simulation (e.g., "cuda:0" for GPU).
            headless: A boolean indicating whether to run without a viewer (True for no rendering).
            eval_cfg: An optional configuration for evaluation (defaults to None).
    '''

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless, eval_cfg=None):
        '''
        Initializes the Isaac Gym instance by calling gymapi.acquire_gym(). This creates a handle (self.gym) for interacting with the simulation environment.
        '''
        self.gym = gymapi.acquire_gym()

        '''
        Stores the provided sim_params, physics_engine, and sim_device as instance attributes for later use in simulation setup.
        '''
        self.sim_params = sim_params
        self.physics_engine = physics_engine
        self.sim_device = sim_device

        '''
        Uses gymutil.parse_device_str to parse the sim_device string (e.g., "cuda:0") into:
        sim_device_type: The device type (e.g., "cuda" or "cpu").
        self.sim_device_id: The device ID (e.g., 0 for the first GPU).
        '''
        sim_device_type, self.sim_device_id = gymutil.parse_device_str(
            self.sim_device)

        '''
        Stores the headless flag, determining whether the simulation runs with a graphical viewer (False) or without (True).
        '''
        self.headless = headless

        '''
        Sets the computation device for tensors:
            If the simulation is on GPU (sim_device_type == 'cuda') and the GPU pipeline is enabled (sim_params.use_gpu_pipeline), self.device is set to self.sim_device (e.g., "cuda:0").
            Otherwise, self.device is set to "cpu", meaning tensors are copied to CPU by PhysX.
        '''
        # env device is GPU only if sim is on GPU and use_gpu_pipeline=True, otherwise returned tensors are copied to CPU by physX.
        if sim_device_type == 'cuda' and sim_params.use_gpu_pipeline:
            self.device = self.sim_device
        else:
            self.device = 'cpu'

        '''
        Sets the graphics_device_id for rendering to the same ID as the simulation device (e.g., 0 for "cuda:0"). This is used for creating the viewer.
        '''
        # graphics device for rendering, -1 for no rendering
        self.graphics_device_id = self.sim_device_id
        # if self.headless == True:
        #     self.graphics_device_id = -1

        '''
        Initializes environment parameters from the configuration (cfg):
        '''
        self.num_envs = cfg.env.num_envs  # Number of parallel environments
        # Number of observations per environment
        self.num_obs = cfg.env.num_observations
        self.num_highobs = cfg.env.num_highobs
        self.num_totalhighobs = cfg.env.num_totalhighobs
        # Number of privileged observations
        self.num_privileged_obs = cfg.env.num_privileged_obs
        self.num_actions = cfg.env.num_actions  # Number of actions
        self.num_high_actions = cfg.env.num_high_actions
        self.num_costs = cfg.cost.num_costs  # Number of cost functions

        '''
        Disables PyTorch’s JIT (Just-In-Time) compiler profiling and executor. 
        This reduces overhead for scripting and tracing, optimizing performance for the RL task.
        '''
        # optimization flags for pytorch JIT
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)

        ##############################    allocate buffers   #####################################################

        '''
        Allocates a tensor obs_buf for observations with shape [num_envs, num_obs] (e.g., [4096, num_observations]), 
        initialized to zeros, stored on self.device (CPU or GPU), with float data type.
        '''
        self.obs_buf = torch.zeros(
            self.num_envs, self.num_obs, device=self.device, dtype=torch.float)
        '''
        Allocates a tensor rew_buf for rewards with shape [num_envs] (e.g., [4096]), initialized to zeros, stored on self.device, with float data type.
        '''
        self.rew_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.float)
        '''
        Allocates a tensor cost_buf for costs (for constrained RL) with shape [num_envs, num_costs] (e.g., [4096, 3]), 
        initialized to zeros, stored on self.device, with float data type.
        '''
        self.cost_buf = torch.zeros(
            self.num_envs, self.num_costs, device=self.device, dtype=torch.float)
        '''
        Allocates a tensor highrew_buf for high-level rewards with shape [num_robots_per_env * num_envs] (e.g., [2 * 4096]), initialized to zeros, stored on self.device, with float data type.
        '''
        self.highrew_buf = torch.zeros(
            2 * self.num_envs, device=self.device, dtype=torch.float) # Replace 2 with num_robots_per_env in config
        '''
        Allocates a tensor reset_buf for reset flags with shape [num_envs] (e.g., [4096]), 
        initialized to ones (indicating all environments need resetting initially), stored on self.device, with long (integer) data type. 
        '''
        self.reset_buf = torch.ones(
            self.num_envs, device=self.device, dtype=torch.long)
        '''
        Allocates a tensor episode_length_buf for tracking episode lengths with shape [num_envs] (e.g., [4096]), 
        initialized to zeros, stored on self.device, with long data type.
        '''
        self.episode_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long)
        '''
        Allocates a tensor time_out_buf for tracking timeouts with shape [num_envs] (e.g., [4096]), initialized to zeros (False), stored on self.device, with bool data type. 
        This indicates whether an environment has reached the maximum episode length.
        '''
        self.time_out_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool)
        '''
        Conditionally allocates a tensor privileged_obs_buf for privileged observations:
        If num_privileged_obs is defined (not None), creates a tensor with shape [num_envs, num_privileged_obs] (e.g., [4096, n_priv_latent]), initialized to zeros, stored on self.device, with float data type.
        Otherwise, sets privileged_obs_buf to None. This corresponds to VecEnv.privileged_obs_buf.
        '''
        if self.num_privileged_obs is not None:
            self.privileged_obs_buf = torch.zeros(self.num_envs, self.num_privileged_obs, device=self.device,
                                                  dtype=torch.float)
        else:
            self.privileged_obs_buf = None
        '''
        Initializes an empty dictionary extras to store additional data (e.g., logging metrics_).
        '''
        self.extras = {}
        ################################## end  allocate buffers   ########################################################################

        # create envs, sim and viewer
        self.create_sim()
        # Prepares the simulation (self.sim) for execution, initializing internal data structures in Isaac Gym.
        # This is a must for Tensor API used.
        print('before')
        self.gym.prepare_sim(self.sim)
        print('after')

        # Enables synchronization between the simulation and viewer by default, ensuring the viewer updates with each simulation step.
        self.enable_viewer_sync = cfg.viewer.enable_viewer_sync
        # Initializes the viewer attribute as None. This will store the viewer object if rendering is enabled.
        self.viewer = None

        '''
        Checks if the simulation is not headless (i.e., rendering is enabled). If headless is False, the following block sets up the viewer and keyboard controls.
        '''
        # if running with a viewer, set up keyboard shortcuts and camera
        if self.headless == False:
            # subscribe to keyboard shortcuts
            '''
            Creates a viewer for the simulation using gym.create_viewer, passing the simulation handle (self.sim) 
            and default camera properties (gymapi.CameraProperties()). The viewer is a graphical window for visualizing the environments.
            '''
            self.viewer = self.gym.create_viewer(
                self.sim, gymapi.CameraProperties())

            '''
            Subscribes to keyboard events for the viewer, mapping keys to actions:
                    KEY_ESCAPE: "QUIT" (exits the program).
                    KEY_V: "toggle_viewer_sync" (toggles viewer synchronization).
                    KEY_F: "free_cam" (toggles free camera mode).
                    KEY_0 to KEY_8: "lookat0" to "lookat8" (sets camera to focus on specific environments).
                    KEY_LEFT_BRACKET: "prev_id" (focuses on the previous environment).
                    KEY_RIGHT_BRACKET: "next_id" (focuses on the next environment).
                    KEY_SPACE: "pause" (pauses the simulation).
                    KEY_W: "vx_plus" (increases forward velocity command).
                    KEY_S: "vx_minus" (decreases forward velocity command).
                    KEY_A: "left_turn" (increases yaw command for left turn).
                    KEY_D: "right_turn" (increases yaw command for right turn).
            '''
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_ESCAPE, "QUIT")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_V, "toggle_viewer_sync")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_F, "free_cam")
            for i in range(9):
                self.gym.subscribe_viewer_keyboard_event(
                    self.viewer, getattr(gymapi, "KEY_"+str(i)), "lookat"+str(i))
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_LEFT_BRACKET, "prev_id")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_RIGHT_BRACKET, "next_id")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_SPACE, "pause")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_W, "vx_plus")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_S, "vx_minus")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_A, "left_turn")
            self.gym.subscribe_viewer_keyboard_event(
                self.viewer, gymapi.KEY_D, "right_turn")

        '''
        self.free_cam: Initializes the free camera mode to False (camera follows a specific environment).
        self.lookat_id: Sets the initial environment to focus on (environment 0).
        self.lookat_vec: Defines a tensor for the camera’s offset from the robot’s position ([-0, 2, 1] meters), 
        stored on self.device, with requires_grad=False to exclude it from gradient computations.
        '''
        self.free_cam = False
        self.lookat_id = 0
        self.lookat_vec = torch.tensor(
            [-0, 2, 1], requires_grad=False, device=self.device)

    '''
    returning the obs_buf tensor containing observations for all environments (shape: [num_envs, num_obs]).
    '''

    def get_observations(self):
        return self.robot_low_obs_buf   ## Changed to match current low obs buffer

    '''
    Implements the get_privileged_observations method, returning the privileged_obs_buf tensor (or None if not used).
    '''

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    '''
    Defines a method reset_idx to reset specific environments (identified by env_ids). 
    It raises NotImplementedError, indicating that subclasses must implement this method to handle resettin
    '''

    def reset_idx(self, env_ids):
        """Reset selected robots"""
        raise NotImplementedError

    '''
    Defines a method reset to reset all environments. It raises NotImplementedError, 
    requiring subclasses to implement it.
    '''

    def reset(self):
        """ Reset all robots"""
        raise NotImplementedError

    '''
    used in __init__.  It raises NotImplementedError, requiring subclasses to implement it
    '''

    def create_sim(self):
        raise NotImplementedError

    '''
    Defines the step method to advance the simulation by one time step, taking actions as input. 
    It raises NotImplementedError, requiring subclasses to implement it
    '''

    def step(self, actions):
        raise NotImplementedError

    '''
    Defines the lookat method to set the camera to focus on environment i.
    look_at_pos = self.root_states[i, :3].clone(): Gets the position (x, y, z) of the robot’s root (base) in environment i from root_states (a tensor of robot states, likely initialized in create_sim), cloning to avoid modifying the original.
    cam_pos = look_at_pos + self.lookat_vec: Computes the camera position by adding the offset lookat_vec (e.g., [-0, 2, 1]).
    self.set_camera(cam_pos, look_at_pos): Calls set_camera (not shown, likely defined elsewhere) to position the camera at cam_pos, looking at look_at_pos.
    '''

    def lookat(self, i):
        look_at_pos = self.root_states[i, :3].clone()
        cam_pos = look_at_pos + self.lookat_vec
        self.set_camera(cam_pos, look_at_pos)

    '''
    Defines the render method to handle visualization, taking a sync_frame_time parameter (default True) to control frame timing.
    '''

    def render(self, sync_frame_time=True):
        if self.viewer:  # Checks if a viewer exists (i.e., not headless mode).
            # check for window closed
            if self.gym.query_viewer_has_closed(self.viewer):
                sys.exit()

            # If not in free camera mode, updates the camera to focus on the current environment (lookat_id) by calling lookat.
            if not self.free_cam:
                self.lookat(self.lookat_id)

            '''
            Iterates over viewer keyboard events (from subscribed keys like V, etc.).
            '''
            ##########################################  check for keyboard events ######################################################
            for evt in self.gym.query_viewer_action_events(self.viewer):
                # If the ESC key is pressed ("QUIT"), exits the program.
                if evt.action == "QUIT" and evt.value > 0:
                    sys.exit()
                # If the V key is pressed ("toggle_viewer_sync"), toggles enable_viewer_sync, enabling/disabling viewer synchronization with simulation steps.
                elif evt.action == "toggle_viewer_sync" and evt.value > 0:
                    self.enable_viewer_sync = not self.enable_viewer_sync

                if not self.free_cam:
                    '''
                    If keys 0–8 are pressed ("lookat0" to "lookat8"), sets the camera to focus on environment i and updates lookat_id.
                    '''
                    for i in range(9):
                        if evt.action == "lookat" + str(i) and evt.value > 0:
                            self.lookat(i)
                            self.lookat_id = i
                    
                    '''
                    If the left bracket key is pressed ("prev_id"), decrements lookat_id (modulo num_envs to wrap around) and updates the camera to focus on the previous environment.
                    
                    If the right bracket key is pressed ("next_id"), increments lookat_id (modulo num_envs) and updates the camera to focus on the next environment.
                    '''
                    if evt.action == "prev_id" and evt.value > 0:
                        self.lookat_id = (self.lookat_id-1) % self.num_envs
                        self.lookat(self.lookat_id)
                    if evt.action == "next_id" and evt.value > 0:
                        self.lookat_id = (self.lookat_id+1) % self.num_envs
                        self.lookat(self.lookat_id)
                    '''
                    commands is  a tensor from Go2Config.commands.
                    If the W key is pressed ("vx_plus"), increases the forward velocity command (commands[self.lookat_id, 0]) for the focused environment by 0.2 m/s. 
                    If the S key is pressed ("vx_minus"), decreases the forward velocity command by 0.2 m/s.
                    If the A key is pressed ("left_turn"), increases the yaw command (commands[self.lookat_id, 3]) by 0.5 rad for a left turn. 
                    If the D key is pressed ("right_turn"), decreases the yaw command by 0.5 rad for a right turn.
                    Note: Go2 is trained in yaw angle mode, so angular velocity command may not be used. here the command is for yaw angle (index: 3), rather than anglular velocity (index: 2).
                    '''
                    if evt.action == "vx_plus" and evt.value > 0:
                        self.commands[self.lookat_id, 0] += 0.2
                    if evt.action == "vx_minus" and evt.value > 0:
                        self.commands[self.lookat_id, 0] -= 0.2
                    if evt.action == "left_turn" and evt.value > 0:
                        self.commands[self.lookat_id, 3] += 0.5
                    if evt.action == "right_turn" and evt.value > 0:
                        self.commands[self.lookat_id, 3] -= 0.5
                
                '''
                If the F key is pressed ("free_cam"), toggles free_cam mode.
                In free camera mode, sets the camera to a predefined position and look-at point from cfg.viewer
                '''
                if evt.action == "free_cam" and evt.value > 0:
                    self.free_cam = not self.free_cam
                    if self.free_cam:
                        self.set_camera(self.cfg.viewer.pos,
                                        self.cfg.viewer.lookat)

                '''
                If the SPACE key is pressed ("pause"):
                Sets self.pause to True.
                Enters a loop that sleeps for 0.1 seconds, redraws the viewer (gym.draw_viewer), and checks for new events.
                Exits the loop if SPACE is pressed again (self.pause = False) or the viewer is closed (sys.exit()).
                '''
                if evt.action == "pause" and evt.value > 0:
                    self.pause = True
                    while self.pause:
                        time.sleep(0.1)
                        self.gym.draw_viewer(self.viewer, self.sim, True)
                        for evt in self.gym.query_viewer_action_events(self.viewer):
                            if evt.action == "pause" and evt.value > 0:
                                self.pause = False
                        if self.gym.query_viewer_has_closed(self.viewer):
                            sys.exit()
            
            #######################################################################################
            
            '''
            If running on GPU (self.device != 'cpu'), fetches simulation results (e.g., updated robot states) to ensure data is ready for rendering.
            '''
            # fetch results
            if self.device != 'cpu':
                self.gym.fetch_results(self.sim, True)

            
            '''
            Polls viewer events to process any pending inputs (e.g., mouse or keyboard).
            '''
            self.gym.poll_viewer_events(self.viewer)
            
            '''
            If enable_viewer_sync is True:
                gym.step_graphics: Updates the graphics pipeline.
                gym.draw_viewer: Renders the viewer, displaying the simulation.
                If sync_frame_time is True, gym.sync_frame_time synchronizes the simulation with real-time, ensuring smooth rendering.
            '''
            # step graphics
            if self.enable_viewer_sync:
                self.gym.step_graphics(self.sim)
                self.gym.draw_viewer(self.viewer, self.sim, True)
                if sync_frame_time:
                    self.gym.sync_frame_time(self.sim)
            else:
                self.gym.poll_viewer_events(self.viewer)

            '''
            If not in free camera mode:
                Gets the current camera position (p) from gym.get_viewer_camera_transform.
                Creates a tensor cam_trans with the camera’s (x, y, z) coordinates, stored on self.device.
                Gets the robot’s position (look_at_pos) for the focused environment.
                Updates lookat_vec as the vector from the robot’s position to the camera, maintaining the camera’s relative position.
            '''
            if not self.free_cam:
                p = self.gym.get_viewer_camera_transform(self.viewer, None).p
                cam_trans = torch.tensor(
                    [p.x, p.y, p.z], requires_grad=False, device=self.device)
                look_at_pos = self.root_states[self.lookat_id, :3].clone()
                self.lookat_vec = cam_trans - look_at_pos


