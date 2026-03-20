
'''
Explanation: This line imports the inspect module, a built-in Python library that provides tools for inspecting live objects, 
such as modules, classes, and functions. In this code, inspect is used to check if an attribute is a class (via inspect.isclass).
'''
import inspect

'''
Explanation: This defines a new class named BaseConfig. 
This class is designed to serve as a base class that can automatically initialize any member attributes that are classes.
'''
class BaseConfig:
    '''
    Explanation: This defines a new class named BaseConfig. 
    This class is designed to serve as a base class that can automatically initialize any member attributes that are classes.
    '''
    def __init__(self) -> None:
        """ Initializes all member classes recursively. Ignores all namse starting with '__' (buit-in methods)."""
        '''
        Explanation: This line calls the static method init_member_classes (defined later) on the current instance (self). 
        It passes self as the argument, meaning it will process the instance to initialize any member classes it contains.
        '''
        self.init_member_classes(self)

    '''
    Explanation: This is a decorator that marks the following method as a static method. 
    Static methods belong to the class rather than an instance and don’t require self as a parameter. 
    They can be called on the class or an instance without needing an instance-specific context.
    '''
    @staticmethod
    def init_member_classes(obj):
        # iterate over all attributes names
        '''
        Explanation: The dir(obj) function returns a list of all attribute names (including methods and properties) of the object obj. 
        The for loop iterates over each attribute name, storing it in the variable key. 
        This includes both user-defined attributes and built-in attributes (like __init__).
        '''
        for key in dir(obj):
            '''
            Explanation: This line checks if the attribute name key is "__class__". 
            If it is, the continue statement skips to the next iteration of the loop, ignoring this attribute. 
            The commented-out line # if key.startswith("__"): suggests an earlier version of the code ignored all attributes starting with __ (built-in attributes), 
            but now only __class__ is explicitly ignored. 
            __class__ is a special attribute that holds the class of the object, and skipping it prevents unnecessary processing.
            '''
            # disregard builtin attributes
            # if key.startswith("__"):
            if key == "__class__":
                continue
            
            '''
            Explanation: The getattr(obj, key) function retrieves the value of the attribute named key from the object obj. 
            For example, if key is "my_class", var will hold the value of obj.my_class. This could be a class, an instance, a method, or any other type of attribute.
            '''
            # get the corresponding attribute object
            var = getattr(obj, key)
            '''
            Explanation: The inspect.isclass(var) function checks if var (the attribute’s value) is a class. 
            For example, if var is MyClass (a class definition), this condition is True. 
            If var is an instance, a function, or another type, the condition is False, and the code inside the if block is skipped.
            '''
            # check if it the attribute is a class
            if inspect.isclass(var):
                '''
                xplanation: If var is a class, this line creates an instance of that class by calling it with var(). 
                For example, if var is MyClass, then i_var = var() is equivalent to i_var = MyClass(). 
                This creates a new instance of the class and stores it in i_var.
                '''
                # instantate the class
                i_var = var()
                '''
                Explanation: The setattr(obj, key, i_var) function sets the attribute named key on the object obj to the value i_var. 
                This replaces the original attribute (which was the class itself, e.g., MyClass) with the new instance (i_var, e.g., an instance of MyClass). 
                For example, if key is "my_class", obj.my_class now refers to the instance instead of the class.
                '''
                # set the attribute to the instance instead of the type
                setattr(obj, key, i_var)
                
                '''
                Explanation: This line recursively calls init_member_classes on the newly created instance i_var. 
                If i_var itself has attributes that are classes, those will be instantiated and initialized in the same way. 
                This recursion ensures that nested classes (classes within classes) are fully initialized.
                '''
                # recursively init members of the attribute
                BaseConfig.init_member_classes(i_var)



class Go2Config(BaseConfig):
    '''
    The env class customizes the environment settings for the RL simulation, 
    such as the number of environments and observation dimensions. 
    Nested classes are used to organize related settings hierarchically.
    '''
    class env():
        '''
        Sets the number of parallel simulation environments to 4096. 
        In RL, multiple environments run simultaneously to collect more data per training iteration, speeding up learning. 
        A high number like 4096 is typical for training on powerful hardware. the least powerful devices we tried are 4070 Ti super and RTX 5000.
        '''
        num_envs = 4096 # 4992 # total number of robots
        num_robots = 2 # number of robots per environment
        '''
        Explanation: Defines the number of scan points (likely from a sensor like LIDAR or depth camera) used as part of the robot’s observations. 
        This could represent, for example, 187 distance measurements in a scan of the environment.
        '''
        n_scan =  84 #35 # 7*5
        
        '''
        Explanation: Calculates the number of privileged latent variables (information available during training but not at test time, 
        e.g., terrain info or robot state). The expression sums and subtracts various terms, 
        resulting in a specific number of latent variables. Each number likely corresponds to specific privileged features 
        (e.g., 4 for some state, 12 for joint angles, etc.). The exact breakdown isn’t clear without context, but the result is used in num_observations.
        '''
        n_priv_latent =  4 + 1 + 12 + 12 + 12 + 6 + 1 + 4 + 1 - 3 + 3 - 3 + 4 - 7
        '''
        Explanation: Defines the number of proprioceptive observations (sensory data from the robot’s internal state, like joint angles or velocities.
        '''
        n_proprio = 45 #+ 3
        '''
        Explanation: Specifies the length of the observation history, 
        meaning the robot considers the past $history_len$ time steps of proprioceptive data. This helps capture temporal patterns, like motion trends.
        '''
        history_len = 10
        '''
        Explanation: Calculates the total number of observations the RL policy receives.
        '''
        num_observations = n_proprio + n_scan + history_len*n_proprio + n_priv_latent
        
        num_highobs = 22+ n_scan ## Obs besides scan =22 and scan dim
        num_totalhighobs = num_highobs + 22*history_len  ## History doesn't include scan infomration

        num_privileged_obs = None # if not None a priviledge_obs_buf will be returned by step() (critic obs for assymetric training). None is returned otherwise
        num_actions = 12
        num_high_actions = 3
        env_spacing = 3.  # not used with heightfields/trimeshes 
        send_timeouts = True # send time out information to the algorithm
        episode_length_s = 20 # episode length in seconds 
        history_encoding = True
        include_foot_contacts = True
        contact_buf_len = 100
    '''
    This class specifies the initial state of the robot, such as its position and joint angles, when the simulation starts.
    '''    
    class init_state():
        ''''
        Explanation: Sets the initial position of the robot’s base in 3D space (x, y, z coordinates in meters). 
        The robot starts at (0, 0, 0.42), where 0.42 meters is the height above the ground, suitable for a standing quadruped.
        Note: This may not be used normally in training, see env.py create_env and _reset_root_states.
        Actually, the robot states now are created at the env_origins (zero height), and reset at random heights, rather than pos here.
        The reason may be due to the motivation of push recovery.
        '''
        pos = [0.0, 0.0, 0.42] # x,y,z [m]
        """
          unitree go2 sdk order:
               -0.1 <-3 FR_hip_joint 0 -> 0.0
               0.8 <- 4 FR_thigh_joint 1 -> 0.9
               -1.5 <- 5 FR_calf_joint 2 -> -1.8
               0.1 <- 0 FL_hip_joint 3 -> 0.0
               0.8 <- 1 FL_thigh_joint 4 -> 0.9
               -1.5 <- 2 FL_calf_joint 5 -> -1.8
               -0.1 <- 9 RR_hip_joint 6 -> 0.0
               1 <- 10 RR_thigh_joint 7 -> 0.9
               -1.5 <- 11 RR_calf_joint 8 -> -1.8
               0.1 <- 6 RL_hip_joint 9 -> 0.0
               1 <- 7 RL_thigh_joint 10 -> 0.9
               -1.5 <- 8 RL_calf_joint 11 -> -1.8
        """
        '''
        Defines a dictionary default_joint_angles specifying the target joint angles (in radians) when the RL policy outputs an action of 0.0. 
        Each key is a joint name (e.g., FL_hip_joint), and the value is the angle. 
        For example, FL_hip_joint: 0.1 means the front left hip joint defaults to 0.1 radians. 
        in brief, the actual dof pos = target angles [rad] + default joint angle
        '''
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 1.,   # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'RR_thigh_joint': 1.,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]

            'payload_joint_x': 0,
            'payload_joint_y': 0,
            'payload_joint_z': 0,
        }
        
        '''
        Explanation: Defines a dictionary start_joint_angles for the joint angles (in radians) when the robot is standing still at the start of the simulation. 
        This differs slightly from default_joint_angles, to ensure a stable standing pose when the command is very small (see _cost_stand_still).   
        '''

        start_joint_angles = { # = target angles [rad] when stand still
            'FL_hip_joint': 0.0,   # [rad]
            'RL_hip_joint': 0.0,   # [rad]
            'FR_hip_joint': 0.0 ,  # [rad]
            'RR_hip_joint': 0.0,   # [rad]

            'FL_thigh_joint': 0.9,     # [rad]
            'RL_thigh_joint': 0.9,   # [rad]
            'FR_thigh_joint': 0.9,     # [rad]
            'RR_thigh_joint': 0.9,   # [rad]

            'FL_calf_joint': -1.8,   # [rad]
            'RL_calf_joint': -1.8,    # [rad]
            'FR_calf_joint': -1.8,  # [rad]
            'RR_calf_joint': -1.8,    # [rad]

            'payload_joint_x': 0,
            'payload_joint_y': 0,
            'payload_joint_z': 0,
        }
        
        '''
        other initial states. actuallt they are not used for now. see env.py create_env and _reset_root_states.
        '''
        rot = [0.0, 0.0, 0.0, 1.0]  # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]

    '''
    Explanation: Specifies the control type as proportional (P), 
    meaning the controller uses a proportional (P) term in a PD (Proportional-Derivative) controller. 
    This applies a torque proportional to the error between the target and actual joint angles.
    '''
    class control():
        # PD Drive parameters:
        control_type = 'P'
        '''
        See _init_buffers. The parameters here are used for all the joints (becauset all the joint names contain "joint").
        For controlling seperately, define the pd parameterrs for each joint name.
        '''
        stiffness = {'joint': 40.}  # [N*m/rad]
        damping = {'joint': 1.0}     # [N*m*s/rad]
        '''
        Explanation: Defines a scaling factor for RL actions.
        The target joint angle is calculated as action_scale * action + default_angle. 
        An action_scale of 0.25 means a policy output of 1.0 results in a 0.25-radian change from the default angle.
        '''
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        ''''
        Explanation: Specifies the number of simulation time steps (at the simulation’s delta time, DT) per policy update. 
        A decimation of 4 means the policy updates every 4 simulation steps, balancing control frequency and computation.
        '''
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4
        '''
        Explanation: Reduces the action scale for hip joints by 50% (0.5). 
        This means hip joints move less per action compared to other joints, likely for stability.
        '''
        hip_scale_reduction = 0.5
        '''
        Explanation: Enables a filter (likely a low-pass filter) on control signals to smooth actions, reducing jerky movements.
        Note: when deploying on real robots, remember to add this filter if used in training.
        '''
        use_filter = True

    '''
    This class configures the target position for payload transportation task
    '''
    class targetpos():
        curriculum = True
        max_curriculum = 6.0 # max target distance in meters for curriculum learning
        range = 4.0 # initial target distance in meters for curriculum learning. 
        ## Obstacle are spawned between 2-3.5m so by setting target from range of 4m we ensure that robot has to go beyond obstacle to reach the target, which encourages learning to overcome obstacles.

    '''
    This class configures the velocity commands the robot should track, such as linear and angular velocities.
    '''
    class commands():
        '''
        Explanation: Enables curriculum learning, where the task difficulty (e.g., command ranges) increases gradually 
        during training to help the policy learn progressively.
        '''
        curriculum = True
        '''
        Explanation: Sets the maximum values for the curriculum in forward (1.5 m/s), backward (1.0 m/s), and lateral (1.0 m/s) linear velocities. 
        The curriculum starts with smaller ranges and scales up to these maximums.
        '''
        max_forward_curriculum = 1.5
        max_backward_curriculum = 1.0
        max_lat_curriculum = 1.0
        '''
        Explanation: Specifies that the robot tracks 4 commands: linear velocity in x (forward/backward), 
        linear velocity in y (lateral), angular velocity around yaw (rotation), and heading (target orientation).
        '''
        num_commands = 4  # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        '''
        Explanation: Sets the time interval (10 seconds) after which new random commands are sampled, introducing variety in training.
        '''
        resampling_time = 10.  # time before command are changed[s]
        '''
        Explanation: Enables heading-based control, where the angular velocity command (ang_vel_yaw) is computed based on the error between the current and target heading.
        '''
        heading_command = True  # if true: compute ang vel command from heading error
        ''''
        Explanation: Indicates that commands are in the robot’s local frame (not global world coordinates), 
        meaning velocities are relative to the robot’s orientation.
        '''
        global_reference = False
        '''
        Explanation: Defines a nested class ranges to specify the minimum and maximum values for each command.
        Sets the initial ranges for:
            lin_vel_x: Forward/backward speed, -0.5 to 0.5 m/s.
            lin_vel_y: Lateral speed, -0.5 to 0.5 m/s.
            ang_vel_yaw: Yaw rotation speed, -1 to 1 rad/s.
            heading: Target orientation, -π to π radians (-3.14 to 3.14).
        Note: the ranges will be changing during commands curriculum learning. See _update_command_curriculum.
        '''
        class ranges:
            # 注意这里是初始的，会收到上面的curriculum max的影响，实际training过程是随动的
            lin_vel_x = [-0.5, 0.5]  # min max [m/s]
            lin_vel_y = [-0.5, 0.5]  # min max [m/s]
            ang_vel_yaw = [-1, 1]  # min max [rad/s]
            heading = [-3.14, 3.14]

    '''
    This class configures the robot’s physical model and simulation properties.
    '''
    class asset():
        '''
        Specifies the path to the URDF (Unified Robot Description Format) file for the Go2 robot, which defines its geometry, joints, and physical properties. 
        {ROOT_DIR} is a placeholder for the project’s root directory.
        实际会使用 format() 方法将 {ROOT_DIR} 替换为实际的根目录路径（ROOT_DIR 是预先定义的全局变量，如项目根目录）
        作用：动态生成绝对路径，避免硬编码，使代码在不同机器上可移植。
        '''
        file = '{ROOT_DIR}/assets/urdf/go2_payload2.urdf'
        
        '''
        Names the foot links in the URDF as "foot", used for detecting ground contacts.
        '''
        foot_name = "foot"

        '''
        Names the base links in the URDF as "base"        
        '''
        base_name = "base"
        
        '''
        Sets the robot’s name to "go2", used for identification of actor_handle name in the simulation.
        '''
        # name = "go2"
        name = "go2_payload2" # For 2 robots case
        
        '''
        Specifies body parts (thigh, calf) where contacts with the ground are penalized in the reward function, discouraging undesirable collisions.
        '''
        penalize_contacts_on = ["thigh", "calf"]
        
        '''
        Explanation: Lists body parts where contact with the ground terminates the episode (e.g., if the robot falls). 
        The list is empty, but the commented ["base"] suggests an earlier version terminated on base contact (e.g., the robot’s body hitting the ground).
        Note: this is essential for push recovery. the robot should face falling down and try to stand up.
        '''
        terminate_after_contacts_on = []#["base"]
        '''
        Explanation: Enables self-collisions (0) in the simulation, meaning the robot’s parts can collide with each other, increasing realism.
        '''
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        '''
        Explanation: Flips the visual attachments (e.g., meshes) in the URDF, likely to correct orientation mismatches in the visual model.
        '''
        flip_visual_attachments = True

        ## Max collision threshold
        obstacle_collision_threshold = 200.0
        
        
        # other default parameters
        disable_gravity = False
        collapse_fixed_joints = False  # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
        fix_base_link = False  # fixe the base of the robot
        default_dof_drive_mode = 3  # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 effort)
        replace_cylinder_with_capsule = True  # replace collision cylinders with capsules, leads to faster/more stable simulation
        density = 0.001 # Default density parameter used for calculating mass and inertia tensor when no mass and inertia data are provided, in $kg/m^3$.
        angular_damping = 0. # Angular velocity damping for rigid bodies
        linear_damping = 0. # Linear velocity damping for rigid bodies.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0. # The value added to the diagonal elements of inertia tensors for all of the asset’s rigid bodies/links. Could improve simulation stability
        thickness = 0.01 # 碰撞形状的厚度。设置物体应从该物体表面静止的距离。

    ''''
    This class configures the reward function for RL, encouraging desired behaviors.
    '''
    class rewards():
        '''
        Sets a soft limit on joint positions to 90% of their maximum range, penalizing angles too close to the limits to prevent damage or instability.
        percentage of urdf limits, values above this limit are penalized.
        '''
        soft_dof_pos_limit = 0.9 
        # soft_dof_vel_limit = 0.9
        # soft_torque_limit = 0.9
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        
        '''
        Sets target values for:
        base_height_target: Desired height of the robot’s base (0.32 meters).
        clearance_height_target: Desired foot clearance height (-0.22 meters, negative relative to the base), ensuring legs lift high enough.
        '''
        base_height_target = 0.32         # base_height_target = 0.34
        clearance_height_target = -0.22   # clearance_height_target = -0.24
        
        only_positive_rewards = True  # if true negative total rewards are clipped at zero (avoids early termination problems)
        
        tracking_sigma = 0.25  # tracking reward = exp(-error^2/sigma)
        max_contact_force = 100.  # forces above this value are penalized
        
        '''
        Assigns weights to reward terms (negative for penalties, positive for rewards)
        only non-zero rewards will be used.
        '''
        class scales():
            # foot_clearance = -1
            # foot_mirror = -0.1
            # foot_slide = -0.1
            
            ## Keeping a few as is just to prevent crash because previous setup relied on these for training.
            
            tracking_lin_vel = 2.0
            tracking_ang_vel = 1.0
            upward = 0.5
            has_contact = 0.5
            
            # foot_clearance_up = -0.5
            # foot_mirror_up = -0.05
            # foot_slide_up = -0.05
            # collision_up = -1
            # base_height_up = -10.0
            # stumble_up = -0.05
    
            # stand_nice = -0.1
            # #lin_vel_z_up = -4.0
            # lin_vel_z_up = -4.0
            # #ang_vel_xy_up = -0.05
            # ang_vel_xy_up = -0.1
            # orientation_up=-0.2
            # feet_contact_forces = -0.00015
            # # feet_contact_forces = -0.0002
            
            # powers = -2e-5
            # # lin_vel_z = -2.0
            # # ang_vel_xy = -0.05
            # dof_acc = -2.5e-7
            # # base_height = -1.0
            # action_rate = -0.01
            # action_smoothness=-0.01
            # # foot_clearance= -0.01
            # # orientation=-0.2

    class highrew():
        class scales():

            ## Phase 1 — navigation foundation:
            ## At first the only goal in mind is to learn how to navigate towards teh target
            ## At this stage the other rewards aren't important because the robot besides stabilizing needs to learn how to navigate towards target

            # time_penalty          = 0.01
            # navigation            = 5.0
            # efficient_navigation  = 0.0
            # turn_to_target        = 0.0
            # direction_to_target   = 0.0
            # velocity_coordination = 0.0
            # contact_coordination  = 0.0
            # payload_stability     = 0.0
            # angular_vel_smoothness = 0.0
            # success               = 10.0 
            # obstacle_avoidance    = 0.0
            # collision_penalty     = 0.0
            # path_smoothness       = 0.0






   

            ## Phase 2: IS about learning how to efficiently navigate
            ## With efficient navigation enabled, the navigation isn't about going to target anymore but going more efficiently considering speed, stability
            ## Also the robots are made to prioritize facing the target , while this isn't inherently important but the logic is forward movement are more smoother as compared to sideways or backwards
            ## Doesn't seem to help much though as in overall sense these rewards drops down and success rewards starts dominating from the same iteraiton

            # time_penalty          = 0.05
            # navigation            = 2.0
            # efficient_navigation  = 8.0
            # turn_to_target        = 8.0
            # direction_to_target   = 3.0
            # velocity_coordination = 5.0
            # contact_coordination  = 3.0
            # payload_stability     = 3.0
            # angular_vel_smoothness = 8.0
            # success               = 10.0 
   

            ## Phase 3 — It's about learning to avoid obstacles while navigating towards the target
            ## With obstacle avoidance enabled, the robot needs to learn to navigate towards the target while avoiding the obstacles. This is the final stage of training, and the most important reward is the obstacle avoidance
            

            ## For now I have been using this for scratch training of new 84dim scan encoder
            time_penalty          = 0.01
            navigation            = 6.0
            efficient_navigation  = 4.0
            turn_to_target        = 0.0
            direction_to_target   = 0.0
            velocity_coordination = 0.0
            contact_coordination  = 5.0
            payload_stability     = 0.0
            angular_vel_smoothness = 4.0
            success               = 10.0 
            obstacle_avoidance    = 0.0
            collision_penalty     = 0.0
            path_smoothness       = 0.0

        


    '''
    This class configures domain randomization, varying simulation parameters to improve policy robustness.
    '''
    class domain_rand():
        '''
        Enables randomization of ground friction, varying it between 0.2 and 1.25 to simulate different surface
        '''
        randomize_friction = True
        #friction_range = [0.2, 2.75]
        friction_range = [0.2, 1.25]
        
        '''
        Disables randomization of restitution (bounciness), but specifies a range (0.0 to 1.0) if enabled.
        '''
        randomize_restitution = False
        restitution_range = [0.0,1.0]
        
        '''
        Enables randomization of the robot’s base mass, adding -1 to 2 kg to simulate varying payloads.
        '''
        randomize_base_mass = True
        #added_mass_range = [-1., 3.]
        added_mass_range = [-1, 2.]
        
        '''
        Enables randomization of the center of mass (COM), shifting it by -0.05 to 0.05 meters in each direction.
        '''
        randomize_base_com = True
        added_com_range = [-0.05, 0.05]
        
        '''
        Enables random pushes on the robot every 5 seconds, with a maximum push velocity of 1 m/s in the xy-plane, simulating disturbances.
        '''
        push_robots = True
        push_interval_s = 5
        max_push_vel_xy = 0.7

        
        '''
        Randomizes motor strength between 90% and 110% of nominal strength to simulate motor variability.
        '''
        randomize_motor = True
        motor_strength_range = [0.9, 1.1]

        '''
        Randomizes the PD controller’s proportional (kp) and derivative (kd) gains between 90% and 110% of their nominal values (stiffness and damping).
        '''
        randomize_kpkd = True
        kp_range = [0.9,1.1]
        kd_range = [0.9,1.1]
        
        '''
        Randomizes control lag up to 3 time steps, simulating delays in the control system.
        '''
        randomize_lag_timesteps = True
        lag_timesteps = 3

        '''
        Enables random force disturbances between -30 and 30 N, applied every 8 seconds, to simulate external forces.
        '''
        disturbance = True
        disturbance_range = [-30.0, 30.0]
        disturbance_interval = 4

        # randomize_initial_joint_pos = True
        # initial_joint_pos_range = [0.5, 1.5]
    
    '''
    This class configures a depth camera for environment perception.
    '''
    class depth():
        use_camera = False
        camera_num_envs = 40 # 192 environments use the camera.
        camera_terrain_num_rows = 10 # Camera captures a 10x20 grid of terrain heights.
        camera_terrain_num_cols = 20

        position = [0.27, 0, 0.03]  # front camera
        angle = [-5, 5]  # positive pitch down

        update_interval = 1  # 5 works without retraining, 8 worse

        original = (106, 60)
        resized = (87, 58)
        horizontal_fov = 87
        buffer_len = 2
        
        near_clip = 0
        far_clip = 2
        dis_noise = 0.0
        
        scale = 1
        invert = True
    
    
    '''
    Defines a nested class costs to configure cost functions for constrained RL, penalizing undesirable states.
    '''
    class costs:
        class scales:
            '''
            Assigns weights to cost terms:
            pos_limit: Penalizes joint positions near limits (0.1).
            torque_limit: Penalizes excessive torques (0.1).
            dof_vel_limits: Penalizes joint velocities near limits (0.1).
            '''
            pos_limit = 0.1
            torque_limit = 0.1
            dof_vel_limits = 0.1
            
            # feet_contact_forces = 0.1
            #foot_slide = 1
            #foot_nocontact_regular = 1
            #feet_air_time = 1
            #foot_mirror = 0.1
            # trot_contact=0.1
            # stand_still=0.1
            # #idol_contact = 0.1
            # #idol_contact = 0.1
            #base_height = 0.1
            # foot_swing_clearance = 1
            #acc_smoothness = 0.1

        ''''
        Sets thresholds (d_values) for cost functions, all 0.0, 
        meaning costs are applied immediately when limits are approached (no buffer).
        '''
        class d_values:
            pos_limit = 0.0
            torque_limit = 0.0
            dof_vel_limits = 0.0
            # feet_contact_forces = 0.0
            #foot_slide = 0.0
            #foot_nocontact_regular = 0.0
            #feet_air_time = 0.0
            #foot_mirror = 2.0
            # trot_contact= 5.0
            # stand_still = 0.0
            # #idol_contact = 0.0
            # #idol_contact = 0.0
            #base_height = 0.0
            # foot_swing_clearance = 0.0
            #acc_smoothness = 2.0

    class cost:
        '''
        Defines a nested class cost specifying the number of cost functions (3), 
        matching the three terms in costs.scales (pos_limit, torque_limit, dof_vel_limits).
        '''
        num_costs = 3
    
    '''
    This class configures the terrain in the simulation.
    '''
    class terrain():
        '''
        Sets the terrain type to trimesh, a triangle mesh for complex, realistic terrain (as opposed to a simpler heightfield or plane).
        '''
        mesh_type = 'trimesh'  # "heightfield" # none, plane, heightfield or trimesh
        '''
        rough terrain only: Enables height measurements of the terrain, used in observations (e.g., n_scan).
        '''
        measure_heights = True
        '''
        Disables including action-observation pair buffers, which might be used for specific RL algorithms but are not needed here.
        '''
        include_act_obs_pair_buf = False

        obstacles = False
        max_obstacles_per_env = 20
        obstacle_height_scale=0.1
        
        
        horizontal_scale = 0.1  # [m] 地形的水平缩放因子 每个单位相当于0.1m
        vertical_scale = 0.005  # [m] 地形的垂直缩放因子 每个单位相当于0.005m
        border_size = 25  # [m] 是所有terrain以外的边界的大小，高度是0
        curriculum = True
        static_friction = 1.0
        dynamic_friction = 1.0 #地面friction设置的都比较大，domain rand的是机器人asset 的rigid body (English translation: The ground friction is set relatively high, while the domain randomization applies to the robot asset's rigid body parameters, such as mass and inertia, rather than the ground itself.)
        restitution = 0. # 硬地面


        # measured_points_x = [-0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]   # 7 forward points
        # measured_points_y = [-1.5, -0.75, 0., 0.75, 1.5]   # 5 lateral points

        measured_points_x = [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5,   #12 points
                     0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
        measured_points_y = [-2.0, -1.0, -0.5, 0., 0.5, 1.0, 2.0]  ## 7 points lateral



        selected = False  # select a unique terrain type and pass all arguments
        terrain_kwargs = None  # Dict of arguments for selected terrain
        max_init_terrain_level = 5  # starting curriculum state
        terrain_length = 8.
        terrain_width = 8.
        num_rows = 10  # number of terrain rows (difficulty levels)
        num_cols = 20  # number of terrain cols (types)
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.3, 0.5, 0.0, 0.0, 0.2]
        # terrain_proportions = [0.1, 0.2, 0.30, 0.30, 0.1]
        # trimesh only:
        slope_treshold = 0.75  # slopes above this threshold will be corrected to vertical surfaces
        
        
    ''''
    normalize the observations and actions.
    '''
    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        clip_observations = 100.
        #clip_actions = 1.2
        clip_actions = 100
        
    '''
    add noises to observations
    '''
    class noise:
        add_noise = True
        noise_level = 1.0  # scales other values
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.02
            contact_states = 0.05

    # viewer camera:
    class viewer:
        enable_viewer_sync = True
        ref_env = 0
        pos = [10, 0, 6]  # [m]
        lookat = [11., 5, 3.]  # [m]

    '''
    The simulation parameters. It is first 
    no need to change.
    '''
    class sim:
        dt = 0.005
        substeps = 1
        gravity = [0., 0., -9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4
            num_velocity_iterations = 0
            contact_offset = 0.01  # [m]
            rest_offset = 0.0  # [m]
            bounce_threshold_velocity = 0.5  # 0.5 [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2 ** 23  # 2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = 2  # 0: never, 1: last sub-step, 2: all sub-steps (default=2)

    class multi_robots:
        num_robots = 2


class Go2PPOCfg(BaseConfig):
    seed = 1
    '''
    This class configures PPO algorithm hyperparameters.
    '''
    class algorithm():
        '''
        Sets the entropy coefficient to 0.01, encouraging exploration in the policy by adding an entropy term to the loss.
        '''
        entropy_coef = 0.01
        '''
        Sets the learning rate to 0.001 (1e-3), controlling the step size for neural network weight updates.
        '''
        learning_rate = 5e-5
        '''
        Clips the gradient norm to 1, preventing overly large updates that could destabilize training.
        '''
        max_grad_norm = 1
        ''''
        Sets the number of epochs per training iteration to 5, meaning the collected data is used for 5 passes through the neural network.
        '''
        num_learning_epochs = 5
        '''
        Sets the number of mini-batches to 4, dividing the collected data (4096 environments * num_steps_per_env) into 4 subsets for gradient updates.
        '''
        num_mini_batches = 4 # mini batch size = num_envs*nsteps / nminibatches
        
        '''
        Sets coefficients for constrained RL:
        cost_value_loss_coef: Weight for the cost value function loss (1).
        cost_viol_loss_coef: Weight for the cost violation loss (1), balancing safety constraints.
        '''
        cost_value_loss_coef = 1
        cost_viol_loss_coef = 1
        
        # other parameters
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        schedule = 'adaptive' # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        # dagger params
        dagger_update_freq = 20
        priv_reg_coef_schedual = [0, 0.1, 2000, 3000]
        priv_reg_coef_schedual_resume = [0, 0.1, 0, 1]

    '''
    This class configures the neural network architecture for the RL high-level policy.
    '''
    class policy():
        '''
        Sets the initial standard deviation of action noise to 1.0, adding randomness to actions for exploration.
        '''
        init_noise_std = 1.0
        
        '''
        Enables continuing the noise standard deviation from the previous training run, maintaining exploration levels.
        '''
        continue_from_last_std = True
        '''
        Sets the dimensions of the scan encoder neural network to None, disabling it (since use_camera = False and scan data is likely processed directly).
        '''
        scan_encoder_dims = [128,64]  #None#[128, 64, 32]
        
        '''
        Sets the hidden layer sizes for the actor network (policy) to 512, 256, and 128 neurons, defining a deep neural network.
        '''
        actor_hidden_dims = [512, 256, 128]
        '''
        Sets the hidden layer sizes for the critic network (value function) to 512, 256, and 128 neurons, matching the actor for consistency.
        '''
        critic_hidden_dims = [512, 256, 128]
        '''
        Sets the privileged encoder dimensions to an empty list, disabling a separate encoder for privileged information (handled in n_priv_latent).
        '''
        #priv_encoder_dims = [64, 20]
        priv_encoder_dims = [] # not used 
        '''
        Sets the activation function for neural network layers to ELU (Exponential Linear Unit), which helps with gradient flow.
        '''
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        '''
        Configures a recurrent neural network (RNN) for the policy:
        rnn_type: Uses LSTM (Long Short-Term Memory).
        rnn_hidden_size: Sets the hidden state size to 512.
        rnn_num_layers: Uses 1 LSTM layer.
        '''
        # only for 'ActorCriticRecurrent':
        rnn_type = 'lstm'
        rnn_hidden_size = 512
        rnn_num_layers = 1

        '''
        Disables applying a tanh activation to the encoder output, allowing raw outputs.
        '''
        tanh_encoder_output = False
        
        '''
        Specifies 3 cost functions, matching the costs class in config above(position, torque, velocity limits).
        '''
        num_costs = 3 #no cost functions in high-level policy training

        '''
        teacher_act: Enables teacher actions,  using a pre-trained policy to guide training.
        imi_flag: Enables imitation learning, where the policy learns from demonstrations or a teacher.
        '''
        teacher_act = False
        imi_flag = False

    '''
    This class configures the training loop and experiment settings.
    '''
    class runner():
        run_name = 'go2_barlowtwins'
        experiment_name = 'rough_go2_constraint'
        policy_class_name = 'ActorCriticBarlowTwins'
        runner_class_name = 'OnConstraintHighPolicyRunner'
        algorithm_class_name = 'NP3O'
        '''
        Sets the maximum number of training iterations to 10,000, defining the training duration.
        '''
        max_iterations = 10000
        '''
        Sets the number of steps per environment per iteration to 24, determining how many actions are taken before a policy update.
        '''
        num_steps_per_env = 24 # storage里面保存的number，换句话说，每运行24个step才会update policy一次
        
        '''
        Disables resuming from a checkpoint (resume = False) and leaves the checkpoint path empty, starting training from scratch.
        '''
        resume = False

        # # Prev-Terrain Curriculum
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Feb27_00-53-45_go2_barlowtwins/model_250.pt' # updated from load_run and chkpt
        # # So on March 05-= I am using the checkpoint from 11-19-06   ## Success rate was already 0.934 with this one
        # # I am starting phase 2 rewards including payload coordination, efficient Navigation and all that and highobs dim = 29
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar05_11-19-06_go2_barlowtwins/model_750.pt'

        # # It was successful with the success rate going on till 0.98. So for next phase I will be chaning the scales of rewards again to get more focus on coordination
        # # The checkpoint here is from the training after completing the one done above and continuing from that oneewards
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar05_12-37-17_go2_barlowtwins/model_750.pt'


        # # New Terrain Curriculum (Based on update on success)
        # Phase 1 rewards . Success Rate: 0.94
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar05_17-52-11_go2_barlowtwins/model_2000.pt'

        # #Phase 2 rewards , success rate: 0.94 again and increasing
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar05_22-18-16_go2_barlowtwins/model_1500.pt'

        ## March 06-03
        ## With older domain rand setup (where push occured barely because push time was every 15s)
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar06_17-11-20_go2_barlowtwins/model_1000.pt'

        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar06_23-18-02_go2_barlowtwins/model_1000.pt'
        
        # March 13-
        ## This is the checkpoint with just two enabled rewards (success and navigation)
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar13_12-04-57_go2_barlowtwins/model_1500.pt'

        ## this is the checkpoint enabling other rewards for better locomotion and payload transport
        ## Now from this checkpoint we continue enabling the obstacles and scan heights


        ## +=================This section is after starting to work with scan observations and obstacle avoidance rewards=================+
        ## This is the one done in 16Mar with n_scan enabled and scan encoder being trained for actor and critic to process scan observations.
        ## Before this checkpoint I also checked this checkpoint with just navigation, success and time penalty rewards but the success condition didn't have stable motion in it
            #resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar16_22-13-33_go2_barlowtwins/model_250.pt'
        ## With  (1st phase it takes some iterations to get 0.95 success rate 1000 iterations)
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar16_22-54-37_go2_barlowtwins/model_5500.pt'  ## With this setting robots seems to be turining towards target but since efficeint navigation isn't much (like mean rewards is lesser, the speed is too quick which makes it stability difficult)

        # ## March18_with_obstacles as well as rewards for obstacle avoidance and path smoothness. With this checkpoint the robot seems to be learning to avoid obstacles as well as navigate towards target. The success rate is around 0.95 and the mean rewards are higher than before which means the robot is learning to navigate more efficiently as well.
        # resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar18_00-59-08_go2_barlowtwins/model_4500.pt'




        resume_path = '/home/kkharel2/legged_hunt2-master/multi_payload_transport/logs/rough_go2_constraint/Mar20_14-11-01_go2_barlowtwins/model_500.pt' ## With 84 nscan dim and no obstacles
        save_interval = 250 # check for potential saves every this many iterations
        

        
    class depth_encoder:
        if_depth = Go2Config.depth.use_camera
        depth_shape = Go2Config.depth.resized
        buffer_len = Go2Config.depth.buffer_len
        hidden_dims = 512
        learning_rate = 1.e-3
        num_steps_per_env = Go2Config.depth.update_interval * 24
 