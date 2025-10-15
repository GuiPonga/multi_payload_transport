import numpy as np
import torch
# Imports the choice function from NumPy’s random module, which allows random selection from a set of options (e.g., picking a terrain type).
from numpy.random import choice
# Imports the terrain_utils module from the Isaac Gym library, which provides helper functions for generating terrain (e.g., slopes, stairs).
from isaacgym import terrain_utils
# Imports the Go2Config class from a configs.config module. 
# # This class  contains configuration settings for the terrain and simulation (e.g., terrain size, types, and scales).
from configs.config import Go2Config

class Terrain:
    
    '''
    The __init__ method is the constructor, called when a Terrain object is created.
    Parameters:
    cfg: Go2Config.terrain: A configuration object (from Go2Config) that holds terrain-specific settings (e.g., size, type, scales).
    num_robots: [not used for now] The number of robots in the simulation, used to determine how many terrain environments are needed.
    -> None: Indicates the method returns nothing.
    '''
    def __init__(self, cfg: Go2Config.terrain, num_robots) -> None:

        self.cfg = cfg # Stores the configuration object in the instance variable (e.g., Go2Config.cfg) for later use.
        self.num_robots = num_robots
        self.type = cfg.mesh_type # Gets the terrain type (e.g., "plane", "trimesh", "none") from the configuration and stores it in self.type.
        self.obstacles_tensor = torch.zeros((cfg.num_rows, cfg.num_cols, 5, 4), dtype=torch.float16)

        # Checks if the terrain type is "none" or "plane" (a flat surface).
        # If true, the constructor exits early (return), as no further terrain generation is needed for these simple cases.
        if self.type in ["none", 'plane']:
            return
        
        self.env_length = cfg.terrain_length # Stores the length of each terrain environment (from the config).
        self.env_width = cfg.terrain_width  # Stores the width of each terrain environment.
        '''
        This line creates a cumulative sum of these proportions using a list comprehension:
        For example, if cfg.terrain_proportions = [0.2, 0.3, 0.5], then self.proportions becomes [0.2, 0.5, 1.0].
        These cumulative values are used to select terrain types randomly based on their probabilities.
        '''
        self.proportions = [np.sum(cfg.terrain_proportions[:i+1]) for i in range(len(cfg.terrain_proportions))]
        # Calculates the total number of sub-terrains (smaller terrain patches) by multiplying the number of rows and columns specified in the config.
        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        # Creates a 3D NumPy array to store the origin (x, y, z coordinates) of each sub-terrain. Initially, all values are set to zero.
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))

        # Calculates the number of pixels along the width of a sub-terrain,
        # and the number of pixels along the length of a sub-terrain based on the horizontal scale specified in the config.
        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)
        
        
        self.border = int(cfg.border_size / self.cfg.horizontal_scale) # Calculates the border size (in pixels)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border # Computes the total number of columns in the terrain grid, including all sub-terrains
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border# Similarly, computes the total number of rows, including all sub-terrains and borders.

        # this is the most important attribute of the class
        # It creates a 2D NumPy array to store the height values of the terrain.
        ##################################################################################
        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        ##################################################################################
        
        if cfg.curriculum:
            self.curiculum()
        elif cfg.selected:
            self.selected_terrain()
        else:
            self.randomized_terrain()

        '''
        Stores the height_field_raw array in self.heightsamples. This array represents the terrain’s height map.
        It will be used when training as the key terrain information.
        '''
        self.heightsamples = self.height_field_raw
        
        '''
        If the terrain type is "trimesh" (a 3D mesh), converts the height map (height_field_raw) into a triangular mesh.
        terrain_utils.convert_heightfield_to_trimesh: A function from terrain_utils that takes:
        height_field_raw: The height map.
        horizontal_scale: The size of each pixel in the x-y plane.
        vertical_scale: The scaling factor for height values.
        slope_treshold: A threshold to filter out steep slopes (to avoid unnavigable terrain).
        Returns vertices (coordinates of mesh points) and triangles (indices defining triangular faces), which are stored in self.vertices and self.triangles.
        '''
        if self.type == "trimesh":
            self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(self.height_field_raw,
                                                                                         self.cfg.horizontal_scale,
                                                                                         self.cfg.vertical_scale,
                                                                                         self.cfg.slope_treshold)
    '''
    This method generates random terrains for each sub-terrain.
    '''
    def randomized_terrain(self):
        for k in range(self.cfg.num_sub_terrains): # Loops over all sub-terrains (from 0 to num_sub_terrains - 1).
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols)) # Converts the 1D index k into 2D coordinates (i, j) for the sub-terrain grid (row i, column j).
            # Generates a random float between 0 and 1 to select a terrain type (based on self.proportions).
            choice = np.random.uniform(0, 1)
            # Randomly selects a difficulty level from [0.5, 0.75, 0.9] for the terrain.
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            # Calls the make_terrain method to create a sub-terrain based on the choice and difficulty.
            terrain = self.make_terrain(choice, difficulty)
            # Adds the generated sub-terrain to the overall height map at position (i, j).
            self.add_terrain_to_map(terrain, i, j)

    '''
    This method generates terrains with a curriculum (progressive difficulty).
    '''
    def curiculum(self):
        for j in range(self.cfg.num_cols): # Loops over each sub-terrain in the grid (rows i, columns j).
            for i in range(self.cfg.num_rows): # Sets difficulty based on the row index, scaled from 0 to 1 (higher rows = higher difficulty).
                difficulty = i / self.cfg.num_rows
                choice = j / self.cfg.num_cols + 0.001 # 地形百分比
                # Generates a sub-terrain using make_terrain and adds it to the height map at (i, j).
                # terrain = self.make_terrain(choice, difficulty)
                # self.add_terrain_to_map(terrain, i, j)
                if i % 2 == 0:
                    terrain = self.make_terrain(choice, difficulty)
                    self.add_terrain_to_map(terrain, i, j)
                else:
                    terrain = self.make_terrain(0, 0)
                    self.add_terrain_to_map(terrain, i, j)


    
    '''
    This method generates a specific terrain type defined in the config.
        terrain_type = self.cfg.terrain_kwargs.pop('type'): Gets the terrain type (e.g., "pyramid_sloped_terrain") from terrain_kwargs and removes it from the dictionary.
        Loops over all sub-terrains, converting the index k to grid coordinates (i, j).
    '''
    def selected_terrain(self):
        terrain_type = self.cfg.terrain_kwargs.pop('type')
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            terrain = terrain_utils.SubTerrain("terrain",
                                                width=self.width_per_env_pixels,
                                                length=self.width_per_env_pixels,
                                                vertical_scale=self.vertical_scale,
                                                horizontal_scale=self.horizontal_scale)

            eval(terrain_type)(terrain, **self.cfg.terrain_kwargs.terrain_kwargs)
            self.add_terrain_to_map(terrain, i, j)

    '''
    Creates a SubTerrain object for a single sub-terrain with the specified dimensions and scales.
    '''
    def make_terrain(self, choice, difficulty):
        
        
        # Creates a SubTerrain object for a single sub-terrain with the specified dimensions and scales.
        terrain = terrain_utils.SubTerrain("terrain",
                                            width=self.width_per_env_pixels,
                                            length=self.width_per_env_pixels,
                                            vertical_scale=self.cfg.vertical_scale,
                                            horizontal_scale=self.cfg.horizontal_scale)
        
        
        
        # Defines parameters for terrain generation based on difficulty: 
        '''
        代码中的slope参数直接对应于实际物理坡度（高度变化与水平距离的比值）
        在给定参数下，slope=0.4表示：
        从地形中心到边缘（4米水平距离）
        高度将增加1.6米
        因此实际坡度确实是0.4（即40%的坡度）
        '''
        slope = difficulty * 0.5 # Slope steepness (scales with difficulty).
        step_height = 0.03 + 0.12 * difficulty # Height of steps in stairs (increases with difficulty).
        discrete_obstacles_height = 0.05 + difficulty * 0.15 # Height of obstacles (increases with difficulty).
        stepping_stones_size = 1.5 * (1.05 - difficulty) # Size of stepping stones (decreases with difficulty).
        stone_distance = 0.05 if difficulty == 0 else 0.1 # Distance between stepping stones (0.05 for zero difficulty, else 0.1).
        gap_size = 1. * difficulty # Size of gaps (scales with difficulty).
        pit_depth = 1. * difficulty # Depth of pits (scales with difficulty).
        
        
        if choice < self.proportions[0]: # If choice is less than the first cumulative proportion, generates a sloped terrain （smooth slope）
            if choice < self.proportions[0] / 2: # If choice is in the lower half of this range, makes the slope negative (downward)
                slope *= -1
            # Calls pyramid_sloped_terrain to create a sloped terrain with the specified slope and a platform size of 3.
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
        
        
        
        elif choice < self.proportions[1]: # if choice is in the next proportion range, generates a sloped terrain and adds random height variations (rough slope)
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=2.) # Creates a sloped terrain.
            # Adds random height noise between -0.05 and 0.05 with a step size of 0.005 and a downsampled scale of 0.2.
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.05, max_height=0.05, step=0.005,
                                                    downsampled_scale=0.2)
        elif choice < self.proportions[3]: # stairs up
            if choice < self.proportions[2]: # stairs down
                step_height *= -1
            terrain_utils.pyramid_stairs_terrain(terrain, step_width=0.31, step_height=step_height,
                                                    platform_size=2.)
        elif choice < self.proportions[4]: # Generates a terrain with discrete rectangular obstacles
            num_rectangles = 20
            rectangle_min_size = 1.
            rectangle_max_size = 2.
            terrain_utils.discrete_obstacles_terrain(terrain, discrete_obstacles_height, rectangle_min_size,
                                                        rectangle_max_size, num_rectangles, platform_size=2.)
        elif choice < self.proportions[5]:  # Generates a stepping stones terrain: 创建由随机高度石块和深坑交替组成的地形.石块呈网格状排列，石块之间有固定间距的深坑,适用于训练机器人的精确落脚能力
                                            # Uses the computed stepping_stones_size and stone_distance.
                                            # Stones have zero height variation (max_height=0).
            terrain_utils.stepping_stones_terrain(terrain, stone_size=stepping_stones_size,
                                                    stone_distance=stone_distance, max_height=0., platform_size=4.)
        elif choice < self.proportions[6]:  # Generates a terrain with gaps
            # Uses the computed gap_size and a platform size of 3.
            gap_terrain(terrain, gap_size=gap_size, platform_size=3.)
        else:
            pit_terrain(terrain, depth=pit_depth, platform_size=4.)

        return terrain

    def add_obs(self, i, j, start_x, end_x, start_y, end_y, difficulty):
            """ adding new obstacles
            """
            if self.type == "plane_obs":
                num_obst_per_terr = self.cfg.num_obs
                difficulty = 2
            else:
                num_obst_per_terr = np.clip(int(difficulty), 0, 5)

            obst_data = torch.zeros((5, 4))  # max 5 obstacles, 4 coordinates for each
            center_x = (start_x + end_x) / 2
            center_y = (start_y + end_y) / 2
            # Calculate center region to avoid
            avoid_radius = min((end_x - start_x), (end_y - start_y)) * 0.4  # 40% of env size

            for k in range(num_obst_per_terr):# num of obstacles

                # Generate random position, avoiding center
                max_attempts = 10
                for attempt in range(max_attempts):
                    # Check if obstacle is too close to center
                    obst_x = np.random.uniform(start_x, end_x)
                    obst_y = np.random.uniform(start_y, end_y)
                    distance_to_center = np.sqrt((obst_x - center_x)**2 + (obst_y - center_y)**2)
                    # Check if obstacle is too close to edges (assuming max obstacle size ~8)
                    edge_margin = 6  # pixels
                    too_close_to_edge = (obst_x < start_x + edge_margin or 
                                        obst_x > end_x - edge_margin or
                                        obst_y < start_y + edge_margin or 
                                        obst_y > end_y - edge_margin)
                    if distance_to_center > avoid_radius and not too_close_to_edge:
                        break

                # random size
                #length = int(0.6/ self.cfg.horizontal_scale)
                if self.type == "plane_obs":
                    length = np.random.uniform(8, 12.5 + difficulty * 0.75)
                    width = np.random.uniform(8, 12.5 + difficulty * 0.75)
                else:
                    length = np.clip(np.random.uniform(2, 2.5 + difficulty * 0.75), 6, 6)
                    width = np.clip(np.random.uniform(2, 2.5 + difficulty * 0.75), 6, 6)
                height =  612
                # height = 3/self.cfg.vertical_scale is 600
                
                obst_x_start = int(obst_x)
                obst_y_start = int(obst_y)
                obst_x_end = int(obst_x + length)
                obst_y_end = int(obst_y + width)
                
                # Store as four corner points: [bottom-left, top-left, bottom-right, top-right]
                self.obstacles_tensor[i, j, k, 0] = obst_x_start  # bottom-left corner    [1, 1]
                self.obstacles_tensor[i, j, k, 1] = obst_y_start    # top-left corner       [1, -1]
                self.obstacles_tensor[i, j, k, 2] = obst_x_end    # bottom-right corner   [-1, 1]
                self.obstacles_tensor[i, j, k, 3] = obst_y_end      # top-right corner      [-1, -1]

                # create obstacle
                self.height_field_raw[int(obst_x):int(obst_x + length), int(obst_y):int(obst_y + width)] = height

    '''
    Adds a sub-terrain’s height map to the overall height_field_raw array.
    '''
    def add_terrain_to_map(self, terrain, row, col):
        i = row # Row and column indices of the sub-terrain.    
        j = col
        
        # map coordinate system
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x: end_x, start_y:end_y] = terrain.height_field_raw

        if self.cfg.obstacles:
            if (i+1) % 2 != 0:
                obst_data = self.add_obs(i, j, start_x, end_x, start_y, end_y, row / self.cfg.num_rows * 8)
        
        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length / 2. - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length / 2. + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width / 2. - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width / 2. + 1) / terrain.horizontal_scale)
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2]) * terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]

# Generates a terrain with a gap in the center. 边缘是深沟
def gap_terrain(terrain, gap_size, platform_size=1.):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size

    terrain.height_field_raw[center_x - x2: center_x + x2, center_y - y2: center_y + y2] = -1000
    terrain.height_field_raw[center_x - x1: center_x + x1, center_y - y1: center_y + y1] = 0


# Generates a terrain with a pit (a sunken area) in the center. 中心是深沟
def pit_terrain(terrain, depth, platform_size=1.):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth




