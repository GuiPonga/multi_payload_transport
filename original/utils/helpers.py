import torch # 导入PyTorch库，用于张量运算，类似于NumPy但支持GPU加速
from torch import Tensor # 导入PyTorch的Tensor类型，用于类型注解。
import numpy as np # 导入NumPy库，用于数学运算（这里主要用于常数如 np.pi）。
from isaacgym.torch_utils import quat_apply, normalize # 从Isaac Gym（一个物理仿真库）的工具模块导入两个函数：quat_apply：将四元数旋转应用于向量。归一化张量（通常用于四元数，确保其模长为1）。
from typing import Tuple
import os
import copy
import torch
import numpy as np
import random
from isaacgym import gymapi
from isaacgym import gymutil


# @ torch.jit.script
def quat_apply_yaw(quat, vec): # quat：四元数，表示旋转（通常是一个形状为 (N, 4) 的张量，N是批量大小）。 vec：三维向量，表示需要旋转的向量（形状通常为 (N, 3)）。
    quat_yaw = quat.clone().view(-1, 4) # 复制输入的四元数 quat，避免修改原始数据。 将四元数张量重塑为形状 (N, 4)，其中 -1 表示自动推断第一维的大小（批量大小）。每个四元数由4个数 (w, x, y, z) 表示。
    '''
    将四元数的 x 和 y 分量（索引0和1）设为0，只保留 w 和 z 分量。
    为什么这样做？ 四元数表示三维旋转，绕Z轴的旋转（偏航角）只依赖于 w 和 z 分量。将 x 和 y 设为0，相当于忽略绕X轴和Y轴的旋转，仅保留偏航角。
    '''
    quat_yaw[:, :2] = 0.
    quat_yaw = normalize(quat_yaw) # 对修改后的四元数进行归一化，确保其模长为1（四元数必须是单位向量才能正确表示旋转）。
    return quat_apply(quat_yaw, vec) # 这个函数的目的是将输入向量 vec 绕Z轴旋转，旋转角度由输入四元数 quat 的偏航分量决定。

'''
函数定义：定义函数 wrap_to_pi，接受一个参数 angles（表示角度的张量，可以是标量或多维张量）。
作用：将输入角度归一化到范围 [-π, π]，常用于机器人或运动控制中，确保角度表示一致。
'''

# @ torch.jit.script
def wrap_to_pi(angles):
    angles %= 2*np.pi
    angles -= 2*np.pi * (angles > np.pi)
    return angles

'''
函数定义：定义函数 torch_rand_sqrt_float，生成指定范围和形状的随机张量。
参数：
lower：随机数下界（浮点数）。
upper：随机数上界（浮点数）。
shape：输出张量的形状（如 (N, M)）。
device：张量所在的设备（如 "cpu" 或 "cuda"）。
'''

# @ torch.jit.script
def torch_rand_sqrt_float(lower, upper, shape, device):
    # type: (float, float, Tuple[int, int], str) -> Tensor
    r = 2*torch.rand(*shape, device=device) - 1
    r = torch.where(r<0., -torch.sqrt(-r), torch.sqrt(r))
    r =  (r + 1.) / 2.
    return (upper - lower) * r + lower


'''
函数定义：定义函数 get_scale_shift，接受一个参数 range（表示数值范围的元组，如 (min, max)）。
作用：计算将范围 [min, max] 映射到 [-1, 1] 所需的缩放（scale）和偏移（shift）参数。
'''

def get_scale_shift(range):
    scale = 2. / (range[1] - range[0])
    shift = (range[1] + range[0]) / 2.
    return scale, shift

'''
这段代码定义了一个函数 random_quat(U)，用于从均匀分布的随机数生成单位四元数（随机旋转）。
U：形状为 (N, 3) 的张量，其中每行包含3个在 [0,1] 范围内均匀分布的随机数
每行的三个随机数 (u1, u2, u3) 用于生成一个四元数
'''

def random_quat(U):
    # 将输入的3个随机数分量分离出来, unsqueeze(1) 将形状从 (N,) 变为 (N,1)，以便后续广播计算
    u1 = U[:,0].unsqueeze(1)
    u2 = U[:,1].unsqueeze(1)
    u3 = U[:,2].unsqueeze(1)
    
    # 使用Shoemake算法将均匀随机数转换为均匀分布的四元数, u1 控制旋转角度, u2 和 u3 控制旋转轴方向, 确保四元数是单位四元数（范数为1）
    q1 = torch.sqrt(1-u1)*torch.sin(2*torch.pi*u2)
    q2 = torch.sqrt(1-u1)*torch.cos(2*torch.pi*u2)
    q3 = torch.sqrt(u1)*torch.sin(2*torch.pi*u3)
    q4 = torch.sqrt(u1)*torch.cos(2*torch.pi*u3)
    Q = torch.cat([q1,q2,q3,q4],dim=-1) # 将四个分量沿最后一个维度拼接
    return Q

'''
class_to_dict 的函数，它的作用是将一个 Python 类的实例对象递归地转换为字典（dict）形式。
这在处理复杂对象结构（如嵌套类、列表等）时非常有用，尤其是在需要将对象序列化为 JSON 或进行深度拷贝时。
例子：
class Address:
    def __init__(self, city):
        self.city = city

class Person:
    def __init__(self, name, age, address):
        self.name = name
        self.age = age
        self.address = address
        self._secret = "hidden"  # 私有属性

address = Address("New York")
person = Person("Alice", 25, [address, "some_string"])

调用 class_to_dict(person) 的输出：
{
    "name": "Alice",
    "age": 25,
    "address": [
        {"city": "New York"},  # Address 实例被转换
        "some_string"          # 字符串直接保留
    ]
}
'''

def class_to_dict(obj) -> dict:
    
    '''
    作用​​：如果 obj 没有 __dict__ 属性（即它不是类实例，如 int、str、list 等），直接返回 obj。
    ​​说明​​：
    Python 类的实例默认有 __dict__ 属性，存储实例的属性和方法。
    基本数据类型（如 123、"abc"）或内置对象（如 list）没有 __dict__，直接返回。
    '''
    if not  hasattr(obj,"__dict__"):
        return obj
    result = {}
    
    '''
    ​​dir(obj)​​：返回 obj 的所有属性和方法名（包括继承的）。
    ​​遍历目的​​：检查每个属性，过滤掉私有属性，并递归处理嵌套结构。
    '''
    for key in dir(obj):
        if key.startswith("_"): # 作用​​：跳过以 _ 开头的属性（如 _private_var），因为这类属性通常是内部使用的，不需要暴露。
            continue
        element = []
        val = getattr(obj, key) # 获取 obj 的 key 属性值。
        if isinstance(val, list): # 如果属性值是 list，递归处理列表中的每个元素。
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val) # 如果属性值不是 list，递归处理该值（可能是嵌套类、基本类型等）。
        result[key] = element # 将处理后的 key 和 element 存入 result 字典。
    return result

def get_args():
    custom_parameters = [
        {"name": "--task", "type": str, "default": "go2N3poHim",
         "help": "Resume training or start testing from a checkpoint. Overrides config file if provided."},
        {"name": "--resume", "action": "store_true", "default": False, "help": "Resume training from a checkpoint"},
        {"name": "--experiment_name", "type": str,
         "help": "Name of the experiment to run or load. Overrides config file if provided."},
        {"name": "--run_name", "type": str, "help": "Name of the run. Overrides config file if provided."},
        {"name": "--load_run", "type": str,
         "help": "Name of the run to load when resume=True. If -1: will load the last run. Overrides config file if provided."},
        {"name": "--checkpoint", "type": int,
         "help": "Saved model checkpoint number. If -1: will load the last checkpoint. Overrides config file if provided."},

        {"name": "--headless", "action": "store_true", "default": False, "help": "Force display off at all times"},
        {"name": "--horovod", "action": "store_true", "default": False, "help": "Use horovod for multi-gpu training"},
        {"name": "--rl_device", "type": str, "default": "cuda:0",
         "help": 'Device used by the RL algorithm, (cpu, gpu, cuda:0, cuda:1 etc..)'},
        {"name": "--num_envs", "type": int,
         "help": "Number of environments to create. Overrides config file if provided."},
        {"name": "--seed", "type": int, "help": "Random seed. Overrides config file if provided."},
        {"name": "--max_iterations", "type": int,
         "help": "Maximum number of training iterations. Overrides config file if provided."},
    ]
    # parse arguments
    args = gymutil.parse_arguments(
        description="RL Policy",
        custom_parameters=custom_parameters)

    # name allignment
    args.sim_device_id = args.compute_device_id
    args.sim_device = args.sim_device_type
    if args.sim_device == 'cuda':
        args.sim_device += f":{args.sim_device_id}"
    return args

def parse_sim_params(args, cfg):
    # code from Isaac Gym Preview 2
    # initialize sim params
    sim_params = gymapi.SimParams()

    # set some values from args
    if args.physics_engine == gymapi.SIM_FLEX:
        if args.device != "cpu":
            print("WARNING: Using Flex with GPU instead of PHYSX!")
    elif args.physics_engine == gymapi.SIM_PHYSX:
        sim_params.physx.use_gpu = args.use_gpu
        sim_params.physx.num_subscenes = args.subscenes
    sim_params.use_gpu_pipeline = args.use_gpu_pipeline

    # if sim options are provided in cfg, parse them and update/override above:
    if "sim" in cfg:
        gymutil.parse_sim_config(cfg["sim"], sim_params)

    # Override num_threads if passed on the command line
    if args.physics_engine == gymapi.SIM_PHYSX and args.num_threads > 0:
        sim_params.physx.num_threads = args.num_threads

    return sim_params