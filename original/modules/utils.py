import torch
import torch.nn as nn

class StateHistoryEncoder(nn.Module):
    '''
    StateHistoryEncoder 是一个结合了​​全连接层​​和​​1D卷积层​​的编码器，专为处理时序状态历史数据设计.
    ​​输入​​：
        形状为 (batch_size, num_hist, num_prop) 的时序状态序列。
    ​输出​​：
        形状为 (batch_size, output_size) 的编码特征向量。
    ​核心结构​​：
        ​​全连接投影层​​：将原始状态维度 num_prop 映射到更高维空间。
        ​​1D卷积层​​：沿时间维度提取时序模式（根据 num_hist 选择不同卷积结构）。
        ​​输出层​​：将卷积结果映射到固定维度（output_size=16）。
    '''
    def __init__(self, activation_fn, input_size, tsteps, output_size, tanh_encoder_output=False,final_act=True):
        # self.device = device
        super(StateHistoryEncoder, self).__init__()
        self.activation_fn = activation_fn
        self.tsteps = tsteps

        channel_size = 10
        # last_activation = nn.ELU()

        # 全连接投影层 (self.encoder)​
        # 将原始状态从 num_prop 维度映射到 3 * channel_size=30 维（channel_size=10）。
        self.encoder = nn.Sequential(
                nn.Linear(input_size, 3 * channel_size), self.activation_fn,
                )

        # 根据 num_hist 选择不同的卷积结构
        # 不同历史长度使用不同的卷积核和步长，确保最终时间维度均压缩到 ​​3​​。
        # 最终通过 Flatten() 将通道和时间维合并，得到 (batch_size, 30)。    
        if tsteps == 50:
            self.conv_layers = nn.Sequential(
                    nn.Conv1d(in_channels = 3 * channel_size, out_channels = 2 * channel_size, kernel_size = 8, stride = 4), self.activation_fn,
                    nn.Conv1d(in_channels = 2 * channel_size, out_channels = channel_size, kernel_size = 5, stride = 1), self.activation_fn,
                    nn.Conv1d(in_channels = channel_size, out_channels = channel_size, kernel_size = 5, stride = 1), self.activation_fn, nn.Flatten())
        elif tsteps == 10:
            self.conv_layers = nn.Sequential(
                nn.Conv1d(in_channels = 3 * channel_size, out_channels = 2 * channel_size, kernel_size = 4, stride = 2), self.activation_fn,
                nn.Conv1d(in_channels = 2 * channel_size, out_channels = channel_size, kernel_size = 2, stride = 1), self.activation_fn,
                nn.Flatten())
        elif tsteps == 20:
            self.conv_layers = nn.Sequential(
                nn.Conv1d(in_channels = 3 * channel_size, out_channels = 2 * channel_size, kernel_size = 6, stride = 2), self.activation_fn,
                nn.Conv1d(in_channels = 2 * channel_size, out_channels = channel_size, kernel_size = 4, stride = 2), self.activation_fn,
                nn.Flatten())
        else:
            raise(ValueError("tsteps must be 10, 20 or 50"))

        
        # 输出层 (self.linear_output)​
        # 作用​​：将 30 维特征映射到目标输出维度。
        # ​​激活函数​​：根据 final_act 决定是否在输出层后添加激活。
        if final_act:
            self.linear_output = nn.Sequential(
                nn.Linear(channel_size * 3, output_size), self.activation_fn
                )
        else:
            self.linear_output = nn.Sequential(nn.Linear(channel_size * 3, output_size))

    def forward(self, obs):
        # nd * T * n_proprio
        nd = obs.shape[0]  # batch_size
        T = self.tsteps  # num_hist
        # print("obs device", obs.device)
        # print("encoder device", next(self.encoder.parameters()).device)
        
        # # 步骤1：全连接投影 (batch_size * T, num_prop) → (batch_size * T, 30)
        projection = self.encoder(obs.reshape([nd * T, -1])) 
        
        output = self.conv_layers(projection.reshape([nd, T, -1]).permute((0, 2, 1)))
        output = self.linear_output(output)
        return output


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, eps=1e-2, until=None):
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
            exceeds it.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
        self.count = 0

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    def forward(self, x):
        """Normalize mean and variance of values based on empirical values.

        Args:
            x (ndarray or Variable): Input values

        Returns:
            ndarray or Variable: Normalized output values
        """

        if self.training:
            self.update(x)
        return (x - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x):
        """Learn input values without computing the output values of them"""

        if self.until is not None and self.count >= self.until:
            return

        count_x = x.shape[0]
        self.count += count_x
        rate = count_x / self.count

        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        self._std = torch.sqrt(self._var)

    @torch.jit.unused
    def inverse(self, y):
        return y * (self._std + self.eps) + self._mean
    
def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None

def off_diagonal(x):
    n,m = x.shape
    assert n==m
    return x.flatten()[:-1].view(n-1,n+1)[:,1:].flatten()

def mlp_batchnorm_factory(activation, input_dims, out_dims, hidden_dims,last_act=False,bias=True):
    layers = []
    layers.append(nn.Linear(input_dims, hidden_dims[0],bias=bias))
    layers.append(nn.BatchNorm1d(hidden_dims[0]))
    layers.append(activation)
    for l in range(len(hidden_dims)-1):
        layers.append(nn.Linear(hidden_dims[l], hidden_dims[l + 1],bias=bias))
        layers.append(nn.BatchNorm1d(hidden_dims[l + 1]))
        layers.append(activation)

    if out_dims:
        layers.append(nn.Linear(hidden_dims[-1], out_dims,bias=bias))
    if last_act:
        layers.append(activation)

    return layers

def mlp_factory(activation, input_dims, out_dims, hidden_dims,last_act=False):
    ''' 提供通用的 MLP 生成模板，可复用在不同场景。
    ​参数说明​​：
            参数	     作用
            activation	每层后的激活函数（如 nn.ReLU()）
            input_dims	输入特征维度
            out_dims	输出维度（若为 None，则输出维度由 hidden_dims[-1] 决定）
            hidden_dims	隐藏层维度列表（如 [64, 32]）
            last_act	是否在最后一层后添加激活函数
    生成逻辑​​：
        ​​输入层​​：将 input_dims 映射到第一个隐藏层维度。
        ​​隐藏层​​：按列表顺序逐层连接。
        ​​输出层​​：如果 out_dims 不为 None，添加最终线性层。
        ​​激活函数​​：每层后默认添加激活函数，最后一层可配置。
    '''
    layers = []
    layers.append(nn.Linear(input_dims, hidden_dims[0]))
    layers.append(activation)
    for l in range(len(hidden_dims)-1):
        layers.append(nn.Linear(hidden_dims[l], hidden_dims[l + 1]))
        layers.append(activation)

    if out_dims:
        layers.append(nn.Linear(hidden_dims[-1], out_dims))
    if last_act:
        layers.append(activation)

    return layers

def mlp_layernorm_factory(activation, input_dims, out_dims, hidden_dims,last_act=False):
    layers = []
    layers.append(nn.Linear(input_dims, hidden_dims[0]))
    layers.append(nn.LayerNorm(hidden_dims[0]))
    layers.append(activation)

    for l in range(len(hidden_dims)-1):
        layers.append(nn.Linear(hidden_dims[l], hidden_dims[l + 1]))
        layers.append(nn.LayerNorm(hidden_dims[l + 1]))
        layers.append(activation)

    if out_dims:
        layers.append(nn.Linear(hidden_dims[-1], out_dims))
    if last_act:
        layers.append(activation)

    return layers
