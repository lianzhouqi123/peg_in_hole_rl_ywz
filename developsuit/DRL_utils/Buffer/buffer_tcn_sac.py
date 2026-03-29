import torch

# 全局变量：自动检测并选择运算设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SACReplayBufferWarp:
    def __init__(self, capacity, obs_shape, action_dim):
        """
        全张量化多环境并行的 Off-Policy 经验回放池。
        :param capacity: Buffer 的最大总容量 (例如 100000)
        :param obs_shape: 观测的维度，支持时序多维 (例如 (5, 12))
        :param action_dim: 动作维度 (残差网络通常是 6)
        """
        self.capacity = int(capacity)
        
        # 兼容处理：如果传入的是整数，转为元组；如果是元组/列表，直接使用
        self.obs_shape = (obs_shape,) if isinstance(obs_shape, int) else tuple(obs_shape)
        self.action_dim = action_dim
        
        self.ptr = 0  # 当前插入指针
        self.current_size = 0  # 当前池子里的有效数据量

        # ========== 预分配 1D 扁平化 GPU 内存 ==========
        # 注意：Off-Policy 不再需要区分 num_steps 和 num_envs，
        # 直接拉平为 capacity 长度的巨型张量，方便极致的随机采样！
        self.obs = torch.zeros((self.capacity, *self.obs_shape), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((self.capacity, *self.obs_shape), dtype=torch.float32, device=device)
        self.actions = torch.zeros((self.capacity, action_dim), dtype=torch.float32, device=device)
        
        # Reward 和 Done 存为 1D，采样后在算法端 view(-1, 1) 即可
        self.rewards = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.dones = torch.zeros(self.capacity, dtype=torch.float32, device=device)

    def push(self, obs, action, reward, next_obs, done):
        """
        批量插入多环境数据。
        传入的张量第一维应当是 num_envs。
        """
        num_envs = obs.shape[0]
        
        # 计算本次插入的结束位置
        end_idx = self.ptr + num_envs

        if end_idx <= self.capacity:
            # 🌟 情况 1：尾部空间充足，直接整体写入
            self.obs[self.ptr:end_idx].copy_(obs)
            self.actions[self.ptr:end_idx].copy_(action)
            self.rewards[self.ptr:end_idx].copy_(reward)
            self.next_obs[self.ptr:end_idx].copy_(next_obs)
            self.dones[self.ptr:end_idx].copy_(done.float()) # 确保 bool 转为 float
        else:
            # 🌟 情况 2：尾部空间不足，触发环形覆盖 (Wrap-around)
            overflow = end_idx - self.capacity
            fit = num_envs - overflow

            # 前半截：填满 Buffer 尾部
            self.obs[self.ptr:self.capacity].copy_(obs[:fit])
            self.actions[self.ptr:self.capacity].copy_(action[:fit])
            self.rewards[self.ptr:self.capacity].copy_(reward[:fit])
            self.next_obs[self.ptr:self.capacity].copy_(next_obs[:fit])
            self.dones[self.ptr:self.capacity].copy_(done[:fit].float())

            # 后半截：覆盖 Buffer 头部
            self.obs[:overflow].copy_(obs[fit:])
            self.actions[:overflow].copy_(action[fit:])
            self.rewards[:overflow].copy_(reward[fit:])
            self.next_obs[:overflow].copy_(next_obs[fit:])
            self.dones[:overflow].copy_(done[fit:].float())

        # 更新环形指针和当前数据量
        self.ptr = (self.ptr + num_envs) % self.capacity
        self.current_size = min(self.current_size + num_envs, self.capacity)

    def sample(self, batch_size):
        """
        O(1) 极速随机采样。
        直接生成随机索引，利用 PyTorch 的 Advanced Indexing 一次性抓取。
        """
        # 生成 [0, current_size-1] 之间的随机整数索引
        idxs = torch.randint(0, self.current_size, size=(batch_size,), device=device)

        return (
            self.obs[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_obs[idxs],
            self.dones[idxs]
        )

    def size(self):
        """获取当前池子里的数据量"""
        return self.current_size