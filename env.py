"""
简化的UAV拓扑环境 - 核心Gym环境
移除了MPC控制器和复杂训练逻辑，专注于环境本身的功能
"""

import numpy as np
import pygame
import torch
import gym
from gym import spaces
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import copy

# 动态导入GAT模型
import importlib.util
import os

def _import_gat_model():
    """动态导入GAT模型"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    gat_model_path = os.path.join(current_dir, 'gat_model_top_lstm.py')

    spec = importlib.util.spec_from_file_location("gat_model_top", gat_model_path)
    gat_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gat_module)

    return gat_module.UAVAttentionNetwork, gat_module.create_adjacency_matrices

UAVAttentionNetwork, create_adjacency_matrices = _import_gat_model()


class UAVTopologyEnv(gym.Env):
    """
    UAV拓扑环境 - 核心环境类
    专注于环境状态管理、物理仿真、观察计算
    """

    def __init__(self,
                 render_mode=None,
                 experiment_type='normal',
                 num_agents=6,
                 num_targets=10,
                 max_steps=200,
                 min_active_agents=3,
                 max_active_agents=None,
                 world_size=1.0,
                 max_speed=3.0,
                 communication_range=1.0,
                 coverage_radius=0.5,
                 dt=0.1):

        # 基础参数设置
        self.num_agents = num_agents
        self.num_targets = num_targets
        self.world_size = world_size
        self.max_steps = max_steps
        self.experiment_type = experiment_type
        self.render_mode = render_mode
        self.curr_step = 0
        self.max_coverage_rate = 0.0

        # 物理参数
        self.max_speed = max_speed
        self.communication_range = communication_range
        self.coverage_radius = coverage_radius
        self.dt = dt

        # 拓扑参数
        self.min_active_agents = min_active_agents
        self.max_active_agents = max_active_agents or num_agents

        # 拓扑实验概率
        self.normal_probability = 0.60
        self.loss_probability = 0.25
        self.addition_probability = 0.15

        # 状态变量
        self.active_agents = list(range(self.num_agents))
        self.agents = [f"agent_{i}" for i in range(self.num_agents)]

        # 位置和速度
        self.agent_pos = np.zeros((self.num_agents, 2), dtype=np.float32)
        self.agent_vel = np.zeros((self.num_agents, 2), dtype=np.float32)
        self.target_pos = np.zeros((self.num_targets, 2), dtype=np.float32)

        # Episode计划
        self.episode_plan = {
            'type': 'normal',
            'trigger_step': None,
            'executed': False
        }

        # GAT缓存
        self.gat_cache = {
            'features': None,
            'last_update_step': -1,
            'update_interval': 3
        }

        # 速度限制参数
        self.max_base_speed = 1.0
        self.connectivity_speed_factor = 0.5
        self.min_speed_limit = 0.2

        # 连接性历史记录
        self.connectivity_history = []
        self.speed_limits_history = []

        # GAT网络
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gat_model = UAVAttentionNetwork(
            uav_features=4,
            target_features=2,
            hidden_size=64,
            heads=4,
            dropout=0.1,
            device=self.device
        )
        self.gat_model.train()
        self.training = True

        # 历史记录
        self.coverage_history = []
        self.prev_actions = np.zeros((self.num_agents, 2), dtype=np.float32)

        # 加速度控制参数
        self.max_acceleration = 0.4
        self.damping_factor = 0.95

        # 覆盖奖励参数
        self.covered_targets = set()

        # 优先目标点参数
        self.priority_targets_ratio = 0.5
        self.num_priority_targets = int(self.num_targets * self.priority_targets_ratio)
        self.priority_target_indices = []

        # 设置观察和动作空间
        self._setup_spaces()

        # 渲染相关
        self.screen = None
        self.clock = None
        self.width, self.height = (800, 800)
        self.metadata = {"render_fps": 60}
        self.font = None

    def _setup_spaces(self):
        """设置观察和动作空间"""
        # 观察维度计算
        obs_dim = (
            4 +                           # 基础状态 (位置+速度)
            2 * self.num_targets +       # 目标相对位置
            2 * (self.num_agents - 1) +  # 邻居信息
            32 +                         # GAT特征
            3                            # 拓扑信息
        )

        # 观察空间
        self.observation_spaces = {
            agent: spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
            for agent in self.agents
        }

        # 动作空间 - 标准控制
        self.action_spaces = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            for agent in self.agents
        }

    def reset(self, seed=None):
        """重置环境"""
        if seed is not None:
            np.random.seed(seed)

        self.curr_step = 0
        self.max_coverage_rate = 0.0
        self.active_agents = list(range(self.num_agents))

        # 重置奖励相关参数
        self.covered_targets = set()

        # 初始化UAV位置（底部排列）
        self.agent_pos = []
        bottom_y = -self.world_size + 0.15
        spacing = 2 * self.world_size / (self.num_agents + 1)
        for i in range(self.num_agents):
            x = -self.world_size + (i + 1) * spacing
            self.agent_pos.append([x, bottom_y])
        self.agent_pos = np.array(self.agent_pos, dtype=np.float32)

        self.agent_vel = np.zeros((self.num_agents, 2), dtype=np.float32)

        # 初始化目标位置
        self.target_pos = np.random.uniform(-self.world_size*0.85, self.world_size*0.85,
                                          (self.num_targets, 2)).astype(np.float32)

        # 重置历史记录
        self.coverage_history = []
        self.prev_actions = np.zeros((self.num_agents, 2), dtype=np.float32)

        # 重置GAT缓存
        self.gat_cache['features'] = None
        self.gat_cache['last_update_step'] = -1

        # 重置速度限制历史
        self.connectivity_history = []
        self.speed_limits_history = []

        # 制定episode计划
        self._plan_episode()

        # 重置LSTM状态
        if hasattr(self.gat_model, 'reset_lstm_states'):
            self.gat_model.reset_lstm_states()

        # 随机选择优先目标点
        self.priority_target_indices = np.random.choice(
            self.num_targets,
            size=self.num_priority_targets,
            replace=False
        ).tolist()

        # 返回观察
        obs_list = self._get_obs()
        return {f"agent_{i}": obs_list[i] for i in range(self.num_agents)}, {}

    def step(self, actions):
        """执行一步环境仿真"""
        self.curr_step += 1

        # 计算当前步的动态速度限制
        speed_limits = self._compute_connectivity_based_speed_limits()
        self.speed_limits_history.append(speed_limits.copy())

        # 记录速度违规情况
        speed_violations = {}

        # 执行动作
        for i, agent in enumerate(self.agents):
            if i in self.active_agents and agent in actions:
                action = np.array(actions[agent], dtype=np.float32)
                action = np.clip(action, -1.0, 1.0)

                # 更新智能体动力学
                self._update_agent_dynamics(i, action, speed_limits[i], speed_violations, agent)

                # 记录动作
                self.prev_actions[i] = action

        # 检查拓扑变化
        self._check_topology_change()

        # 计算奖励 - 这里返回简单奖励，具体奖励计算由外部模块处理
        rewards = self._compute_basic_rewards()

        # 检查结束条件
        dones = {agent: self.curr_step >= self.max_steps for agent in self.agents}
        truncated = dones.copy()

        # 获取观察
        obs_list = self._get_obs()
        observations = {f"agent_{i}": obs_list[i] for i in range(self.num_agents)}

        # 环境信息
        info = {
            'speed_violations': speed_violations,
            'coverage_rate': self.calculate_coverage_complete()[0],
            'connectivity': self.calculate_coverage_complete()[1],
            'active_agents': self.active_agents.copy(),
            'step': self.curr_step
        }

        return observations, rewards, dones, truncated, info

    def get_state(self) -> Dict:
        """获取当前环境状态 - 供外部算法使用"""
        return {
            'positions': self.agent_pos.copy(),
            'velocities': self.agent_vel.copy(),
            'targets': self.target_pos.copy(),
            'active_agents': self.active_agents.copy(),
            'communication_range': self.communication_range,
            'coverage_radius': self.coverage_radius,
            'world_size': self.world_size,
            'step': self.curr_step,
            'gat_features': self._compute_gat_features()
        }

    def _compute_basic_rewards(self):
        """计算基础奖励 - 简化版本"""
        rewards = {}

        # 计算覆盖率
        coverage_rate, fully_connected, _, _, _ = self.calculate_coverage_complete()

        # 基础奖励：覆盖率 + 连通性
        base_reward = coverage_rate * 10.0
        if fully_connected:
            base_reward += 5.0
        else:
            base_reward -= 5.0

        # 为每个智能体分配相同的基础奖励
        for i, agent in enumerate(self.agents):
            if i in self.active_agents:
                rewards[agent] = base_reward
            else:
                rewards[agent] = 0.0

        return rewards

    def _plan_episode(self):
        """制定episode拓扑变化计划"""
        if self.experiment_type != 'probabilistic':
            self.episode_plan = {'type': 'normal', 'trigger_step': None, 'executed': False}
            return

        # 根据概率决定episode类型
        rand = np.random.random()

        if rand < self.normal_probability:
            episode_type = 'normal'
            trigger_step = None
        elif rand < self.normal_probability + self.loss_probability:
            episode_type = 'loss'
            trigger_step = int(self.max_steps * (0.3 + 0.4 * np.random.random()))
        else:
            episode_type = 'addition'
            trigger_step = int(self.max_steps * (0.3 + 0.4 * np.random.random()))

        self.episode_plan = {
            'type': episode_type,
            'trigger_step': trigger_step,
            'executed': False
        }

    def _check_topology_change(self):
        """检查并执行拓扑变化"""
        if (self.episode_plan['type'] != 'normal' and
            not self.episode_plan['executed'] and
            self.curr_step >= self.episode_plan['trigger_step']):

            if self.episode_plan['type'] == 'loss':
                success = self._execute_uav_loss()
            elif self.episode_plan['type'] == 'addition':
                success = self._execute_uav_addition()
            else:
                success = False

            if success:
                self.episode_plan['executed'] = True

    def _execute_uav_loss(self):
        """执行UAV损失"""
        if len(self.active_agents) <= self.min_active_agents:
            return False

        lost_uav = np.random.choice(self.active_agents)
        self.active_agents.remove(lost_uav)
        return True

    def _execute_uav_addition(self):
        """执行UAV添加"""
        if len(self.active_agents) >= self.max_active_agents:
            return False

        inactive_uavs = [i for i in range(self.num_agents) if i not in self.active_agents]
        if not inactive_uavs:
            return False

        new_uav = np.random.choice(inactive_uavs)
        self.active_agents.append(new_uav)

        # 重新初始化位置
        self.agent_pos[new_uav] = np.random.uniform(-self.world_size, self.world_size, 2)
        self.agent_vel[new_uav] = np.zeros(2)
        return True

    def _get_obs(self):
        """获取观察"""
        # 计算GAT特征（使用缓存）
        gat_features = self._compute_gat_features()

        # 预计算公共数据
        active_agents_ratio = len(self.active_agents) / self.num_agents
        time_progress = self.curr_step / self.max_steps

        # 批量计算目标相对位置
        target_relative_all = []
        for i in range(self.num_agents):
            target_relative = (self.target_pos - self.agent_pos[i]).flatten()
            target_relative_all.append(target_relative)

        # 批量计算邻居相对位置
        neighbor_relative_all = []
        for i in range(self.num_agents):
            neighbor_relative = []
            for j in range(self.num_agents):
                if j != i:
                    if j in self.active_agents:
                        relative_pos = self.agent_pos[j] - self.agent_pos[i]
                        neighbor_relative.extend(relative_pos)
                    else:
                        neighbor_relative.extend([0.0, 0.0])
            neighbor_relative_all.append(neighbor_relative)

        # 批量转换GAT特征
        gat_features_np = []
        for i in range(self.num_agents):
            if i < len(gat_features):
                gat_feat = gat_features[i]
                if torch.is_tensor(gat_feat):
                    if gat_feat.requires_grad:
                        gat_feat = gat_feat.detach().cpu().numpy()
                    else:
                        gat_feat = gat_feat.cpu().numpy()
                gat_features_np.append(gat_feat)
            else:
                gat_features_np.append(np.zeros(32, dtype=np.float32))

        # 组装观察
        obs_list = []
        for i in range(self.num_agents):
            obs_parts = [
                self.agent_pos[i],                    # 位置
                self.agent_vel[i],                    # 速度
                target_relative_all[i],               # 目标相对位置
                neighbor_relative_all[i],             # 邻居信息
                gat_features_np[i],                   # GAT特征
                [active_agents_ratio,                 # 活跃比例
                 float(i in self.active_agents),      # 自身状态
                 time_progress]                       # 时间进度
            ]

            obs = np.concatenate(obs_parts).astype(np.float32)
            obs_list.append(obs)

        return obs_list

    def _compute_gat_features(self):
        """计算GAT特征"""
        # 检查是否需要更新GAT特征（缓存机制）
        if (self.gat_cache['features'] is not None and
            self.curr_step - self.gat_cache['last_update_step'] < self.gat_cache['update_interval']):
            return self.gat_cache['features']

        # 准备输入数据
        uav_features = np.concatenate([self.agent_pos, self.agent_vel], axis=1)

        # 一次性传输所有数据到GPU
        with torch.no_grad():
            uav_tensor = torch.FloatTensor(uav_features).to(self.device, non_blocking=True)
            target_tensor = torch.FloatTensor(self.target_pos).to(self.device, non_blocking=True)
            uav_pos_tensor = torch.FloatTensor(self.agent_pos).to(self.device, non_blocking=True)
            target_pos_tensor = torch.FloatTensor(self.target_pos).to(self.device, non_blocking=True)

        # 创建邻接矩阵
        uav_adj, uav_target_adj = create_adjacency_matrices(
            uav_pos_tensor, target_pos_tensor,
            self.communication_range, self.coverage_radius,
            active_uavs=self.active_agents
        )

        # 为LSTM准备智能体ID和重置状态标志
        agent_ids = list(range(self.num_agents))
        reset_states = (self.curr_step == 0)

        # GAT+LSTM前向传播
        with torch.set_grad_enabled(self.training):
            gat_features = self.gat_model(
                uav_tensor,
                target_tensor,
                uav_adj,
                uav_target_adj,
                active_agents=self.active_agents,
                agent_ids=agent_ids,
                reset_states=reset_states
            )

        if not self.training:
            gat_features = gat_features.detach()

        # 更新缓存
        self.gat_cache['features'] = gat_features
        self.gat_cache['last_update_step'] = self.curr_step

        return gat_features

    def _compute_connectivity_based_speed_limits(self):
        """计算基于连接性的速度限制"""
        speed_limits = np.full(self.num_agents, self.max_base_speed, dtype=np.float32)

        # 计算当前连接性矩阵
        connectivity_matrix = self._compute_connectivity_matrix()

        for i in range(self.num_agents):
            if i not in self.active_agents:
                speed_limits[i] = 0.0
                continue

            # 找到关键邻居集合
            critical_neighbors = self._find_critical_neighbors(i, connectivity_matrix)

            # 简化的速度限制策略
            if len(critical_neighbors) == 0:
                speed_limits[i] = self.max_base_speed
            elif len(critical_neighbors) == 1:
                speed_limits[i] = self.max_base_speed * 0.8
            elif len(critical_neighbors) == 2:
                speed_limits[i] = self.max_base_speed * 0.7
            else:
                speed_limits[i] = self.max_base_speed * 0.5

        return speed_limits

    def _compute_connectivity_matrix(self):
        """计算连接性矩阵"""
        n = self.num_agents
        connectivity_matrix = np.zeros((n, n), dtype=bool)

        for i in range(n):
            for j in range(i+1, n):
                if i in self.active_agents and j in self.active_agents:
                    dist = np.linalg.norm(self.agent_pos[i] - self.agent_pos[j])
                    if dist <= self.communication_range:
                        connectivity_matrix[i, j] = True
                        connectivity_matrix[j, i] = True

        return connectivity_matrix

    def _find_critical_neighbors(self, agent_id, connectivity_matrix):
        """找到agent的关键邻居集合"""
        critical_neighbors = []

        # 获取当前邻居
        current_neighbors = np.where(connectivity_matrix[agent_id])[0]

        for neighbor in current_neighbors:
            if neighbor in self.active_agents:
                # 检查移除这个连接是否会影响全局连通性
                temp_matrix = connectivity_matrix.copy()
                temp_matrix[agent_id, neighbor] = False
                temp_matrix[neighbor, agent_id] = False

                if not self._is_graph_connected(temp_matrix):
                    critical_neighbors.append(neighbor)

        return critical_neighbors

    def _is_graph_connected(self, adjacency_matrix):
        """检查图是否连通（使用DFS）"""
        active_indices = [i for i in range(self.num_agents) if i in self.active_agents]

        if len(active_indices) <= 1:
            return True

        # 从第一个活跃节点开始DFS
        visited = set()
        stack = [active_indices[0]]

        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)

            # 添加所有连接的邻居
            for neighbor in range(self.num_agents):
                if (neighbor in self.active_agents and
                    neighbor not in visited and
                    adjacency_matrix[node, neighbor]):
                    stack.append(neighbor)

        return len(visited) == len(active_indices)

    def _update_agent_dynamics(self, agent_idx, action, speed_limit, speed_violations, agent_name):
        """更新单个智能体的动力学状态（加速度控制）"""
        # 1. 动作转换为加速度
        acceleration = action * self.max_acceleration

        # 2. 更新速度（积分）
        new_velocity = self.agent_vel[agent_idx] + acceleration * self.dt

        # 3. 应用阻尼
        new_velocity *= self.damping_factor

        # 4. 应用连接性速度限制
        current_speed = np.linalg.norm(new_velocity)

        if current_speed > speed_limit:
            # 速度超限，按比例缩放
            if current_speed > 0:
                scale_factor = speed_limit / current_speed
                actual_velocity = new_velocity * scale_factor
            else:
                actual_velocity = new_velocity

            # 记录违规
            speed_violations[agent_name] = {
                'desired_speed': current_speed,
                'limit': speed_limit,
                'violation': current_speed - speed_limit
            }
        else:
            actual_velocity = new_velocity
            speed_violations[agent_name] = {
                'desired_speed': current_speed,
                'limit': speed_limit,
                'violation': 0.0
            }

        # 5. 应用最大速度限制
        final_speed = np.linalg.norm(actual_velocity)
        if final_speed > self.max_speed:
            actual_velocity = actual_velocity * (self.max_speed / final_speed)

        # 6. 更新速度和位置
        self.agent_vel[agent_idx] = actual_velocity
        self.agent_pos[agent_idx] += self.agent_vel[agent_idx] * self.dt

        # 7. 边界处理
        self.agent_pos[agent_idx] = np.clip(self.agent_pos[agent_idx],
                                          -self.world_size, self.world_size)

    def calculate_coverage_complete(self):
        """计算完整覆盖率信息"""
        # 计算目标点是否被覆盖 (只考虑活跃UAV)
        covered_flags = []
        for target in self.target_pos:
            covered = False
            for i in self.active_agents:
                agent_pos = self.agent_pos[i]
                distance = np.linalg.norm(target - agent_pos)
                if distance <= self.coverage_radius:
                    covered = True
                    break
            covered_flags.append(covered)

        # 计算覆盖率
        covered_count = sum(covered_flags)
        total_targets = len(self.target_pos)
        coverage_rate = covered_count / total_targets if total_targets > 0 else 0

        # 构建通信邻接矩阵 (只考虑活跃UAV)
        active_agents = list(self.active_agents)
        num_active = len(active_agents)

        if num_active <= 1:
            fully_connected = True
            unconnected_count = 0
        else:
            # 构建活跃UAV之间的邻接矩阵
            adjacency_matrix = np.zeros((num_active, num_active), dtype=bool)
            for i in range(num_active):
                for j in range(i + 1, num_active):
                    agent_i = active_agents[i]
                    agent_j = active_agents[j]
                    distance = np.linalg.norm(self.agent_pos[agent_i] - self.agent_pos[agent_j])
                    if distance <= self.communication_range:
                        adjacency_matrix[i, j] = True
                        adjacency_matrix[j, i] = True

            # DFS 检查连通性
            visited = [False] * num_active

            def dfs(idx):
                visited[idx] = True
                for neighbor_idx, connected in enumerate(adjacency_matrix[idx]):
                    if connected and not visited[neighbor_idx]:
                        dfs(neighbor_idx)

            dfs(0)
            fully_connected = all(visited)
            unconnected_count = visited.count(False)

        # 计算优先目标点覆盖率
        priority_covered_flags = []
        for i, tpos in enumerate(self.target_pos):
            covered = False
            for agent_idx in self.active_agents:
                agent_pos = self.agent_pos[agent_idx]
                if np.linalg.norm(tpos - agent_pos) <= self.coverage_radius:
                    covered = True
                    break
            if i in self.priority_target_indices:
                priority_covered_flags.append(covered)

        priority_covered_count = sum(priority_covered_flags)
        total_priority_targets = len(self.priority_target_indices)
        priority_coverage_rate = priority_covered_count / total_priority_targets if total_priority_targets > 0 else 0

        # 更新最大覆盖率
        if fully_connected:
            self.max_coverage_rate = max(self.max_coverage_rate, coverage_rate)

        return coverage_rate, fully_connected, self.max_coverage_rate, unconnected_count, priority_coverage_rate

    # ========== 兼容性方法 ==========

    def get_gat_parameters(self):
        """获取GAT参数"""
        return self.gat_model.parameters()

    def save_gat_model(self, path):
        """保存GAT模型"""
        torch.save(self.gat_model.state_dict(), path)

    def load_gat_model(self, path):
        """加载GAT模型"""
        self.gat_model.load_state_dict(torch.load(path, map_location=self.device))

    def get_observation_space(self, agent):
        """获取观察空间"""
        return self.observation_spaces[agent]

    def get_action_space(self, agent):
        """获取动作空间"""
        return self.action_spaces[agent]

    def fail_uav(self, uav_idx):
        """使UAV失效"""
        if uav_idx in self.active_agents:
            self.active_agents.remove(uav_idx)
            if uav_idx < len(self.agent_vel):
                self.agent_vel[uav_idx] = np.zeros(2, dtype=np.float32)
            if uav_idx < len(self.prev_actions):
                self.prev_actions[uav_idx] = np.zeros(2, dtype=np.float32)
            return True
        return False

    def add_uav(self):
        """添加UAV"""
        inactive_uavs = [i for i in range(self.num_agents) if i not in self.active_agents]
        if inactive_uavs:
            new_uav = inactive_uavs[0]
            self.active_agents.append(new_uav)
            self.agent_pos[new_uav] = np.random.uniform(-self.world_size, self.world_size, 2)
            self.agent_vel[new_uav] = np.zeros(2)
            if new_uav < len(self.prev_actions):
                self.prev_actions[new_uav] = np.zeros(2, dtype=np.float32)
            return new_uav
        return None

    def close(self):
        """关闭环境"""
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None
            self.clock = None

    def render(self):
        """简化的渲染功能"""
        if self.render_mode is None:
            return

        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption('UAV Topology Environment')
            self.clock = pygame.time.Clock()

        self._draw()

        if self.render_mode == 'rgb_array':
            data = pygame.surfarray.array3d(self.screen)
            return np.transpose(data, (1, 0, 2))
        elif self.render_mode == 'human':
            pygame.display.flip()
            self.clock.tick(self.metadata['render_fps'])

    # def _draw(self):
    #     """简化的绘制函数"""
    #     self.screen.fill((255, 255, 255))

    #     def to_screen(pos):
    #         x, y = pos
    #         y = -y  # y 轴翻转
    #         sx = int((x / self.world_size) * (self.width / 2) + self.width / 2)
    #         sy = int((y / self.world_size) * (self.height / 2) + self.height / 2)
    #         return sx, sy

    #     # 绘制目标点
    #     for target in self.target_pos:
    #         screen_pos = to_screen(target)
    #         pygame.draw.circle(self.screen, (255, 0, 0), screen_pos, 5)

    #     # 绘制UAV
    #     for i in range(self.num_agents):
    #         screen_pos = to_screen(self.agent_pos[i])
    #         if i in self.active_agents:
    #             color = (0, 0, 255)  # 蓝色 - 活跃
    #         else:
    #             color = (128, 128, 128)  # 灰色 - 失效
    #         pygame.draw.circle(self.screen, color, screen_pos, 8)

    #     # 绘制通信连接
    #     for i in self.active_agents:
    #         for j in self.active_agents:
    #             if i >= j:
    #                 continue
    #             dist = np.linalg.norm(self.agent_pos[i] - self.agent_pos[j])
    #             if dist <= self.communication_range:
    #                 start_pos = to_screen(self.agent_pos[i])
    #                 end_pos = to_screen(self.agent_pos[j])
    #                 pygame.draw.line(self.screen, (0, 255, 0), start_pos, end_pos, 2)
    def _draw(self):
        """白色背景 + 网格 + 轨迹 + UAV 图标 + 连通线(黄) + 覆盖圈(实线, 使用 self.coverage_radius)"""
        import math
        from collections import deque
        import pygame
        import numpy as np

        # -------------------- 颜色 --------------------
        BG = (255, 255, 255)
        GRID = (230, 235, 240)
        TARGET_UNCOVERED = (255, 0, 0)
        TARGET_COVERED = (0, 200, 70)
        UAV_ACTIVE = (0, 102, 255)
        UAV_INACTIVE = (160, 160, 160)
        UAV_OUT_OF_COMM = (255, 110, 110)
        EDGE_COMM = (255, 215, 0, 230)  # 黄色半透明
        TEXT = (20, 20, 20)

        # -------------------- 工具函数 --------------------
        def to_screen(pos):
            x, y = pos
            y = -y
            sx = int((x / self.world_size) * (self.width / 2) + self.width / 2)
            sy = int((y / self.world_size) * (self.height / 2) + self.height / 2)
            return sx, sy

        def len_to_px(L):
            return int(L * (self.width / 2) / self.world_size)

        def draw_grid(step_px=48):
            for x in range(0, self.width, step_px):
                pygame.draw.line(self.screen, GRID, (x, 0), (x, self.height), 1)
            for y in range(0, self.height, step_px):
                pygame.draw.line(self.screen, GRID, (0, y), (self.width, y), 1)

        # UAV 图标
        def draw_uav(surface, pos_px, color=(0, 102, 255), size=10):
            x, y = pos_px
            arm_len = size * 1.4
            side = size * 1.0
            pygame.draw.line(surface, color, (x - arm_len, y), (x + arm_len, y), 2)
            pygame.draw.line(surface, color, (x, y - side), (x, y + side), 2)
            r = max(2, int(size * 0.35))
            for dx, dy in [(-arm_len, -side), (arm_len, -side), (arm_len, side), (-arm_len, side)]:
                cx, cy = int(x + 0.7*dx), int(y + 0.7*dy)
                pygame.draw.circle(surface, (120, 140, 160), (cx, cy), r, 1)
            pygame.draw.circle(surface, color, (x, y), int(size * 0.55), 2)
            pygame.draw.line(surface, color, (x, y), (x + int(size*1.8), y), 3)

        # 半透明连线
        def draw_edges_alpha(lines, rgba):
            if not lines:
                return
            layer = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            for (p1, p2, w) in lines:
                pygame.draw.line(layer, rgba, p1, p2, w)
            self.screen.blit(layer, (0, 0))

        # -------------------- 初始化一次性的资源 --------------------
        if not hasattr(self, "_viz_init"):
            pygame.font.init()
            self._font_small = pygame.font.SysFont("consolas", 14)
            self._font_big = pygame.font.SysFont("consolas", 18)
            self._trails = [deque(maxlen=240) for _ in range(self.num_agents)]
            self._viz_init = True

        # 更新轨迹
        for i in range(self.num_agents):
            if i < len(self._trails):
                self._trails[i].append(to_screen(self.agent_pos[i]))

        # -------------------- 开始绘制 --------------------
        self.screen.fill(BG)
        draw_grid(step_px=48)

        N = self.num_agents
        active = list(self.active_agents) if isinstance(self.active_agents, (set, list)) else list(self.active_agents)

        # 通信半径（标量）
        comm_R = float(self.communication_range)

        # 覆盖半径：使用 coverage_radius（支持标量或 (N,)）
        cov_val = getattr(self, "coverage_radius", None)
        cov_R = None
        if cov_val is not None:
            arr = np.asarray(cov_val, dtype=float).reshape(-1)
            if arr.size == 1:
                cov_R = np.full(N, float(arr[0]), dtype=float)
            else:
                assert arr.size == N, f"coverage_radius 长度应为 {N} 或标量"
                cov_R = arr

        # 目标点覆盖着色（逐无人机半径判定）
        covered_flags = [False] * len(self.target_pos) if cov_R is not None else None
        if cov_R is not None:
            for j, tgt in enumerate(self.target_pos):
                tgt2 = np.asarray(tgt, dtype=float)
                for i in active:
                    if np.linalg.norm(self.agent_pos[i] - tgt2) <= cov_R[i]:
                        covered_flags[j] = True
                        break

        for idx, target in enumerate(self.target_pos):
            pos_px = to_screen(target)
            color = TARGET_COVERED if (covered_flags is not None and covered_flags[idx]) else TARGET_UNCOVERED
            pygame.draw.circle(self.screen, color, pos_px, 6)

        # 连通线（黄色）
        comm_lines = []
        for a in range(len(active)):
            i = active[a]
            for b in range(a + 1, len(active)):
                j = active[b]
                d = float(np.linalg.norm(self.agent_pos[i] - self.agent_pos[j]))
                if d <= comm_R:
                    p1 = to_screen(self.agent_pos[i])
                    p2 = to_screen(self.agent_pos[j])
                    comm_lines.append((p1, p2, 2))
        draw_edges_alpha(comm_lines, EDGE_COMM)

        # UAV + 覆盖圈(实线) + 轨迹
        for i in range(N):
            pos_px = to_screen(self.agent_pos[i])
            is_active = i in self.active_agents

            # 轨迹
            if len(self._trails[i]) > 1:
                pygame.draw.lines(self.screen, (80, 160, 100), False, list(self._trails[i]), 2)

            # 颜色状态
            color = UAV_ACTIVE if is_active else UAV_INACTIVE
            if is_active:
                in_comm = any(
                    (i != j) and (np.linalg.norm(self.agent_pos[i] - self.agent_pos[j]) <= comm_R)
                    for j in active
                )
                if not in_comm:
                    color = UAV_OUT_OF_COMM

            # 覆盖/探索范围 = 实线（逐无人机半径，至少 1px）
            if cov_R is not None:
                cov_px_i = max(1, len_to_px(float(cov_R[i])))
                pygame.draw.circle(self.screen, (210, 80, 210), pos_px, cov_px_i, 2)

            # UAV 小图标
            draw_uav(self.screen, pos_px, color=color, size=10)

            # 编号
            label = self._font_small.render(f"{i}", True, TEXT)
            self.screen.blit(label, (pos_px[0] + 10, pos_px[1] + 8))

        # HUD
        step = getattr(self, "curr_step", getattr(self, "step", None))
        left_text = f"Agents {len(self.active_agents)}/{self.num_agents}"
        if covered_flags is not None:
            left_text += f"  Covered {int(sum(covered_flags))}/{len(self.target_pos)}"
        if step is not None:
            left_text = f"Step {int(step)} | " + left_text
        hud = self._font_big.render(left_text, True, TEXT)
        self.screen.blit(hud, (12, 10))



