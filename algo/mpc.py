"""
MPC算法模块 - CEM/MPPI规划器 + 代价函数
从原始环境中提取的MPC控制器，独立化处理
"""

import numpy as np
import torch
import networkx as nx
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class MPCConfig:
    """MPC控制器配置"""
    horizon: int = 5
    dt: float = 0.1
    max_velocity: float = 3.0
    coverage_weight: float = 1.0
    connectivity_weight: float = 0.5
    collision_weight: float = 2.0
    formation_weight: float = 0.3
    use_uncertainty: bool = True
    
    # CEM优化参数
    num_samples: int = 100
    elite_ratio: float = 0.2
    num_iterations: int = 3


class MPCController:
    """
    模型预测控制器
    使用交叉熵方法(CEM)进行优化
    """
    
    def __init__(self, config: MPCConfig, world_model=None, device=None):
        self.config = config
        self.world_model = world_model  # GAT模型或其他世界模型
        self.device = device or torch.device("cpu")
        
        # 从配置中提取参数
        self.horizon = config.horizon
        self.dt = config.dt
        self.num_samples = config.num_samples
        self.elite_ratio = config.elite_ratio
        self.num_iterations = config.num_iterations
        
    def plan(self, state: Dict) -> np.ndarray:
        """
        MPC规划：使用CEM优化动作序列
        
        Args:
            state: 当前系统状态，包含positions, velocities, targets等
            
        Returns:
            规划的动作序列 [num_agents * 2]
        """
        positions = state['positions']
        velocities = state['velocities']
        targets = state['targets']
        active_agents = state['active_agents']
        communication_range = state.get('communication_range', 1.0)
        coverage_radius = state.get('coverage_radius', 0.5)
        
        num_agents = len(positions)
        action_dim = 2  # [vx, vy]
        
        # CEM优化
        mean = np.zeros((self.horizon, num_agents, action_dim))
        std = np.ones((self.horizon, num_agents, action_dim)) * 0.5
        
        for iteration in range(self.num_iterations):
            # 采样动作序列
            samples = []
            costs = []
            
            for _ in range(self.num_samples):
                # 生成随机动作序列
                action_sequence = np.random.normal(
                    mean, std, (self.horizon, num_agents, action_dim)
                )
                # 限制动作范围
                action_sequence = np.clip(action_sequence, -1.0, 1.0)
                
                # 评估动作序列
                cost = self._evaluate_action_sequence(
                    action_sequence, positions, velocities, targets, 
                    active_agents, communication_range, coverage_radius
                )
                
                samples.append(action_sequence)
                costs.append(cost)
            
            # 选择精英样本
            costs = np.array(costs)
            elite_indices = np.argsort(costs)[:int(self.num_samples * self.elite_ratio)]
            elite_samples = [samples[i] for i in elite_indices]
            
            # 更新分布
            elite_samples = np.array(elite_samples)
            mean = np.mean(elite_samples, axis=0)
            std = np.std(elite_samples, axis=0) + 1e-6  # 避免退化
        
        # 返回第一步的最优动作
        best_action = mean[0].flatten()
        return best_action
    
    def _evaluate_action_sequence(self, action_sequence, positions, velocities, 
                                targets, active_agents, comm_range, cov_radius):
        """评估动作序列的成本"""
        total_cost = 0.0
        current_pos = positions.copy()
        current_vel = velocities.copy()
        
        for t in range(self.horizon):
            actions = action_sequence[t]
            
            # 使用简化动力学模型预测下一状态
            next_pos, next_vel = self._predict_next_state(
                current_pos, current_vel, actions, active_agents
            )
            
            # 计算即时成本
            step_cost = self._compute_step_cost(
                next_pos, next_vel, targets, active_agents, comm_range, cov_radius
            )
            
            total_cost += step_cost * (0.9 ** t)  # 时间折扣
            
            # 更新状态
            current_pos = next_pos
            current_vel = next_vel
        
        return total_cost
    
    def _predict_next_state(self, positions, velocities, actions, active_agents):
        """使用简化动力学模型预测下一状态"""
        next_pos = positions.copy()
        next_vel = velocities.copy()
        
        for i, agent_idx in enumerate(active_agents):
            if agent_idx < len(actions):
                # 简化的动力学：直接速度控制
                action = actions[agent_idx]
                next_vel[agent_idx] = action * self.config.max_velocity
                next_pos[agent_idx] += next_vel[agent_idx] * self.dt
        
        return next_pos, next_vel
    
    def _compute_step_cost(self, positions, velocities, targets, active_agents, 
                          comm_range, cov_radius):
        """计算单步成本"""
        cost = 0.0
        
        # 1. 覆盖成本
        coverage_cost = self._compute_coverage_cost(positions, targets, active_agents, cov_radius)
        cost += coverage_cost * self.config.coverage_weight
        
        # 2. 连通性成本
        connectivity_cost = self._compute_connectivity_cost(positions, active_agents, comm_range)
        cost += connectivity_cost * self.config.connectivity_weight
        
        # 3. 碰撞成本
        collision_cost = self._compute_collision_cost(positions, active_agents)
        cost += collision_cost * self.config.collision_weight
        
        # 4. 编队成本
        formation_cost = self._compute_formation_cost(positions, active_agents)
        cost += formation_cost * self.config.formation_weight
        
        return cost


class MPCCostFunctions:
    """MPC成本函数集合"""
    
    @staticmethod
    def compute_coverage_cost(positions, targets, active_agents, cov_radius):
        """计算覆盖成本"""
        uncovered_targets = 0
        
        for target in targets:
            covered = False
            for agent_idx in active_agents:
                if agent_idx < len(positions):
                    dist = np.linalg.norm(positions[agent_idx] - target)
                    if dist <= cov_radius:
                        covered = True
                        break
            if not covered:
                uncovered_targets += 1
        
        return uncovered_targets / len(targets) if len(targets) > 0 else 0
    
    @staticmethod
    def compute_connectivity_cost(positions, active_agents, comm_range):
        """计算连通性成本"""
        if len(active_agents) <= 1:
            return 0
        
        # 构建连通图
        G = nx.Graph()
        for agent_idx in active_agents:
            G.add_node(agent_idx)
        
        for i, agent_i in enumerate(active_agents):
            for j, agent_j in enumerate(active_agents):
                if i >= j:
                    continue
                if agent_i < len(positions) and agent_j < len(positions):
                    dist = np.linalg.norm(positions[agent_i] - positions[agent_j])
                    if dist <= comm_range:
                        G.add_edge(agent_i, agent_j)
        
        # 连通性惩罚
        if not nx.is_connected(G):
            return 10.0  # 高惩罚
        else:
            return 0.0
    
    @staticmethod
    def compute_collision_cost(positions, active_agents):
        """计算碰撞成本"""
        collision_cost = 0.0
        min_distance = 0.1  # 最小安全距离
        
        for i, agent_i in enumerate(active_agents):
            for j, agent_j in enumerate(active_agents):
                if i >= j:
                    continue
                if agent_i < len(positions) and agent_j < len(positions):
                    dist = np.linalg.norm(positions[agent_i] - positions[agent_j])
                    if dist < min_distance:
                        collision_cost += (min_distance - dist) ** 2
        
        return collision_cost
    
    @staticmethod
    def compute_formation_cost(positions, active_agents):
        """计算编队成本"""
        if len(active_agents) <= 1:
            return 0
        
        # 计算质心
        centroid = np.mean([positions[i] for i in active_agents if i < len(positions)], axis=0)
        
        # 计算到质心的距离方差（鼓励紧凑编队）
        distances = []
        for agent_idx in active_agents:
            if agent_idx < len(positions):
                dist = np.linalg.norm(positions[agent_idx] - centroid)
                distances.append(dist)
        
        if len(distances) > 0:
            return np.var(distances)
        else:
            return 0


# 将成本函数方法绑定到MPC控制器（作为实例方法）
def _compute_coverage_cost(self, positions, targets, active_agents, cov_radius):
    return MPCCostFunctions.compute_coverage_cost(positions, targets, active_agents, cov_radius)

def _compute_connectivity_cost(self, positions, active_agents, comm_range):
    return MPCCostFunctions.compute_connectivity_cost(positions, active_agents, comm_range)

def _compute_collision_cost(self, positions, active_agents):
    return MPCCostFunctions.compute_collision_cost(positions, active_agents)

def _compute_formation_cost(self, positions, active_agents):
    return MPCCostFunctions.compute_formation_cost(positions, active_agents)

# 绑定方法到类
MPCController._compute_coverage_cost = _compute_coverage_cost
MPCController._compute_connectivity_cost = _compute_connectivity_cost
MPCController._compute_collision_cost = _compute_collision_cost
MPCController._compute_formation_cost = _compute_formation_cost


class SimpleMPCController(MPCController):
    """简化的MPC控制器 - 向后兼容"""
    pass
