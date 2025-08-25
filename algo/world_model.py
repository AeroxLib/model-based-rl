"""
学习的世界模型 - 在现有MPC基础上添加
与原有的物理模型兼容，可以逐步替换
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import copy


@dataclass
class WorldModelConfig:
    """世界模型配置"""
    # 网络结构
    state_dim: int = 4  # pos(2) + vel(2) per agent
    action_dim: int = 2
    hidden_size: int = 256
    num_layers: int = 3
    
    # 训练参数
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 10000
    train_freq: int = 10  # 每10步训练一次
    
    # 不确定性估计
    use_ensemble: bool = True
    ensemble_size: int = 5
    
    # 与物理模型融合
    blend_ratio: float = 0.5  # 0=纯学习模型, 1=纯物理模型
    adaptive_blending: bool = True
    min_data_size: int = 1000  # 最少数据量才启用学习模型
    
    # 训练策略
    warmup_episodes: int = 50  # 前50个episode纯收集数据
    max_model_updates_per_step: int = 5  # 每步最多更新模型5次
    
    # 性能优化
    use_fast_mode: bool = False  # 启用快速模式
    skip_uncertain_predictions: bool = False  # 跳过高不确定性预测


class WorldModelDataBuffer:
    """世界模型训练数据缓冲区"""
    
    def __init__(self, capacity: int, state_dim: int, action_dim: int, num_agents: int):
        self.capacity = capacity
        self.size = 0
        self.ptr = 0
        
        # 存储 (s, a, s', r) 四元组
        self.states = np.zeros((capacity, num_agents, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents, action_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, num_agents, state_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        
        # 辅助信息
        self.global_info = np.zeros((capacity, 16), dtype=np.float32)  # 全局状态信息
        
    def store(self, state, action, next_state, reward, global_info=None):
        """存储一个转移"""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.next_states[self.ptr] = next_state
        self.rewards[self.ptr] = reward
        
        if global_info is not None:
            self.global_info[self.ptr] = global_info
            
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size):
        """采样一批数据"""
        indices = np.random.choice(self.size, batch_size, replace=False)
        return {
            'states': torch.FloatTensor(self.states[indices]),
            'actions': torch.FloatTensor(self.actions[indices]),
            'next_states': torch.FloatTensor(self.next_states[indices]),
            'rewards': torch.FloatTensor(self.rewards[indices]),
            'global_info': torch.FloatTensor(self.global_info[indices])
        }


class EnsembleWorldModel(nn.Module):
    """集成世界模型 - 用多个模型估计不确定性"""
    
    def __init__(self, config: WorldModelConfig, num_agents: int):
        super().__init__()
        self.config = config
        self.num_agents = num_agents
        self.ensemble_size = config.ensemble_size
        
        # 单个模型的输入输出维度
        input_dim = config.state_dim + config.action_dim + 16  # state + action + global_info
        output_dim = config.state_dim + 1  # next_state + reward
        
        # 创建集成模型
        self.models = nn.ModuleList()
        for _ in range(self.ensemble_size):
            model = self._create_single_model(input_dim, output_dim, config.hidden_size)
            self.models.append(model)
    
    def _create_single_model(self, input_dim, output_dim, hidden_size):
        """创建单个前向模型（更轻量化）"""
        return nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim)  # 简化为2层网络
        )
    
    def forward(self, states, actions, global_info, return_uncertainty=False):
        """
        前向预测
        states: (B, N, state_dim)
        actions: (B, N, action_dim)  
        global_info: (B, global_dim)
        """
        B, N = states.shape[:2]
        
        # 准备输入: 为每个agent复制global_info
        global_expanded = global_info.unsqueeze(1).expand(B, N, -1)  # (B, N, global_dim)
        model_input = torch.cat([states, actions, global_expanded], dim=-1)  # (B, N, input_dim)
        
        # 集成预测 - 向量化计算
        predictions = []
        for model in self.models:
            # 批量处理所有agents：将(B,N,input_dim) reshape为 (B*N, input_dim)
            batch_input = model_input.view(-1, model_input.size(-1))  # (B*N, input_dim)
            batch_pred = model(batch_input)  # (B*N, output_dim)
            pred_full = batch_pred.view(B, N, -1)  # (B, N, output_dim)
            predictions.append(pred_full)
        
        predictions = torch.stack(predictions, dim=0)  # (ensemble_size, B, N, output_dim)
        
        # 计算均值和不确定性
        mean_pred = predictions.mean(dim=0)  # (B, N, output_dim)
        
        if return_uncertainty:
            uncertainty = predictions.var(dim=0)  # (B, N, output_dim)
            return mean_pred, uncertainty
        else:
            return mean_pred
    
    def compute_loss(self, states, actions, next_states, rewards, global_info):
        """计算训练损失"""
        B, N = states.shape[:2]
        
        # 准备目标
        targets = torch.cat([
            next_states - states,  # 预测状态差异而非绝对状态
            rewards.unsqueeze(-1)
        ], dim=-1)  # (B, N, state_dim + 1)
        
        # 准备输入（只计算一次）
        global_expanded = global_info.unsqueeze(1).expand(B, N, -1)
        model_input = torch.cat([states, actions, global_expanded], dim=-1)
        
        total_loss = 0
        for model in self.models:
            # 向量化预测所有agents
            batch_input = model_input.view(-1, model_input.size(-1))  # (B*N, input_dim)
            batch_pred = model(batch_input)  # (B*N, output_dim)
            pred_full = batch_pred.view(B, N, -1)  # (B, N, output_dim)
            
            # 向量化损失计算
            loss = F.mse_loss(pred_full, targets)
            total_loss += loss
        
        return total_loss / self.ensemble_size


class LearnedWorldModel:
    """学习的世界模型管理器 - 与现有MPC集成"""
    
    def __init__(self, config: WorldModelConfig, num_agents: int, device=None):
        self.config = config
        self.num_agents = num_agents
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 神经网络模型
        self.model = EnsembleWorldModel(config, num_agents).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        
        # 数据缓冲区
        self.buffer = WorldModelDataBuffer(
            config.buffer_size, config.state_dim, config.action_dim, num_agents
        )
        
        # 训练统计
        self.train_step = 0
        self.model_error_history = []
        
        # 与物理模型的融合权重
        self.blend_ratio = config.blend_ratio
        
    def store_transition(self, state, action, next_state, reward, global_info=None):
        """存储环境交互数据用于模型学习"""
        # 转换为模型需要的格式
        positions = state['positions']  # (N, 2)
        velocities = state['velocities']  # (N, 2)
        state_vec = np.concatenate([positions, velocities], axis=1)  # (N, 4)
        
        next_positions = next_state['positions']
        next_velocities = next_state['velocities'] 
        next_state_vec = np.concatenate([next_positions, next_velocities], axis=1)
        
        # 简单的全局信息（可扩展）
        if global_info is None:
            global_info = np.array([
                len(state['active_agents']) / self.num_agents,  # 活跃比例
                state.get('communication_range', 1.0),
                state.get('coverage_radius', 0.5),
                state.get('step', 0) / 200.0,  # 标准化时间步
                *np.zeros(12)  # 预留扩展
            ], dtype=np.float32)
        
        self.buffer.store(state_vec, action, next_state_vec, reward, global_info)
    
    def train_model(self):
        """训练世界模型"""
        # 检查是否有足够数据进行训练
        if self.buffer.size < self.config.batch_size:
            return None
        
        # 在warmup阶段不训练，只收集数据    
        if self.buffer.size < max(self.config.batch_size * 2, 100):
            return None
            
        # 快速模式：减少训练频率
        if self.config.use_fast_mode and self.train_step % 2 == 1:
            return None
            
        self.train_step += 1
        
        # 采样训练数据
        batch = self.buffer.sample(self.config.batch_size)
        for key in batch:
            batch[key] = batch[key].to(self.device)
        
        # 训练
        self.optimizer.zero_grad()
        loss = self.model.compute_loss(
            batch['states'], batch['actions'], 
            batch['next_states'], batch['rewards'], 
            batch['global_info']
        )
        loss.backward()
        self.optimizer.step()
        
        # 记录误差
        self.model_error_history.append(float(loss))
        
        return float(loss)
    
    def predict_next_state(self, state, action, global_info=None, return_uncertainty=False):
        """
        预测下一状态 - 与原有MPC接口兼容
        
        Args:
            state: {'positions': (N,2), 'velocities': (N,2), ...}
            action: (N, 2) 或 (N*2,)
            
        Returns:
            next_positions, next_velocities (兼容原MPC接口)
        """
        # 快速模式：数据不足时直接使用物理模型
        if self.config.use_fast_mode and self.buffer.size < self.config.min_data_size:
            # 返回空结果，让MPC回退到物理模型
            if return_uncertainty:
                return None, None, None
            return None, None
        
        # 转换输入格式
        positions = np.asarray(state['positions'], dtype=np.float32)
        velocities = np.asarray(state['velocities'], dtype=np.float32)
        state_vec = np.concatenate([positions, velocities], axis=1)  # (N, 4)
        
        action = np.asarray(action, dtype=np.float32)
        if action.ndim == 1:
            action = action.reshape(-1, 2)  # (N, 2)
        
        # 准备全局信息
        if global_info is None:
            global_info = np.array([
                len(state.get('active_agents', [])) / self.num_agents,
                state.get('communication_range', 1.0),
                state.get('coverage_radius', 0.5),
                state.get('step', 0) / 200.0,
                *np.zeros(12)
            ], dtype=np.float32)
        
        # 转换为tensor
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(self.device)  # (1, N, 4)
        action_tensor = torch.FloatTensor(action).unsqueeze(0).to(self.device)    # (1, N, 2)
        global_tensor = torch.FloatTensor(global_info).unsqueeze(0).to(self.device)  # (1, 16)
        
        # 模型预测
        with torch.no_grad():
            if return_uncertainty or self.config.skip_uncertain_predictions:
                pred, uncertainty = self.model(state_tensor, action_tensor, global_tensor, return_uncertainty=True)
                
                # 跳过高不确定性预测
                if self.config.skip_uncertain_predictions:
                    unc_mean = float(uncertainty.mean().item())
                    if unc_mean > 0.5:  # 阈值可调
                        # 不确定性太高，返回None让MPC回退到物理模型
                        if return_uncertainty:
                            return None, None, uncertainty.squeeze(0).cpu().numpy()
                        return None, None
            else:
                pred = self.model(state_tensor, action_tensor, global_tensor, return_uncertainty=False)
                uncertainty = None
        
        # 解析预测结果
        pred = pred.squeeze(0).cpu().numpy()  # (N, 5): [d_pos(2), d_vel(2), reward(1)]
        
        # 状态更新：当前状态 + 预测变化
        next_state_vec = state_vec + pred[:, :-1]  # 忽略reward部分
        next_positions = next_state_vec[:, :2]
        next_velocities = next_state_vec[:, 2:]
        
        if return_uncertainty:
            unc = uncertainty.squeeze(0).cpu().numpy()  # (N, 5)
            return next_positions, next_velocities, unc
        else:
            return next_positions, next_velocities
    
    def get_prediction_confidence(self, state, action, global_info=None):
        """获取模型预测的置信度"""
        _, _, uncertainty = self.predict_next_state(state, action, global_info, return_uncertainty=True)
        # 返回不确定性的倒数作为置信度
        confidence = 1.0 / (1.0 + uncertainty.mean())
        return float(confidence)
    
    def should_use_learned_model(self, state, action=None):
        """决定是否使用学习模型（vs物理模型）"""
        if not self.config.adaptive_blending:
            return self.blend_ratio
        
        # 基于训练数据量和模型误差自适应
        if self.buffer.size < self.config.min_data_size:  # 数据不足，主要用物理模型
            return 0.1
        
        # 基于最近的模型误差
        if len(self.model_error_history) > 0:
            recent_error = np.mean(self.model_error_history[-10:])
            if recent_error < 0.01:  # 误差很小，更多使用学习模型
                return 0.8
            elif recent_error < 0.1:
                return 0.5
            else:  # 误差较大，主要用物理模型
                return 0.2
        
        return self.blend_ratio
