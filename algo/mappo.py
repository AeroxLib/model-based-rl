"""
MAPPO算法模块 - Multi-Agent PPO
包含Actor-Critic网络、经验缓冲区和更新逻辑
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import copy


@dataclass
class MAPPOConfig:
    """MAPPO算法配置"""
    # 网络参数
    hidden_size: int = 256
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    
    # PPO参数
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_loss_coef: float = 0.5
    max_grad_norm: float = 0.5
    
    # 训练参数
    ppo_epochs: int = 10
    mini_batch_size: int = 64
    buffer_size: int = 2048
    gamma: float = 0.99
    gae_lambda: float = 0.95
    
    # 其他参数
    use_gae: bool = True
    use_value_norm: bool = True


class Actor(nn.Module):
    """Actor网络 - 策略网络"""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_size: int = 256):
        super().__init__()
        
        self.fc1 = nn.Linear(obs_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        
        # 输出均值和标准差
        self.mean_head = nn.Linear(hidden_size, action_dim)
        self.log_std_head = nn.Linear(hidden_size, action_dim)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        
        # 最后一层使用较小的初始化
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
    
    def forward(self, obs):
        """前向传播"""
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        
        mean = self.mean_head(x)
        log_std = self.log_std_head(x)
        log_std = torch.clamp(log_std, -20, 2)  # 限制标准差范围
        
        return mean, log_std
    
    def get_action(self, obs, deterministic=False):
        """获取动作"""
        mean, log_std = self.forward(obs)
        std = torch.exp(log_std)
        
        if deterministic:
            action = mean
        else:
            dist = Normal(mean, std)
            action = dist.sample()
        
        return action, mean, log_std
    
    def evaluate_actions(self, obs, actions):
        """评估动作的对数概率和熵"""
        mean, log_std = self.forward(obs)
        std = torch.exp(log_std)
        
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_probs, entropy


class Critic(nn.Module):
    """Critic网络 - 价值网络"""
    
    def __init__(self, obs_dim: int, hidden_size: int = 256):
        super().__init__()
        
        self.fc1 = nn.Linear(obs_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.value_head = nn.Linear(hidden_size, 1)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        
        # 最后一层使用较小的初始化
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
    
    def forward(self, obs):
        """前向传播"""
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        value = self.value_head(x)
        
        return value


class RolloutBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, buffer_size: int, obs_dim: int, action_dim: int, num_agents: int):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        
        # 缓冲区
        self.observations = np.zeros((buffer_size, num_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, num_agents, action_dim), dtype=np.float32)
        self.rewards = np.zeros((buffer_size, num_agents), dtype=np.float32)
        self.values = np.zeros((buffer_size, num_agents), dtype=np.float32)
        self.log_probs = np.zeros((buffer_size, num_agents), dtype=np.float32)
        self.dones = np.zeros((buffer_size, num_agents), dtype=np.bool_)
        
        # GAE相关
        self.advantages = np.zeros((buffer_size, num_agents), dtype=np.float32)
        self.returns = np.zeros((buffer_size, num_agents), dtype=np.float32)
        
        self.ptr = 0
        self.path_start_idx = 0
        self.max_size = buffer_size
    
    def store(self, obs, action, reward, value, log_prob, done):
        """存储一步经验"""
        assert self.ptr < self.max_size
        
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        
        self.ptr += 1
    
    def finish_path(self, last_value, gamma=0.99, gae_lambda=0.95):
        """完成一条轨迹，计算GAE和returns"""
        path_slice = slice(self.path_start_idx, self.ptr)

        # 计算GAE
        rewards = self.rewards[path_slice]
        values = self.values[path_slice]
        dones = self.dones[path_slice]

        # 确保last_value的形状正确
        if last_value.ndim == 1:
            last_value = last_value.reshape(1, -1)
        elif last_value.ndim == 0:
            last_value = last_value.reshape(1, 1)

        # 确保last_value的智能体维度与values匹配
        if last_value.shape[1] != values.shape[1]:
            # 如果智能体数量不匹配，需要处理
            if last_value.shape[1] < values.shape[1]:
                # last_value智能体数量少，需要填充
                padding = np.zeros((last_value.shape[0], values.shape[1] - last_value.shape[1]))
                last_value = np.concatenate([last_value, padding], axis=1)
            else:
                # last_value智能体数量多，只取对应数量的值
                last_value = last_value[:, :values.shape[1]]

        # 添加最后一个值
        values_with_last = np.concatenate([values, last_value], axis=0)
        
        # 计算delta和GAE
        deltas = rewards + gamma * values_with_last[1:] * (1 - dones) - values_with_last[:-1]
        
        advantages = np.zeros_like(rewards)
        gae = 0
        for t in reversed(range(len(rewards))):
            gae = deltas[t] + gamma * gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        
        # 计算returns
        returns = advantages + values
        
        # 存储
        self.advantages[path_slice] = advantages
        self.returns[path_slice] = returns
        
        self.path_start_idx = self.ptr
    
    def get(self):
        """获取所有数据"""
        assert self.ptr == self.max_size
        
        # 标准化advantages
        adv_mean = np.mean(self.advantages)
        adv_std = np.std(self.advantages)
        self.advantages = (self.advantages - adv_mean) / (adv_std + 1e-8)
        
        data = {
            'observations': self.observations,
            'actions': self.actions,
            'rewards': self.rewards,
            'values': self.values,
            'log_probs': self.log_probs,
            'advantages': self.advantages,
            'returns': self.returns,
            'dones': self.dones
        }
        
        # 重置指针
        self.ptr = 0
        self.path_start_idx = 0
        
        return data


class MAPPO:
    """Multi-Agent PPO算法"""
    
    def __init__(self, env, config: MAPPOConfig = None, device=None):
        self.env = env
        self.config = config or MAPPOConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 获取环境信息
        self.num_agents = env.num_agents
        self.obs_dim = env.observation_spaces[env.agents[0]].shape[0]
        self.action_dim = env.action_spaces[env.agents[0]].shape[0]
        
        # 创建网络
        self.actor = Actor(self.obs_dim, self.action_dim, self.config.hidden_size).to(self.device)
        self.critic = Critic(self.obs_dim, self.config.hidden_size).to(self.device)
        
        # 优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.lr_critic)
        
        # 缓冲区
        self.buffer = RolloutBuffer(
            self.config.buffer_size, self.obs_dim, self.action_dim, self.num_agents
        )
        
        # 统计信息
        self.total_steps = 0
        self.episode_count = 0
    
    def get_action(self, observations, deterministic=False):
        """获取动作"""
        obs_tensor = torch.FloatTensor(observations).to(self.device)

        with torch.no_grad():
            actions, means, log_stds = self.actor.get_action(obs_tensor, deterministic)
            values = self.critic(obs_tensor)
            log_probs, _ = self.actor.evaluate_actions(obs_tensor, actions)

        return (actions.cpu().numpy(),
                values.cpu().numpy().squeeze(-1),
                log_probs.cpu().numpy())
    
    def update(self):
        """更新网络参数"""
        data = self.buffer.get()
        
        # 转换为tensor
        observations = torch.FloatTensor(data['observations']).to(self.device)
        actions = torch.FloatTensor(data['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(data['log_probs']).to(self.device)
        advantages = torch.FloatTensor(data['advantages']).to(self.device)
        returns = torch.FloatTensor(data['returns']).to(self.device)
        old_values = torch.FloatTensor(data['values']).to(self.device)
        
        # 展平数据
        observations = observations.view(-1, self.obs_dim)
        actions = actions.view(-1, self.action_dim)
        old_log_probs = old_log_probs.view(-1)
        advantages = advantages.view(-1)
        returns = returns.view(-1)
        old_values = old_values.view(-1)
        
        # PPO更新
        for _ in range(self.config.ppo_epochs):
            # 随机打乱数据
            indices = torch.randperm(len(observations))
            
            for start in range(0, len(observations), self.config.mini_batch_size):
                end = start + self.config.mini_batch_size
                batch_indices = indices[start:end]
                
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_old_values = old_values[batch_indices]
                
                # 计算新的log_probs和values
                new_log_probs, entropy = self.actor.evaluate_actions(batch_obs, batch_actions)
                new_values = self.critic(batch_obs).squeeze()
                
                # PPO损失
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失
                if self.config.use_value_norm:
                    value_pred_clipped = batch_old_values + torch.clamp(
                        new_values - batch_old_values, -self.config.clip_ratio, self.config.clip_ratio
                    )
                    value_losses = (new_values - batch_returns).pow(2)
                    value_losses_clipped = (value_pred_clipped - batch_returns).pow(2)
                    value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = 0.5 * (new_values - batch_returns).pow(2).mean()
                
                # 熵损失
                entropy_loss = -entropy.mean()
                
                # 总损失
                total_loss = (actor_loss + 
                             self.config.value_loss_coef * value_loss + 
                             self.config.entropy_coef * entropy_loss)
                
                # 更新actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward(retain_graph=True)
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()
                
                # 更新critic
                self.critic_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)
    
    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
