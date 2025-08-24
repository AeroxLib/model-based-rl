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

    # === 新增：规划当老师的超参 ===
    use_bc: bool = True                 # 是否启用先验蒸馏/正则
    use_adv_filter: bool = True         # 仅当 A_mpc>0 时学习老师
    use_dyna_value: bool = True         # 启用一步 Dyna 值函数一致性

    lambda_bc_start: float = 2.0        # BC 初始权重
    lambda_bc_end: float = 0.3          # 退火终值
    bc_anneal_updates: int = 200        # 多少次 update 内线性退火到终值
    eta_model: float = 0.2              # Dyna 值损失系数
    value_clip_param: float = 0.2       # 已在 mappo.py 建议分离

    # —— 新增：门控 α 的正则/监督（都很弱）——
    gate_entropy_coef: float = 3e-4     # α 的熵正则系数（鼓励非 0/1）
    use_gate_supervision: bool = False  # 是否用 A_mpc/mask_keep 轻监督 α
    gate_sup_coef: float = 5e-2         # 监督强度（很小）



class Actor(nn.Module):
    """Actor网络 - 策略网络（带可学习门控 alpha）"""
    def __init__(self, obs_dim: int, action_dim: int, hidden_size: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)

        self.mean_head    = nn.Linear(hidden_size, action_dim)
        self.log_std_head = nn.Linear(hidden_size, action_dim)

        # 新增：门控头（输出 1 维，经过 sigmoid 得到 alpha）
        self.gate_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        mean = self.mean_head(x)
        log_std = self.log_std_head(x).clamp(-20, 2)
        # alpha ∈ (0,1)，为避免塌到 0/1，轻微夹取
        alpha = torch.sigmoid(self.gate_head(x)).clamp(0.05, 0.95)
        return mean, log_std, alpha

    def get_action(self, obs, deterministic=False):
        mean, log_std, alpha = self.forward(obs)
        std = torch.exp(log_std)
        if deterministic:
            action = mean
        else:
            dist = Normal(mean, std)
            action = dist.sample()
        return action, mean, log_std, alpha

    def evaluate_actions(self, obs, actions):
        """返回 log_probs, entropy, alpha（用于门控正则/监督）"""
        mean, log_std, alpha = self.forward(obs)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, entropy, alpha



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

        self.a_mpc = np.zeros((buffer_size, num_agents, action_dim), dtype=np.float32)
        self.A_mpc = np.zeros((buffer_size, num_agents), dtype=np.float32)      # 老师一步优势（可选）
        self.r_model = np.zeros((buffer_size, num_agents), dtype=np.float32)    # 模型一步奖励（可选）
        self.obs_model_next = np.zeros((buffer_size, num_agents, obs_dim), dtype=np.float32)  # 模型下一观测（可选）
        self.mask_keep = np.ones((buffer_size, num_agents), dtype=np.float32)   # Adv 过滤掩码

    
    def store(self, obs, action, reward, value, log_prob, done,
            a_mpc=None, A_mpc=None, r_model=None, obs_model_next=None, mask_keep=None):
        assert self.ptr < self.max_size
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done

        if a_mpc is not None:        self.a_mpc[self.ptr] = a_mpc
        if A_mpc is not None:        self.A_mpc[self.ptr] = A_mpc
        if r_model is not None:      self.r_model[self.ptr] = r_model
        if obs_model_next is not None: self.obs_model_next[self.ptr] = obs_model_next
        if mask_keep is not None:    self.mask_keep[self.ptr] = mask_keep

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

    # --- 兼容旧接口：直接转调 finish_path ---
    def compute_gae_and_returns(self, gamma, lam, last_values):
        """兼容 train.py 里的老调用名；等价于 finish_path。"""
        return self.finish_path(last_value=last_values, gamma=gamma, gae_lambda=lam)
    
    def get(self):
        """
        导出当前已收集的数据（即便未装满也可用），并在内部归一化 advantages。
        返回的各字段统一切片到 [0:size)。
        """
        size = int(self.ptr)
        assert size > 0, "RolloutBuffer is empty. Make sure you stored some steps before calling get()."

        # 只对有效片段做标准化，避免未写区域的 0 污染统计
        adv = self.advantages[:size]
        adv_mean = float(adv.mean())
        adv_std  = float(adv.std()) + 1e-8
        self.advantages[:size] = (adv - adv_mean) / adv_std

        # 便捷切片
        def S(x):
            return x[:size]

        data = {
            'observations':   S(self.observations),
            'actions':        S(self.actions),
            'rewards':        S(self.rewards),
            'values':         S(self.values),
            'log_probs':      S(self.log_probs),
            'advantages':     S(self.advantages),
            'returns':        S(self.returns),
            'dones':          S(self.dones),

            # 老师/模型信号（这些数组在 __init__ 里已预分配，不会是 None）
            'a_mpc':          S(self.a_mpc),
            'A_mpc':          S(self.A_mpc),
            'r_model':        S(self.r_model),
            'obs_model_next': S(self.obs_model_next),
            'mask_keep':      S(self.mask_keep),
        }

        # 取完就复位，开始下一段轨迹
        self.ptr = 0
        self.path_start_idx = 0
        return data

    def reset(self):
        """
        清空指针并（可选）清零缓存；供外部显式复位调用。
        """
        self.ptr = 0
        self.path_start_idx = 0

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

        self.update_steps = 0 # 计数器用于退火计数

    
    def get_action(self, observations, deterministic=False):
        obs_tensor = torch.FloatTensor(observations).to(self.device)
        with torch.no_grad():
            actions, means, log_stds, alphas = self.actor.get_action(obs_tensor, deterministic)
            values = self.critic(obs_tensor)
            log_probs, _, _ = self.actor.evaluate_actions(obs_tensor, actions)
        return (actions.cpu().numpy(),
                values.cpu().numpy().squeeze(-1),
                log_probs.cpu().numpy(),
                alphas.cpu().numpy().squeeze(-1))  # 新增：返回 alpha (B,) 或 (n_agents,)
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

        # 新增加teacher参数
        a_mpc = torch.FloatTensor(data['a_mpc']).to(self.device).view(-1, self.action_dim)
        A_mpc = torch.FloatTensor(data['A_mpc']).to(self.device).view(-1)
        mask_keep = torch.FloatTensor(data['mask_keep']).to(self.device).view(-1)
        r_model = torch.FloatTensor(data['r_model']).to(self.device).view(-1)
        obs_model_next = torch.FloatTensor(data['obs_model_next']).to(self.device).view(-1, self.obs_dim)
        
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

                # ------- 取出本批数据 -------
                batch_obs           = observations[batch_indices]
                batch_actions       = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages    = advantages[batch_indices]
                batch_returns       = returns[batch_indices]
                batch_old_values    = old_values[batch_indices]

                # 可选：老师与模型一步数据（没有也不报错）
                batch_a_mpc        = None
                batch_mask_keep    = None
                batch_r_model      = None
                batch_obs_model_nx = None

                if 'a_mpc' in locals():
                    batch_a_mpc = a_mpc[batch_indices]
                if 'mask_keep' in locals():
                    batch_mask_keep = mask_keep[batch_indices]
                elif 'A_mpc' in locals():
                    batch_mask_keep = (A_mpc[batch_indices] > 0).float()
                if 'r_model' in locals():
                    batch_r_model = r_model[batch_indices]
                if 'obs_model_next' in locals():
                    batch_obs_model_nx = obs_model_next[batch_indices]

                # 1) Actor: PPO 主损失 + 熵正则 + (可选) 老师蒸馏/先验正则 + 门控熵正则/监督
                new_log_probs, entropy, alpha_hat = self.actor.evaluate_actions(batch_obs, batch_actions)

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * batch_advantages
                ppo_actor_loss = -torch.min(surr1, surr2).mean()

                entropy_reg = - self.config.entropy_coef * entropy.mean()

                # —— 老师蒸馏（你已有）——
                bc_loss = torch.zeros((), device=self.device)
                if getattr(self.config, 'use_bc', False) and (batch_a_mpc is not None):
                    teacher_logp, _, _ = self.actor.evaluate_actions(batch_obs, batch_a_mpc)
                    bc_nll = -teacher_logp
                    if getattr(self.config, 'use_adv_filter', False):
                        if batch_mask_keep is None:
                            batch_mask_keep = torch.ones_like(bc_nll, device=self.device)
                    else:
                        batch_mask_keep = torch.ones_like(bc_nll, device=self.device)
                    lambda_bc = self._lambda_bc_now() if hasattr(self, '_lambda_bc_now') else float(getattr(self.config, 'lambda_bc_end', 0.0))
                    bc_loss = (batch_mask_keep * bc_nll).mean() * lambda_bc

                # —— 新增：门控熵正则（极弱，防止 α 长期粘一端）——
                gate_entropy = -(alpha_hat * torch.log(alpha_hat + 1e-8)
                                + (1 - alpha_hat) * torch.log(1 - alpha_hat + 1e-8))
                gate_entropy_loss = - getattr(self.config, 'gate_entropy_coef', 3e-4) * gate_entropy.mean()

                # —— 可选：用 A_mpc（或 mask_keep）对 α 做轻监督，让 α 在老师“更优”时更大 —— 
                gate_sup_loss = torch.zeros((), device=self.device)
                if getattr(self.config, 'use_gate_supervision', False) and (batch_mask_keep is not None):
                    target = batch_mask_keep.detach().clamp(0, 1).unsqueeze(-1)  # 1=学老师
                    gate_sup_loss = getattr(self.config, 'gate_sup_coef', 5e-2) * F.mse_loss(alpha_hat, target)

                actor_loss_total = ppo_actor_loss + entropy_reg + bc_loss + gate_entropy_loss + gate_sup_loss


                # =====================================================
                # 2) Critic: 价值损失（可选剪裁）+ (可选) Dyna-1 辅助值损失
                # =====================================================
                new_values = self.critic(batch_obs).squeeze()

                if self.config.use_value_norm:
                    value_pred_clipped = batch_old_values + torch.clamp(
                        new_values - batch_old_values, -self.config.clip_ratio, self.config.clip_ratio
                    )
                    value_losses         = (new_values - batch_returns).pow(2)
                    value_losses_clipped = (value_pred_clipped - batch_returns).pow(2)
                    value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = 0.5 * (new_values - batch_returns).pow(2).mean()

                # Dyna-1：用模型一步目标监督 V(s)
                if getattr(self.config, 'use_dyna_value', False) and (batch_r_model is not None) and (batch_obs_model_nx is not None):
                    with torch.no_grad():
                        target_model = batch_r_model + self.config.gamma * self.critic(batch_obs_model_nx).squeeze()
                    v_model_loss = F.mse_loss(new_values, target_model)
                    value_loss = value_loss + getattr(self.config, 'eta_model', 0.0) * v_model_loss

                # =====================================================
                # 3) 反向与优化（分路优化）
                # =====================================================
                # Actor
                self.actor_optimizer.zero_grad()
                actor_loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()

                # Critic（把系数乘在 Critic 路径上）
                self.critic_optimizer.zero_grad()
                (self.config.value_loss_coef * value_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()
        self.update_steps += 1

    # 在 MAPPO.__init__ 里已有 self.update_steps = 0

    def _lambda_bc_now(self):
        if not self.config.use_bc:
            return 0.0
        t = min(1.0, self.update_steps / max(1, self.config.bc_anneal_updates))
        return (1 - t) * self.config.lambda_bc_start + t * self.config.lambda_bc_end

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
