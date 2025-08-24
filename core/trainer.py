"""
统一训练器 - 支持 mpc/rl/hybrid 三种模式的训练循环
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import time
import copy

from algo.mpc import MPCController, MPCConfig
from algo.mappo import MAPPO, MAPPOConfig
from configs.utils import Logger, Timer, save_checkpoint, load_checkpoint


@dataclass
class TrainingConfig:
    """训练配置"""
    mode: str = "hybrid"  # "mpc", "rl", "hybrid"
    total_episodes: int = 10000
    max_episode_steps: int = 200
    
    # 混合模式参数
    residual_scale: float = 0.3
    mpc_weight: float = 0.7
    
    # 评估参数
    eval_interval: int = 100
    eval_episodes: int = 10
    
    # 保存参数
    save_interval: int = 500
    save_dir: str = "./ckpts"
    
    # 日志参数
    log_interval: int = 10
    
    # 演示学习参数
    collect_demonstrations: bool = False
    demonstration_episodes: int = 1000
    use_demonstrations: bool = False


class UnifiedTrainer:
    """统一训练器 - 支持多种训练模式"""
    
    def __init__(self, env, config: TrainingConfig, device=None):
        self.env = env
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 初始化组件
        self.logger = Logger(config.mode)
        self.timer = Timer()
        
        # 根据模式初始化算法
        self._init_algorithms()
        
        # 训练状态
        self.episode_count = 0
        self.total_steps = 0
        self.best_performance = -float('inf')
        
        # 演示数据
        self.demonstrations = []
        
    def _init_algorithms(self):
        """根据训练模式初始化算法"""
        if self.config.mode in ["rl", "hybrid"]:
            # 初始化MAPPO
            mappo_config = MAPPOConfig()
            self.rl_agent = MAPPO(self.env, mappo_config, self.device)
        else:
            self.rl_agent = None
            
        if self.config.mode in ["mpc", "hybrid"]:
            # 初始化MPC
            mpc_config = MPCConfig()
            self.mpc_controller = MPCController(mpc_config, self.env.gat_model, self.device)
        else:
            self.mpc_controller = None
    
    def train(self):
        """主训练循环"""
        self.logger.info(f"开始训练 - 模式: {self.config.mode}")
        self.timer.start()
        
        if self.config.mode == "mpc":
            self._train_mpc_only()
        elif self.config.mode == "rl":
            self._train_rl_only()
        elif self.config.mode == "hybrid":
            self._train_hybrid()
        else:
            raise ValueError(f"未知的训练模式: {self.config.mode}")
        
        self.logger.info("训练完成")
        self.timer.stop()
        
    def _train_mpc_only(self):
        """纯MPC模式训练（实际上是评估）"""
        self.logger.info("开始MPC评估...")
        
        for episode in range(self.config.total_episodes):
            episode_reward, episode_info = self._run_mpc_episode()
            
            self.episode_count += 1
            
            # 记录日志
            if episode % self.config.log_interval == 0:
                self.logger.log_episode(episode, episode_reward, episode_info)
            
            # 评估
            if episode % self.config.eval_interval == 0:
                eval_results = self._evaluate_mpc()
                self.logger.log_evaluation(episode, eval_results)
    
    def _train_rl_only(self):
        """纯RL模式训练"""
        self.logger.info("开始RL训练...")
        
        for episode in range(self.config.total_episodes):
            episode_reward, episode_info = self._run_rl_episode()
            
            self.episode_count += 1
            
            # 更新网络
            if self.rl_agent.buffer.ptr == self.rl_agent.buffer.max_size:
                self.rl_agent.update()
            
            # 记录日志
            if episode % self.config.log_interval == 0:
                self.logger.log_episode(episode, episode_reward, episode_info)
            
            # 评估
            if episode % self.config.eval_interval == 0:
                eval_results = self._evaluate_rl()
                self.logger.log_evaluation(episode, eval_results)
                
                # 保存最佳模型
                if eval_results['mean_reward'] > self.best_performance:
                    self.best_performance = eval_results['mean_reward']
                    self._save_best_model()
            
            # 定期保存
            if episode % self.config.save_interval == 0:
                self._save_checkpoint(episode)
    
    def _train_hybrid(self):
        """混合模式训练"""
        self.logger.info("开始混合训练...")
        
        # 阶段1: 收集专家演示（可选）
        if self.config.collect_demonstrations:
            self._collect_expert_demonstrations()
        
        # 阶段2: 混合训练
        for episode in range(self.config.total_episodes):
            episode_reward, episode_info = self._run_hybrid_episode()
            
            self.episode_count += 1
            
            # 更新网络
            if self.rl_agent.buffer.ptr == self.rl_agent.buffer.max_size:
                self.rl_agent.update()
            
            # 记录日志
            if episode % self.config.log_interval == 0:
                self.logger.log_episode(episode, episode_reward, episode_info)
            
            # 评估
            if episode % self.config.eval_interval == 0:
                eval_results = self._evaluate_hybrid()
                self.logger.log_evaluation(episode, eval_results)
                
                # 保存最佳模型
                if eval_results['mean_reward'] > self.best_performance:
                    self.best_performance = eval_results['mean_reward']
                    self._save_best_model()
            
            # 定期保存
            if episode % self.config.save_interval == 0:
                self._save_checkpoint(episode)
    
    def _run_mpc_episode(self):
        """运行一个MPC episode"""
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_info = {'coverage_rates': [], 'connectivity_rates': []}
        
        for step in range(self.config.max_episode_steps):
            # 获取MPC动作
            state = self.env.get_state()
            mpc_actions = self.mpc_controller.plan(state)
            mpc_actions = mpc_actions.reshape(self.env.num_agents, 2)
            
            # 转换为环境格式
            actions = {f"agent_{i}": mpc_actions[i] for i in range(self.env.num_agents)}
            
            # 执行动作
            obs, rewards, dones, truncated, info = self.env.step(actions)
            
            episode_reward += sum(rewards.values())
            episode_info['coverage_rates'].append(info['coverage_rate'])
            episode_info['connectivity_rates'].append(float(info['connectivity']))
            
            if all(dones.values()):
                break
        
        return episode_reward, episode_info
    
    def _run_rl_episode(self):
        """运行一个RL episode"""
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_info = {'coverage_rates': [], 'connectivity_rates': []}
        
        # 转换观察格式
        obs_array = np.array([obs[agent] for agent in self.env.agents if agent in obs])
        
        for step in range(self.config.max_episode_steps):
            # 获取RL动作
            actions, values, log_probs = self.rl_agent.get_action(obs_array)
            
            # 转换为环境格式
            action_dict = {agent: actions[i] for i, agent in enumerate(self.env.agents)}
            
            # 执行动作
            next_obs, rewards, dones, truncated, info = self.env.step(action_dict)
            
            # 存储经验
            reward_array = np.array([rewards[agent] for agent in self.env.agents if agent in rewards])
            done_array = np.array([dones[agent] for agent in self.env.agents if agent in dones])
            
            self.rl_agent.buffer.store(obs_array, actions, reward_array, values, log_probs, done_array)
            
            episode_reward += sum(rewards.values())
            episode_info['coverage_rates'].append(info['coverage_rate'])
            episode_info['connectivity_rates'].append(float(info['connectivity']))
            
            # 更新观察
            obs_array = np.array([next_obs[agent] for agent in self.env.agents if agent in next_obs])
            
            if all(dones.values()):
                # 完成轨迹
                _, last_values, _ = self.rl_agent.get_action(obs_array)
                self.rl_agent.buffer.finish_path(last_values)
                break
        
        return episode_reward, episode_info
    
    def _run_hybrid_episode(self):
        """运行一个混合episode"""
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_info = {'coverage_rates': [], 'connectivity_rates': [], 'mpc_actions': [], 'rl_actions': []}
        
        # 转换观察格式
        obs_array = np.array([obs[agent] for agent in self.env.agents if agent in obs])
        
        for step in range(self.config.max_episode_steps):
            # 获取MPC基础动作
            state = self.env.get_state()
            mpc_actions = self.mpc_controller.plan(state)
            mpc_actions = mpc_actions.reshape(self.env.num_agents, 2)
            
            # 获取RL残差动作
            rl_actions, values, log_probs = self.rl_agent.get_action(obs_array)
            
            # 混合动作：MPC + 缩放的RL残差
            final_actions = mpc_actions + rl_actions * self.config.residual_scale
            final_actions = np.clip(final_actions, -1.0, 1.0)
            
            # 转换为环境格式
            action_dict = {agent: final_actions[i] for i, agent in enumerate(self.env.agents)}
            
            # 执行动作
            next_obs, rewards, dones, truncated, info = self.env.step(action_dict)
            
            # 存储经验（使用RL残差动作）
            reward_array = np.array([rewards[agent] for agent in self.env.agents if agent in rewards])
            done_array = np.array([dones[agent] for agent in self.env.agents if agent in dones])
            
            self.rl_agent.buffer.store(obs_array, rl_actions, reward_array, values, log_probs, done_array)
            
            episode_reward += sum(rewards.values())
            episode_info['coverage_rates'].append(info['coverage_rate'])
            episode_info['connectivity_rates'].append(float(info['connectivity']))
            episode_info['mpc_actions'].append(mpc_actions.copy())
            episode_info['rl_actions'].append(rl_actions.copy())
            
            # 更新观察
            obs_array = np.array([next_obs[agent] for agent in self.env.agents if agent in next_obs])
            
            if all(dones.values()):
                # 完成轨迹
                _, last_values, _ = self.rl_agent.get_action(obs_array)
                self.rl_agent.buffer.finish_path(last_values)
                break
        
        return episode_reward, episode_info

    def _collect_expert_demonstrations(self):
        """收集专家演示数据"""
        self.logger.info(f"收集专家演示数据 - {self.config.demonstration_episodes} episodes")

        for episode in range(self.config.demonstration_episodes):
            episode_reward, episode_info = self._run_mpc_episode()

            # 存储演示数据
            demonstration = {
                'episode': episode,
                'reward': episode_reward,
                'info': episode_info
            }
            self.demonstrations.append(demonstration)

            if episode % 100 == 0:
                self.logger.info(f"已收集 {episode+1}/{self.config.demonstration_episodes} 演示")

        self.logger.info(f"专家演示收集完成，共 {len(self.demonstrations)} episodes")

    def _evaluate_mpc(self):
        """评估MPC性能"""
        total_rewards = []
        coverage_rates = []
        connectivity_rates = []

        for _ in range(self.config.eval_episodes):
            episode_reward, episode_info = self._run_mpc_episode()
            total_rewards.append(episode_reward)
            coverage_rates.append(np.mean(episode_info['coverage_rates']))
            connectivity_rates.append(np.mean(episode_info['connectivity_rates']))

        return {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'mean_coverage': np.mean(coverage_rates),
            'mean_connectivity': np.mean(connectivity_rates)
        }

    def _evaluate_rl(self):
        """评估RL性能"""
        total_rewards = []
        coverage_rates = []
        connectivity_rates = []

        for _ in range(self.config.eval_episodes):
            episode_reward, episode_info = self._run_rl_episode()
            total_rewards.append(episode_reward)
            coverage_rates.append(np.mean(episode_info['coverage_rates']))
            connectivity_rates.append(np.mean(episode_info['connectivity_rates']))

        return {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'mean_coverage': np.mean(coverage_rates),
            'mean_connectivity': np.mean(connectivity_rates)
        }

    def _evaluate_hybrid(self):
        """评估混合模式性能"""
        total_rewards = []
        coverage_rates = []
        connectivity_rates = []

        for _ in range(self.config.eval_episodes):
            episode_reward, episode_info = self._run_hybrid_episode()
            total_rewards.append(episode_reward)
            coverage_rates.append(np.mean(episode_info['coverage_rates']))
            connectivity_rates.append(np.mean(episode_info['connectivity_rates']))

        return {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'mean_coverage': np.mean(coverage_rates),
            'mean_connectivity': np.mean(connectivity_rates)
        }

    def _save_checkpoint(self, episode):
        """保存检查点"""
        checkpoint = {
            'episode': episode,
            'config': self.config,
            'best_performance': self.best_performance,
            'demonstrations': self.demonstrations
        }

        if self.rl_agent:
            checkpoint['rl_agent'] = {
                'actor': self.rl_agent.actor.state_dict(),
                'critic': self.rl_agent.critic.state_dict(),
                'actor_optimizer': self.rl_agent.actor_optimizer.state_dict(),
                'critic_optimizer': self.rl_agent.critic_optimizer.state_dict()
            }

        save_path = f"{self.config.save_dir}/checkpoint_ep{episode}.pt"
        save_checkpoint(checkpoint, save_path)
        self.logger.info(f"保存检查点: {save_path}")

    def _save_best_model(self):
        """保存最佳模型"""
        if self.rl_agent:
            save_path = f"{self.config.save_dir}/best_model.pt"
            self.rl_agent.save(save_path)
            self.logger.info(f"保存最佳模型: {save_path}")

    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = load_checkpoint(checkpoint_path)

        self.episode_count = checkpoint['episode']
        self.best_performance = checkpoint['best_performance']
        self.demonstrations = checkpoint.get('demonstrations', [])

        if self.rl_agent and 'rl_agent' in checkpoint:
            rl_data = checkpoint['rl_agent']
            self.rl_agent.actor.load_state_dict(rl_data['actor'])
            self.rl_agent.critic.load_state_dict(rl_data['critic'])
            self.rl_agent.actor_optimizer.load_state_dict(rl_data['actor_optimizer'])
            self.rl_agent.critic_optimizer.load_state_dict(rl_data['critic_optimizer'])

        self.logger.info(f"加载检查点: {checkpoint_path}")

    def get_training_stats(self):
        """获取训练统计信息"""
        return {
            'episode_count': self.episode_count,
            'total_steps': self.total_steps,
            'best_performance': self.best_performance,
            'training_time': self.timer.elapsed_time(),
            'demonstrations_count': len(self.demonstrations)
        }
