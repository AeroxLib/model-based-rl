"""
评估模块 - 模型评估和指标统计
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
import os
from collections import defaultdict

from algo.mpc import MPCController
from algo.mappo import MAPPO
from configs.utils import Logger


@dataclass
class EvaluationConfig:
    """评估配置"""
    num_episodes: int = 100
    max_episode_steps: int = 200
    save_trajectories: bool = True
    save_plots: bool = True
    output_dir: str = "./results"
    
    # 指标配置
    compute_detailed_metrics: bool = True
    save_raw_data: bool = True


class MetricsCalculator:
    """指标计算器"""
    
    @staticmethod
    def compute_coverage_metrics(coverage_rates: List[float]) -> Dict:
        """计算覆盖率相关指标"""
        coverage_rates = np.array(coverage_rates)
        
        return {
            'mean_coverage': np.mean(coverage_rates),
            'std_coverage': np.std(coverage_rates),
            'min_coverage': np.min(coverage_rates),
            'max_coverage': np.max(coverage_rates),
            'final_coverage': coverage_rates[-1] if len(coverage_rates) > 0 else 0,
            'coverage_improvement': coverage_rates[-1] - coverage_rates[0] if len(coverage_rates) > 1 else 0,
            'coverage_stability': np.std(coverage_rates[-20:]) if len(coverage_rates) >= 20 else np.std(coverage_rates)
        }
    
    @staticmethod
    def compute_connectivity_metrics(connectivity_rates: List[float]) -> Dict:
        """计算连通性相关指标"""
        connectivity_rates = np.array(connectivity_rates)
        
        return {
            'mean_connectivity': np.mean(connectivity_rates),
            'connectivity_ratio': np.sum(connectivity_rates) / len(connectivity_rates),
            'max_disconnected_steps': MetricsCalculator._max_consecutive_false(connectivity_rates),
            'connectivity_switches': np.sum(np.diff(connectivity_rates.astype(int)) != 0),
            'final_connectivity': connectivity_rates[-1] if len(connectivity_rates) > 0 else 0
        }
    
    @staticmethod
    def compute_reward_metrics(rewards: List[float]) -> Dict:
        """计算奖励相关指标"""
        rewards = np.array(rewards)
        
        return {
            'total_reward': np.sum(rewards),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'reward_trend': np.polyfit(range(len(rewards)), rewards, 1)[0] if len(rewards) > 1 else 0
        }
    
    @staticmethod
    def compute_efficiency_metrics(episode_info: Dict) -> Dict:
        """计算效率相关指标"""
        coverage_rates = episode_info.get('coverage_rates', [])
        
        # 计算达到目标覆盖率的时间
        target_coverage = 0.8
        time_to_target = None
        for i, coverage in enumerate(coverage_rates):
            if coverage >= target_coverage:
                time_to_target = i
                break
        
        return {
            'time_to_80_coverage': time_to_target,
            'coverage_efficiency': np.mean(coverage_rates) / len(coverage_rates) if coverage_rates else 0,
            'episode_length': len(coverage_rates)
        }
    
    @staticmethod
    def _max_consecutive_false(arr):
        """计算最大连续False的长度"""
        max_count = 0
        current_count = 0
        
        for val in arr:
            if not val:
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0
        
        return max_count


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, env, config: EvaluationConfig = None):
        self.env = env
        self.config = config or EvaluationConfig()
        self.logger = Logger("evaluator")
        
        # 确保输出目录存在
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        # 指标计算器
        self.metrics_calc = MetricsCalculator()
    
    def evaluate_mpc(self, mpc_controller: MPCController) -> Dict:
        """评估MPC控制器"""
        self.logger.info("开始评估MPC控制器...")
        
        all_results = []
        all_trajectories = []
        
        for episode in range(self.config.num_episodes):
            episode_result, trajectory = self._run_mpc_episode(mpc_controller)
            all_results.append(episode_result)
            
            if self.config.save_trajectories:
                all_trajectories.append(trajectory)
            
            if (episode + 1) % 20 == 0:
                self.logger.info(f"MPC评估进度: {episode + 1}/{self.config.num_episodes}")
        
        # 计算汇总指标
        summary_metrics = self._compute_summary_metrics(all_results, "MPC")
        
        # 保存结果
        if self.config.save_raw_data:
            self._save_evaluation_results("mpc", summary_metrics, all_results, all_trajectories)
        
        return summary_metrics
    
    def evaluate_rl(self, rl_agent: MAPPO) -> Dict:
        """评估RL智能体"""
        self.logger.info("开始评估RL智能体...")
        
        all_results = []
        all_trajectories = []
        
        for episode in range(self.config.num_episodes):
            episode_result, trajectory = self._run_rl_episode(rl_agent)
            all_results.append(episode_result)
            
            if self.config.save_trajectories:
                all_trajectories.append(trajectory)
            
            if (episode + 1) % 20 == 0:
                self.logger.info(f"RL评估进度: {episode + 1}/{self.config.num_episodes}")
        
        # 计算汇总指标
        summary_metrics = self._compute_summary_metrics(all_results, "RL")
        
        # 保存结果
        if self.config.save_raw_data:
            self._save_evaluation_results("rl", summary_metrics, all_results, all_trajectories)
        
        return summary_metrics
    
    def evaluate_hybrid(self, mpc_controller: MPCController, rl_agent: MAPPO, 
                       residual_scale: float = 0.3) -> Dict:
        """评估混合控制器"""
        self.logger.info("开始评估混合控制器...")
        
        all_results = []
        all_trajectories = []
        
        for episode in range(self.config.num_episodes):
            episode_result, trajectory = self._run_hybrid_episode(mpc_controller, rl_agent, residual_scale)
            all_results.append(episode_result)
            
            if self.config.save_trajectories:
                all_trajectories.append(trajectory)
            
            if (episode + 1) % 20 == 0:
                self.logger.info(f"混合评估进度: {episode + 1}/{self.config.num_episodes}")
        
        # 计算汇总指标
        summary_metrics = self._compute_summary_metrics(all_results, "Hybrid")
        
        # 保存结果
        if self.config.save_raw_data:
            self._save_evaluation_results("hybrid", summary_metrics, all_results, all_trajectories)
        
        return summary_metrics
    
    def compare_methods(self, mpc_controller: MPCController, rl_agent: MAPPO, 
                       residual_scale: float = 0.3) -> Dict:
        """对比三种方法的性能"""
        self.logger.info("开始对比评估...")
        
        # 评估三种方法
        mpc_results = self.evaluate_mpc(mpc_controller)
        rl_results = self.evaluate_rl(rl_agent)
        hybrid_results = self.evaluate_hybrid(mpc_controller, rl_agent, residual_scale)
        
        # 生成对比报告
        comparison = {
            'MPC': mpc_results,
            'RL': rl_results,
            'Hybrid': hybrid_results
        }
        
        # 保存对比结果
        self._save_comparison_results(comparison)
        
        # 生成对比图表
        if self.config.save_plots:
            self._generate_comparison_plots(comparison)
        
        return comparison
    
    def _run_mpc_episode(self, mpc_controller: MPCController) -> Tuple[Dict, Dict]:
        """运行一个MPC episode"""
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_info = {
            'coverage_rates': [],
            'connectivity_rates': [],
            'rewards': [],
            'positions': [],
            'actions': []
        }
        
        for step in range(self.config.max_episode_steps):
            # 获取MPC动作
            state = self.env.get_state()
            mpc_actions = mpc_controller.plan(state)
            mpc_actions = mpc_actions.reshape(self.env.num_agents, 2)
            
            # 转换为环境格式
            actions = {f"agent_{i}": mpc_actions[i] for i in range(self.env.num_agents)}
            
            # 执行动作
            obs, rewards, dones, truncated, info = self.env.step(actions)
            
            step_reward = sum(rewards.values())
            episode_reward += step_reward
            
            # 记录信息
            episode_info['coverage_rates'].append(info['coverage_rate'])
            episode_info['connectivity_rates'].append(float(info['connectivity']))
            episode_info['rewards'].append(step_reward)
            episode_info['positions'].append(self.env.agent_pos.copy())
            episode_info['actions'].append(mpc_actions.copy())
            
            if all(dones.values()):
                break
        
        # 计算episode指标
        episode_metrics = self._compute_episode_metrics(episode_reward, episode_info)
        
        return episode_metrics, episode_info
    
    def _run_rl_episode(self, rl_agent: MAPPO) -> Tuple[Dict, Dict]:
        """运行一个RL episode"""
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_info = {
            'coverage_rates': [],
            'connectivity_rates': [],
            'rewards': [],
            'positions': [],
            'actions': []
        }
        
        # 转换观察格式
        obs_array = np.array([obs[f"agent_{i}"] for i in range(self.env.num_agents)])
        
        for step in range(self.config.max_episode_steps):
            # 获取RL动作（确定性）
            actions, _, _ = rl_agent.get_action(obs_array, deterministic=True)
            
            # 转换为环境格式
            action_dict = {f"agent_{i}": actions[i] for i in range(self.env.num_agents)}
            
            # 执行动作
            next_obs, rewards, dones, truncated, info = self.env.step(action_dict)
            
            step_reward = sum(rewards.values())
            episode_reward += step_reward
            
            # 记录信息
            episode_info['coverage_rates'].append(info['coverage_rate'])
            episode_info['connectivity_rates'].append(float(info['connectivity']))
            episode_info['rewards'].append(step_reward)
            episode_info['positions'].append(self.env.agent_pos.copy())
            episode_info['actions'].append(actions.copy())
            
            # 更新观察
            obs_array = np.array([next_obs[f"agent_{i}"] for i in range(self.env.num_agents)])
            
            if all(dones.values()):
                break
        
        # 计算episode指标
        episode_metrics = self._compute_episode_metrics(episode_reward, episode_info)

        return episode_metrics, episode_info

    def _run_hybrid_episode(self, mpc_controller: MPCController, rl_agent: MAPPO,
                           residual_scale: float) -> Tuple[Dict, Dict]:
        """运行一个混合episode"""
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_info = {
            'coverage_rates': [],
            'connectivity_rates': [],
            'rewards': [],
            'positions': [],
            'mpc_actions': [],
            'rl_actions': [],
            'final_actions': []
        }

        # 转换观察格式
        obs_array = np.array([obs[f"agent_{i}"] for i in range(self.env.num_agents)])

        for step in range(self.config.max_episode_steps):
            # 获取MPC基础动作
            state = self.env.get_state()
            mpc_actions = mpc_controller.plan(state)
            mpc_actions = mpc_actions.reshape(self.env.num_agents, 2)

            # 获取RL残差动作（确定性）
            rl_actions, _, _ = rl_agent.get_action(obs_array, deterministic=True)

            # 混合动作：MPC + 缩放的RL残差
            final_actions = mpc_actions + rl_actions * residual_scale
            final_actions = np.clip(final_actions, -1.0, 1.0)

            # 转换为环境格式
            action_dict = {f"agent_{i}": final_actions[i] for i in range(self.env.num_agents)}

            # 执行动作
            next_obs, rewards, dones, truncated, info = self.env.step(action_dict)

            step_reward = sum(rewards.values())
            episode_reward += step_reward

            # 记录信息
            episode_info['coverage_rates'].append(info['coverage_rate'])
            episode_info['connectivity_rates'].append(float(info['connectivity']))
            episode_info['rewards'].append(step_reward)
            episode_info['positions'].append(self.env.agent_pos.copy())
            episode_info['mpc_actions'].append(mpc_actions.copy())
            episode_info['rl_actions'].append(rl_actions.copy())
            episode_info['final_actions'].append(final_actions.copy())

            # 更新观察
            obs_array = np.array([next_obs[f"agent_{i}"] for i in range(self.env.num_agents)])

            if all(dones.values()):
                break

        # 计算episode指标
        episode_metrics = self._compute_episode_metrics(episode_reward, episode_info)

        return episode_metrics, episode_info

    def _compute_episode_metrics(self, episode_reward: float, episode_info: Dict) -> Dict:
        """计算单个episode的指标"""
        metrics = {}

        # 基础指标
        metrics['total_reward'] = episode_reward
        metrics['episode_length'] = len(episode_info['rewards'])

        # 覆盖率指标
        if 'coverage_rates' in episode_info:
            metrics.update(self.metrics_calc.compute_coverage_metrics(episode_info['coverage_rates']))

        # 连通性指标
        if 'connectivity_rates' in episode_info:
            metrics.update(self.metrics_calc.compute_connectivity_metrics(episode_info['connectivity_rates']))

        # 奖励指标
        if 'rewards' in episode_info:
            metrics.update(self.metrics_calc.compute_reward_metrics(episode_info['rewards']))

        # 效率指标
        if self.config.compute_detailed_metrics:
            metrics.update(self.metrics_calc.compute_efficiency_metrics(episode_info))

        return metrics

    def _compute_summary_metrics(self, all_results: List[Dict], method_name: str) -> Dict:
        """计算汇总指标"""
        summary = {'method': method_name}

        # 收集所有指标
        all_metrics = defaultdict(list)
        for result in all_results:
            for key, value in result.items():
                if isinstance(value, (int, float)) and not np.isnan(value):
                    all_metrics[key].append(value)

        # 计算统计量
        for metric_name, values in all_metrics.items():
            if values:
                summary[f'{metric_name}_mean'] = np.mean(values)
                summary[f'{metric_name}_std'] = np.std(values)
                summary[f'{metric_name}_min'] = np.min(values)
                summary[f'{metric_name}_max'] = np.max(values)
                summary[f'{metric_name}_median'] = np.median(values)

        return summary
