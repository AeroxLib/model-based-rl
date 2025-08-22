"""
工具模块 - 日志、保存/加载、随机种子、计时器等工具函数
"""

import os
import time
import random
import logging
import numpy as np
import torch
import json
import pickle
from typing import Dict, Any, Optional
from datetime import datetime
import yaml


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # 确保确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(checkpoint: Dict[str, Any], filepath: str):
    """保存检查点"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(checkpoint, filepath)


def load_checkpoint(filepath: str) -> Dict[str, Any]:
    """加载检查点"""
    return torch.load(filepath, map_location='cpu')


def save_json(data: Dict[str, Any], filepath: str):
    """保存JSON文件"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: str) -> Dict[str, Any]:
    """加载JSON文件"""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: str):
    """保存pickle文件"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: str) -> Any:
    """加载pickle文件"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            return yaml.safe_load(f)
        elif config_path.endswith('.json'):
            return json.load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_path}")


class Timer:
    """计时器类"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.elapsed = 0
    
    def start(self):
        """开始计时"""
        self.start_time = time.time()
        return self
    
    def stop(self):
        """停止计时"""
        if self.start_time is None:
            raise ValueError("计时器未启动")
        self.end_time = time.time()
        self.elapsed = self.end_time - self.start_time
        return self.elapsed
    
    def elapsed_time(self):
        """获取已经过的时间"""
        if self.start_time is None:
            return 0
        if self.end_time is None:
            return time.time() - self.start_time
        return self.elapsed
    
    def reset(self):
        """重置计时器"""
        self.start_time = None
        self.end_time = None
        self.elapsed = 0


class Logger:
    """日志记录器"""
    
    def __init__(self, name: str, log_dir: str = "./logs", level: int = logging.INFO):
        self.name = name
        self.log_dir = log_dir
        
        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)
        
        # 设置日志格式
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # 创建logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # 避免重复添加handler
        if not self.logger.handlers:
            # 文件handler（指定UTF-8编码）
            log_file = os.path.join(log_dir, f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
            
            # 控制台handler
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
        
        # 训练指标记录
        self.metrics_history = []
        self.episode_history = []
    
    def info(self, message: str):
        """记录信息"""
        self.logger.info(message)
    
    def warning(self, message: str):
        """记录警告"""
        self.logger.warning(message)
    
    def error(self, message: str):
        """记录错误"""
        self.logger.error(message)
    
    def debug(self, message: str):
        """记录调试信息"""
        self.logger.debug(message)
    
    def log_episode(self, episode: int, reward: float, info: Dict[str, Any]):
        """记录episode信息"""
        episode_data = {
            'episode': episode,
            'reward': reward,
            'timestamp': datetime.now().isoformat(),
            **info
        }
        
        self.episode_history.append(episode_data)
        
        # 计算平均指标
        if len(self.episode_history) >= 10:
            recent_rewards = [ep['reward'] for ep in self.episode_history[-10:]]
            avg_reward = np.mean(recent_rewards)
            
            coverage_rates = []
            connectivity_rates = []
            for ep in self.episode_history[-10:]:
                if 'coverage_rates' in ep:
                    coverage_rates.extend(ep['coverage_rates'])
                if 'connectivity_rates' in ep:
                    connectivity_rates.extend(ep['connectivity_rates'])
            
            avg_coverage = np.mean(coverage_rates) if coverage_rates else 0
            avg_connectivity = np.mean(connectivity_rates) if connectivity_rates else 0
            
            self.info(f"Episode {episode}: Reward={reward:.2f}, "
                     f"Avg10={avg_reward:.2f}, "
                     f"Coverage={avg_coverage:.3f}, "
                     f"Connectivity={avg_connectivity:.3f}")
        else:
            self.info(f"Episode {episode}: Reward={reward:.2f}")
    
    def log_evaluation(self, episode: int, eval_results: Dict[str, Any]):
        """记录评估结果"""
        eval_data = {
            'episode': episode,
            'timestamp': datetime.now().isoformat(),
            **eval_results
        }
        
        self.metrics_history.append(eval_data)
        
        self.info(f"Evaluation at episode {episode}: "
                 f"Mean Reward={eval_results.get('mean_reward', 'N/A'):.2f}, "
                 f"Mean Coverage={eval_results.get('mean_coverage', 'N/A'):.3f}, "
                 f"Mean Connectivity={eval_results.get('mean_connectivity', 'N/A'):.3f}")
    
    def save_history(self, filepath: Optional[str] = None):
        """保存历史记录"""
        if filepath is None:
            filepath = os.path.join(self.log_dir, f"{self.name}_history.json")
        
        history_data = {
            'episodes': self.episode_history,
            'evaluations': self.metrics_history
        }
        
        save_json(history_data, filepath)
        self.info(f"保存历史记录到: {filepath}")


class MovingAverage:
    """移动平均计算器"""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.values = []
    
    def update(self, value: float):
        """更新值"""
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values.pop(0)
    
    def get_average(self) -> float:
        """获取移动平均值"""
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)
    
    def reset(self):
        """重置"""
        self.values = []


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        """检查是否应该早停"""
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'max':
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        else:  # mode == 'min'
            if score < self.best_score - self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        
        if self.counter >= self.patience:
            self.early_stop = True
        
        return self.early_stop


def format_time(seconds: float) -> str:
    """格式化时间"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{int(minutes)}m {seconds:.1f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        seconds = seconds % 60
        return f"{int(hours)}h {int(minutes)}m {seconds:.1f}s"


def get_device(prefer_gpu: bool = True) -> torch.device:
    """获取计算设备"""
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"使用GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device("cpu")
        print("使用CPU")
    
    return device


def count_parameters(model: torch.nn.Module) -> int:
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_directories(*dirs):
    """创建目录"""
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
