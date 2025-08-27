"""
LLM与MBRL集成的最小化客户端
提供几个关键功能：
1. 成本函数权重优化
2. 初始策略生成
3. 合成数据生成
"""

import os
import json
import numpy as np
from typing import Dict, List, Any, Optional, Union
import requests
import time

class LLMMBRLClient:
    """最小化LLM客户端，用于MBRL集成"""
    
    def __init__(self, api_key=None, model="gpt-4", base_url=None, cache_dir="./llm_cache"):
        """初始化LLM客户端
        
        Args:
            api_key: API密钥，默认从环境变量获取
            model: 模型名称
            base_url: API基础URL
            cache_dir: 缓存目录，用于存储API调用结果
        """
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self.base_url = base_url or "https://api.openai.com/v1"
        
        # 创建缓存目录
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # 调用计数器（用于限流）
        self.call_count = 0
        self.last_call_time = 0
        
    def _call_api(self, messages, temperature=0.2, max_tokens=1000, response_format=None):
        """调用LLM API
        
        Args:
            messages: 消息列表
            temperature: 温度参数
            max_tokens: 最大令牌数
            response_format: 响应格式，如{"type": "json_object"}
            
        Returns:
            API响应内容
        """
        # 简单的限流
        current_time = time.time()
        if current_time - self.last_call_time < 1.0:  # 至少间隔1秒
            time.sleep(1.0 - (current_time - self.last_call_time))
        
        self.call_count += 1
        self.last_call_time = time.time()
        
        # 构建请求
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        if response_format:
            payload["response_format"] = response_format
        
        # 发送请求
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"API调用失败: {e}")
            return None
    
    def optimize_weights(self, state_summary: Dict, current_weights: Dict) -> Dict:
        """优化MPC成本函数权重
        
        Args:
            state_summary: 状态摘要，包含关键信息
            current_weights: 当前权重
            
        Returns:
            优化后的权重字典
        """
        # 构建提示
        messages = [
            {"role": "system", "content": """你是一个多智能体控制系统的权重优化专家。
根据当前状态，优化MPC成本函数的权重，以实现更好的覆盖率和连通性。
权重包括：coverage（覆盖）, connectivity（连通）, collision（碰撞）, formation（编队）。
请分析状态并返回JSON格式的优化权重。"""},
            {"role": "user", "content": f"""
当前状态摘要:
{json.dumps(state_summary, indent=2)}

当前权重:
{json.dumps(current_weights, indent=2)}

请优化这些权重以提高性能。返回JSON格式，仅包含权重值。
"""}
        ]
        
        # 调用API并解析结果
        try:
            result = self._call_api(
                messages, 
                temperature=0.2, 
                response_format={"type": "json_object"}
            )
            if result:
                return json.loads(result)
        except Exception as e:
            print(f"权重优化失败: {e}")
        
        # 失败时返回原始权重
        return current_weights
    
    def generate_initial_policy(self, scenario_description: str) -> Dict:
        """为特定场景生成初始策略参数
        
        Args:
            scenario_description: 场景描述
            
        Returns:
            初始策略参数字典，包含mpc_params和reward_params两部分
        """
        # 构建提示
        messages = [
            {"role": "system", "content": """你是一个多智能体控制系统专家，精通MPC和强化学习。
根据任务描述，生成最佳初始化参数。你的输出将直接用于初始化控制系统。

你需要生成两类参数:
1. MPC控制器参数 (mpc_params)
2. 强化学习奖励参数 (reward_params)

请确保返回的JSON格式正确，并且参数值在合理范围内。"""},
            {"role": "user", "content": f"""
任务描述: {scenario_description}

请生成JSON格式的参数，包括:

1. MPC控制器参数 (mpc_params):
   - coverage_weight: 覆盖权重 [0.1-10.0]
   - connectivity_weight: 连通权重 [0.1-10.0]
   - collision_weight: 碰撞权重 [0.1-10.0]
   - formation_weight: 编队权重 [0.1-10.0]
   - safety_distance: 安全距离 [0.05-1.0]
   - horizon: 规划步数 [3-10]
   - num_samples: 采样数 [50-300]
   - elite_ratio: 精英比例 [0.1-0.3]

2. 强化学习奖励参数 (reward_params):
   - coverage_reward_weight: 覆盖奖励权重 [1.0-20.0]
   - connectivity_reward_weight: 连通奖励权重 [1.0-20.0]
   - connectivity_penalty_weight: 连通惩罚权重 [1.0-20.0]
   - collision_penalty_weight: 碰撞惩罚权重 [1.0-20.0]
   - formation_reward_weight: 编队奖励权重 [0.1-10.0]

参数应该反映任务的优先级和约束条件。请根据任务描述调整各参数的相对重要性。
"""}
        ]
        
        # 调用API并解析结果
        try:
            result = self._call_api(
                messages, 
                temperature=0.2, 
                max_tokens=1500,
                response_format={"type": "json_object"}
            )
            if result:
                params = json.loads(result)
                print(f"✅ LLM生成参数成功")
                return params
        except Exception as e:
            print(f"❌ 策略初始化失败: {e}")
            # 如果JSON解析失败，尝试提取JSON部分
            if result:
                try:
                    import re
                    json_match = re.search(r'```json\n(.*?)\n```', result, re.DOTALL)
                    if json_match:
                        params = json.loads(json_match.group(1))
                        print(f"✅ 从Markdown中提取参数成功")
                        return params
                except Exception:
                    pass
        
        # 返回默认参数
        print("⚠️ 使用默认参数")
        return {
            "mpc_params": {
                "coverage_weight": 1.0,
                "connectivity_weight": 0.5,
                "collision_weight": 2.0,
                "formation_weight": 0.3,
                "safety_distance": 0.1,
                "horizon": 5
            },
            "reward_params": {
                "coverage_reward_weight": 10.0,
                "connectivity_reward_weight": 5.0,
                "connectivity_penalty_weight": 5.0,
                "collision_penalty_weight": 2.0,
                "formation_reward_weight": 1.0
            }
        }
    
    def generate_synthetic_transitions(
        self, 
        reference_states: List, 
        reference_actions: List,
        reference_next_states: List,
        num_samples: int = 10
    ) -> List:
        """生成合成的状态转移数据
        
        Args:
            reference_states: 参考状态列表
            reference_actions: 参考动作列表
            reference_next_states: 参考下一状态列表
            num_samples: 要生成的样本数量
            
        Returns:
            合成数据列表，每项包含state, action, next_state, reward
        """
        # 构建提示（简化版，实际使用时需要更详细的指导）
        messages = [
            {"role": "system", "content": """你是一个多智能体系统动力学专家。
根据提供的参考状态转移数据，生成新的合成数据。
每个数据点包含state（状态）, action（动作）, next_state（下一状态）, reward（奖励）。
请确保生成的数据符合物理规律和系统动力学。
返回JSON格式的数据列表。"""},
            {"role": "user", "content": f"""
参考状态转移数据（仅显示前3个样本）:
状态: {json.dumps(reference_states[:3], indent=2)}
动作: {json.dumps(reference_actions[:3], indent=2)}
下一状态: {json.dumps(reference_next_states[:3], indent=2)}

请生成{num_samples}个新的合成数据点，格式为:
[
  {{
    "state": [...],
    "action": [...],
    "next_state": [...],
    "reward": float
  }},
  ...
]
"""}
        ]
        
        # 调用API并解析结果
        try:
            result = self._call_api(
                messages, 
                temperature=0.5,
                max_tokens=2000,
                response_format={"type": "json_object"}
            )
            if result:
                data = json.loads(result)
                if "samples" in data:
                    return data["samples"]
                return data
        except Exception as e:
            print(f"合成数据生成失败: {e}")
        
        return []

# 简单使用示例
if __name__ == "__main__":
    client = LLMMBRLClient()
    
    # 测试权重优化
    weights = client.optimize_weights(
        {"coverage_rate": 0.7, "connectivity": True, "num_active": 5},
        {"coverage": 1.0, "connectivity": 0.5, "collision": 2.0, "formation": 0.3}
    )
    print("优化权重:", weights)
