"""
LLM与PHAM-RL框架的集成示例
提供最小化集成方法，不影响核心算法流程
"""

import os
import sys
import numpy as np
import torch
from typing import Dict, Any, Optional

# 导入LLM客户端
from llm.llm_mbrl import LLMMBRLClient

# 集成辅助函数
def integrate_llm_with_mpc(mpc_controller, api_key=None):
    """将LLM客户端集成到MPC控制器中
    
    Args:
        mpc_controller: MPC控制器实例
        api_key: API密钥，默认从环境变量获取
    """
    # 创建LLM客户端
    mpc_controller.llm_client = LLMMBRLClient(api_key=api_key)
    
    # 添加LLM权重更新方法
    def _update_weights_from_llm(self, state: Dict) -> None:
        """从LLM获取优化后的成本函数权重"""
        # 仅在特定条件下调用LLM（减少API调用）
        if not hasattr(self, "_last_llm_call_step") or state.get('step', 0) - self._last_llm_call_step >= 50:
            # 准备状态摘要
            state_summary = {
                "coverage_rate": state.get("coverage_rate", 0.0),
                "connectivity": state.get("connectivity", True),
                "num_active": len(state.get("active_agents", [])),
                "step": state.get("step", 0),
                "targets_count": len(state.get("targets", [])),
                "world_size": state.get("world_size", 1.0)
            }
            
            # 调用LLM API
            response = self.llm_client.optimize_weights(
                state_summary, 
                {
                    "coverage": float(self.config.coverage_weight),
                    "connectivity": float(self.config.connectivity_weight),
                    "collision": float(self.config.collision_weight),
                    "formation": float(self.config.formation_weight)
                }
            )
            
            # 更新权重（如果有效）
            if response and isinstance(response, dict):
                self._last_weights = (
                    float(response.get("coverage", self.config.coverage_weight)),
                    float(response.get("connectivity", self.config.connectivity_weight)),
                    float(response.get("collision", self.config.collision_weight)), 
                    float(response.get("formation", self.config.formation_weight))
                )
                print(f"[LLM] 更新MPC权重: {self._last_weights}")
                
            # 更新调用时间戳
            self._last_llm_call_step = state.get('step', 0)
    
    # 将方法绑定到MPC控制器
    import types
    mpc_controller._update_weights_from_llm = types.MethodType(_update_weights_from_llm, mpc_controller)
    
    # 修改原有的plan方法，在适当位置调用LLM权重更新
    original_plan = mpc_controller.plan
    
    def plan_with_llm(self, state: Dict):
        """增强的plan方法，集成LLM权重优化"""
        # 每10步调用一次LLM权重更新（可调整频率）
        if state.get('step', 0) % 10 == 0:
            try:
                self._update_weights_from_llm(state)
            except Exception as e:
                print(f"[LLM] 权重更新失败: {e}")
        
        # 调用原始plan方法
        return original_plan(state)
    
    # 替换plan方法
    mpc_controller.plan = types.MethodType(plan_with_llm, mpc_controller)
    
    return mpc_controller

def integrate_llm_with_world_model(world_model, api_key=None):
    """将LLM客户端集成到世界模型中
    
    Args:
        world_model: 学习世界模型实例
        api_key: API密钥，默认从环境变量获取
    """
    # 创建LLM客户端
    world_model.llm_client = LLMMBRLClient(api_key=api_key)
    
    # 添加数据增强方法
    def augment_training_data_with_llm(self, num_samples=10):
        """使用LLM生成合成训练数据增强世界模型"""
        # 数据不足时不调用
        if self.buffer.size < 20:
            return 0
        
        # 从缓冲区采样一些数据作为参考
        indices = np.random.choice(self.buffer.size, min(5, self.buffer.size), replace=False)
        reference_states = self.buffer.states[indices]
        reference_actions = self.buffer.actions[indices]
        reference_next_states = self.buffer.next_states[indices]
        
        # 调用LLM生成合成数据
        synthetic_data = self.llm_client.generate_synthetic_transitions(
            reference_states=reference_states.tolist(),
            reference_actions=reference_actions.tolist(),
            reference_next_states=reference_next_states.tolist(),
            num_samples=num_samples
        )
        
        # 验证并存储合成数据
        count = 0
        if synthetic_data and isinstance(synthetic_data, list):
            for item in synthetic_data:
                try:
                    if all(k in item for k in ["state", "action", "next_state", "reward"]):
                        state = np.array(item["state"], dtype=np.float32)
                        action = np.array(item["action"], dtype=np.float32)
                        next_state = np.array(item["next_state"], dtype=np.float32)
                        reward = float(item["reward"])
                        
                        # 简单验证数据合理性
                        if (np.all(np.isfinite(state)) and 
                            np.all(np.isfinite(action)) and 
                            np.all(np.isfinite(next_state)) and
                            np.isfinite(reward)):
                            
                            # 获取全局信息
                            global_info = item.get("global_info", np.zeros(16, dtype=np.float32))
                            
                            # 存储数据
                            self.buffer.store(state, action, next_state, reward, global_info)
                            count += 1
                except Exception as e:
                    print(f"[LLM] 合成数据验证失败: {e}")
        
        if count > 0:
            print(f"[LLM] 成功添加{count}个合成数据点")
        return count
    
    # 将方法绑定到世界模型
    import types
    world_model.augment_training_data_with_llm = types.MethodType(
        augment_training_data_with_llm, world_model
    )
    
    # 修改训练方法，定期添加合成数据
    original_train = world_model.train_model
    
    def train_model_with_llm(self):
        """增强的训练方法，集成LLM数据增强"""
        # 每50步尝试一次数据增强
        if hasattr(self, "train_step") and self.train_step % 50 == 0 and self.buffer.size >= 100:
            try:
                self.augment_training_data_with_llm(num_samples=5)
            except Exception as e:
                print(f"[LLM] 数据增强失败: {e}")
        
        # 调用原始训练方法
        return original_train()
    
    # 替换训练方法
    world_model.train_model = types.MethodType(train_model_with_llm, world_model)
    
    return world_model

def integrate_llm_with_mappo(mappo_agent, api_key=None):
    """将LLM客户端集成到MAPPO智能体中
    
    Args:
        mappo_agent: MAPPO智能体实例
        api_key: API密钥，默认从环境变量获取
    """
    # 创建LLM客户端
    mappo_agent.llm_client = LLMMBRLClient(api_key=api_key)
    
    # 添加策略初始化方法
    def initialize_policy_with_llm(self, scenario_description):
        """使用LLM为特定场景生成初始策略参数"""
        # 调用LLM生成初始策略参数
        response = self.llm_client.generate_initial_policy(scenario_description)
        
        if response and isinstance(response, dict):
            # 提取参数并初始化网络
            try:
                # 例如，初始化Actor网络的均值头偏置
                if "action_biases" in response:
                    biases = torch.tensor(response["action_biases"], device=self.device)
                    if len(biases) == self.action_dim:
                        with torch.no_grad():
                            self.actor.mean_head.bias.copy_(biases)
                        print(f"[LLM] 成功初始化策略偏置: {biases.cpu().numpy()}")
                        return True
            except Exception as e:
                print(f"[LLM] 初始化策略失败: {e}")
        
        return False
    
    # 将方法绑定到MAPPO智能体
    import types
    mappo_agent.initialize_policy_with_llm = types.MethodType(
        initialize_policy_with_llm, mappo_agent
    )
    
    return mappo_agent

# 示例：如何在训练脚本中使用
def example_integration():
    """示例：如何在训练脚本中集成LLM"""
    from algo.mpc import MPCController, MPCConfig
    from algo.mappo import MAPPO, MAPPOConfig
    from algo.world_model import LearnedWorldModel, WorldModelConfig
    
    # 创建组件
    mpc_config = MPCConfig()
    mpc_controller = MPCController(mpc_config)
    
    mappo_config = MAPPOConfig()
    mappo_agent = MAPPO(None, mappo_config)  # 实际使用时传入环境
    
    world_model_config = WorldModelConfig()
    world_model = LearnedWorldModel(world_model_config, num_agents=5)
    
    # 集成LLM
    api_key = os.environ.get("OPENAI_API_KEY")
    mpc_controller = integrate_llm_with_mpc(mpc_controller, api_key)
    world_model = integrate_llm_with_world_model(world_model, api_key)
    mappo_agent = integrate_llm_with_mappo(mappo_agent, api_key)
    
    # 初始化策略（可选）
    scenario = "6个UAV在1x1的空间中协调覆盖10个目标点，需要保持连通性并避免碰撞"
    mappo_agent.initialize_policy_with_llm(scenario)
    
    print("LLM集成完成！")
    
if __name__ == "__main__":
    example_integration()
