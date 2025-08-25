"""
集成LLM的PHAM-RL训练脚本
在原有train.py基础上做最小修改
"""

import sys
import os
import argparse
import time
import numpy as np
import torch

# 导入原有训练模块
from train import run_visual_training
from env import UAVTopologyEnv
from algo.mpc import MPCController, MPCConfig
from algo.mappo import MAPPO, MAPPOConfig
from algo.world_model import LearnedWorldModel, WorldModelConfig
from configs.utils import load_config, set_seed, get_device, Logger

# 导入LLM集成模块
from llm_integration import (
    integrate_llm_with_mpc,
    integrate_llm_with_world_model,
    integrate_llm_with_mappo
)

def run_llm_enhanced_training(mode='hybrid', episodes=10, render_speed=0.1, use_llm=True):
    """
    运行集成LLM的可视化训练
    
    Args:
        mode: 训练模式，'mpc', 'rl', 或 'hybrid'
        episodes: 训练episodes数量
        render_speed: 渲染速度（秒/步）
        use_llm: 是否使用LLM增强
    """
    print(f"🎬 启动LLM增强的可视化训练 - 模式: {mode}")
    print("=" * 56)
    
    # 1) 加载配置与设备
    config = load_config('configs/config.yaml')
    set_seed(42)
    device = get_device(True)
    
    # 2) 环境 / 算法
    env = create_visual_env(config)
    
    # 3) 世界模型（新增 - Model-Based RL 的核心）
    world_model = None
    if mode in ['mpc', 'hybrid']:
        # 从配置文件读取世界模型参数
        wm_config_dict = config.get('world_model', {})
        world_model_config = WorldModelConfig(**wm_config_dict)
        world_model = LearnedWorldModel(world_model_config, env.num_agents, device)
        print(f"✅ 学习世界模型创建成功 (集成大小: {world_model_config.ensemble_size})")
        print(f"   融合策略: 初始比例={world_model_config.blend_ratio:.1f}, 自适应={world_model_config.adaptive_blending}")
        
        # 集成LLM（如果启用）
        if use_llm:
            world_model = integrate_llm_with_world_model(world_model)
            print("🧠 LLM已集成到世界模型（数据增强）")
    
    # RL（MAPPO）与 MPC
    if mode in ['rl', 'hybrid']:
        mappo_config = MAPPOConfig(**config['mappo'])
        rl_agent = MAPPO(env, mappo_config, device)
        print("✅ MAPPO 智能体创建成功")
        
        # 集成LLM（如果启用）
        if use_llm:
            rl_agent = integrate_llm_with_mappo(rl_agent)
            # 初始化策略（可选）
            scenario = f"{env.num_agents}个UAV在{env.world_size}x{env.world_size}的空间中协调覆盖{env.num_targets}个目标点"
            rl_agent.initialize_policy_with_llm(scenario)
            print("🧠 LLM已集成到MAPPO（策略初始化）")
    else:
        rl_agent = None
    
    if mode in ['mpc', 'hybrid']:
        mpc_config = MPCConfig(**config['mpc'])
        # 关键修改：将学习的世界模型传递给MPC
        mpc_controller = MPCController(mpc_config, world_model, device)
        print("✅ MPC 控制器创建成功（集成学习模型）")
        
        # 集成LLM（如果启用）
        if use_llm:
            mpc_controller = integrate_llm_with_mpc(mpc_controller)
            print("🧠 LLM已集成到MPC（权重优化）")
    else:
        mpc_controller = None
    
    # 4) GAT → α 的 Fusion Head（用 reset 后的 gat_features 推断维度）
    fusion_head = None
    try:
        _state0 = env.get_state()
        _gat0 = _state0.get('gat_features', None)
        if _gat0 is not None:
            _gat0_t = torch.as_tensor(_gat0, dtype=torch.float32, device=device)
            in_dim = int(_gat0_t.shape[-1])  # 兼容 (N,F) / (F,)
            from train import FusionAlphaHead  # 导入原有的FusionAlphaHead
            fusion_head = FusionAlphaHead(in_dim=in_dim, hidden=32).to(device)
            fusion_head.train()
            print(f"✅ FusionAlphaHead 初始化完成: in_dim={in_dim}")
        else:
            print("⚠️ 未发现 gat_features，FusionAlphaHead 将回退为全零 α（仅 MPC）")
    except Exception as _e:
        print(f"⚠️ FusionAlphaHead 初始化失败，将使用回退 α。错误: {_e}")
    
    # 5) Optimizers（α 与 weight_head）
    alpha_opt = torch.optim.Adam(fusion_head.parameters(), lr=1e-3) if fusion_head is not None else None
    
    # weight_head（若 MPC 内存在）
    if (mpc_controller is not None) and hasattr(mpc_controller, "weight_head") and (mpc_controller.weight_head is not None):
        # 取到 weight_head 的设备
        try:
            w_device = next(mpc_controller.weight_head.parameters()).device
        except Exception:
            w_device = device
        w_opt = torch.optim.Adam(mpc_controller.weight_head.parameters(), lr=1e-3)
    else:
        w_opt = None
        w_device = device
    
    # 6) 日志器
    logger = Logger(f"llm_{mode}")
    print(f"\n🎯 将运行 {episodes} 个 episodes")
    print(f"⏱️ 渲染速度: {render_speed:.2f} 秒/步")
    input("\n按 Enter 开始可视化训练...")
    
    # 导入原有训练函数中的辅助函数
    from train import predict_alpha_from_gat, _pack_obs_array
    
    # ============== Episodes循环 ==============
    try:
        for ep in range(1, episodes + 1):
            print(f"\n🚀 Episode {ep}/{episodes}")
            
            # 重置环境与初次渲染
            obs, _ = env.reset()
            env.render()
            if render_speed and render_speed > 0:
                time.sleep(render_speed)
            
            ep_ret, ep_len = 0.0, 0
            
            # ============== 时间步循环 ==============
            done_any = False
            step_cnt = 0
            while not done_any:
                step_cnt += 1
                ep_len += 1
                
                # 统一拿 state（MPC / α / 老师信号都会用到）
                state = env.get_state()
                
                # —— weight_head 暖启动训练（每步一次，独立于 RL）
                if w_opt is not None and (mpc_controller is not None) and (mpc_controller.weight_head is not None):
                    try:
                        from train import _heuristic_w_targets_from_state, _forward_pred_weights_from_gat
                        wc_star, wcon_star, wcol_star, wform_star = _heuristic_w_targets_from_state(state)
                        w_star = torch.tensor([wc_star, wcon_star, wcol_star, wform_star],
                                            dtype=torch.float32, device=w_device)
                        
                        w_pred = _forward_pred_weights_from_gat(state)
                        if w_pred is not None:
                            # 稳定训练：把两边做"和为常数"的归一，避免尺度抖动
                            with torch.no_grad():
                                S = (w_star.sum().clamp_min(1e-6)).item()
                            w_star_n = w_star / (w_star.sum().clamp_min(1e-6)) * S
                            w_pred_n = w_pred / (w_pred.sum().clamp_min(1e-6)) * S
                            
                            L_w = F.mse_loss(w_pred_n, w_star_n)
                            w_opt.zero_grad(set_to_none=True)
                            L_w.backward()
                            w_opt.step()
                            
                            if step_cnt % 50 == 0:
                                ws = w_star.detach().cpu().numpy()
                                wp = w_pred.detach().cpu().numpy()
                                print(f"[w-train] step={step_cnt} L_w={float(L_w):.4f} | star={ws.round(3)} pred={wp.round(3)}")
                    except Exception as e:
                        # 不影响主流程
                        pass
                
                # RL 模式或混合模式下，先构造 obs_array
                if mode in ['rl', 'hybrid']:
                    obs_array = _pack_obs_array(obs, env.agents)
                else:
                    obs_array = None
                
                # === 选动作 ===
                if mode == 'mpc':
                    # 纯 MPC
                    mpc_actions = mpc_controller.plan(state).reshape(env.num_agents, 2)
                    final_vec = np.clip(mpc_actions, -1.0, 1.0)
                    actions = {f"agent_{i}": final_vec[i] for i in range(env.num_agents)}
                    rl_actions = None
                    rl_logp = rl_value = None
                
                elif mode == 'rl':
                    # 纯 RL
                    out = rl_agent.get_action(obs_array)
                    if len(out) == 3:
                        rl_actions, rl_logp, rl_value = out
                    else:
                        rl_actions, rl_logp, rl_value, _ = out
                    final_vec = np.clip(rl_actions, -1.0, 1.0)
                    actions = {agent: final_vec[i] for i, agent in enumerate(env.agents)}
                
                else:
                    # 混合：a* = a_mpc + α ⊙ a_rl * residual_scale
                    # 1) MPC 动作
                    mpc_actions = mpc_controller.plan(state).reshape(env.num_agents, 2)
                    
                    # 2) RL残差动作  
                    out = rl_agent.get_action(obs_array)
                    if len(out) == 3:
                        rl_actions, rl_logp, rl_value = out
                    else:
                        rl_actions, rl_logp, rl_value, _ = out
                    
                    # 3) GAT→α（逐智能体或标量）
                    alpha = predict_alpha_from_gat(state, fusion_head, device)  # (N,)
                    
                    # 4) 残差融合
                    residual_scale = float(config['training'].get('residual_scale', 0.3))
                    final_vec = mpc_actions + (alpha[:, None] * rl_actions) * residual_scale
                    final_vec = np.clip(final_vec, -1.0, 1.0)
                    actions = {agent: final_vec[i] for i, agent in enumerate(env.agents)}
                
                # === 环境一步 ===
                next_obs, rewards, dones, truncated, info = env.step(actions)
                env.render()
                
                # === 🚀 Model-Based RL: 收集世界模型训练数据 ===
                if world_model is not None:
                    try:
                        # 获取下一步的状态
                        next_state = env.get_state()
                        
                        # 收集转移数据 (s, a, s', r)
                        action_used = None
                        if mode == 'mpc':
                            action_used = mpc_actions
                        elif mode == 'rl':
                            action_used = rl_actions if 'rl_actions' in locals() else final_vec
                        else:  # hybrid
                            action_used = final_vec  # 使用实际执行的融合动作
                        
                        reward_scalar = float(sum(rewards[a] for a in env.agents)) / len(env.agents)
                        world_model.store_transition(state, action_used, next_state, reward_scalar)
                        
                        # 定期训练世界模型 - 优化：只在数据充足时训练
                        if (step_cnt % world_model.config.train_freq == 0 and 
                            world_model.buffer.size >= world_model.config.batch_size * 3):
                            model_loss = world_model.train_model()
                            if model_loss is not None and step_cnt % 100 == 0:  # 减少打印频率
                                print(f"[世界模型] step={step_cnt} 训练损失={model_loss:.4f} 数据量={world_model.buffer.size}")
                                
                    except Exception as e:
                        # 不影响主训练流程
                        if step_cnt % 200 == 0:  # 偶尔打印错误用于调试
                            print(f"[世界模型] 训练跳过: {e}")
                        pass
                
                obs = next_obs
                # 日志累计（按需要改为逐 agent）
                ep_ret += float(sum(rewards[a] for a in env.agents))
                
                # === 含 RL 的模式：写 buffer + 老师信号 & 训练 α ===
                if mode in ['rl', 'hybrid']:
                    rew_vec  = np.array([rewards[a] for a in env.agents], dtype=np.float32)
                    done_vec = np.array([dones[a]   for a in env.agents], dtype=np.float32)
                    
                    from train import compute_teacher_signals
                    a_mpc_np, A_mpc_np, mask_keep_np, r_model_vec, obs_model_next = \
                        compute_teacher_signals(env, mpc_controller, rl_agent, state, obs_array)
                    
                    # 缓冲区入库（字段名按你的实现调整）
                    rl_agent.buffer.store(
                        obs=obs_array,
                        action=(rl_actions if rl_actions is not None else final_vec),
                        reward=rew_vec,
                        value=(rl_value if rl_agent is not None else np.zeros_like(rew_vec)),
                        log_prob=(rl_logp if rl_agent is not None else np.zeros_like(rew_vec)),
                        done=done_vec,
                        a_mpc=a_mpc_np,
                        A_mpc=A_mpc_np,
                        r_model=r_model_vec,
                        obs_model_next=obs_model_next,
                        mask_keep=mask_keep_np
                    )
                    
                    # —— 训练 Fusion α（弱监督）：示例采用 "A_mpc>0 ⇒ α更大"
                    if (alpha_opt is not None) and (fusion_head is not None) and ('gat_features' in state):
                        try:
                            gat = torch.as_tensor(state['gat_features'], dtype=torch.float32,
                                                device=rl_agent.device)
                            alpha_pred = fusion_head(gat)     # (N,) 或 (1,)
                            if alpha_pred.ndim == 0 or alpha_pred.shape == (1,):
                                alpha_pred = alpha_pred.expand(env.num_agents)
                            
                            y = torch.as_tensor((A_mpc_np > 0).astype(np.float32),
                                                device=alpha_pred.device)
                            L_alpha = F.binary_cross_entropy(alpha_pred, y)
                            alpha_opt.zero_grad(set_to_none=True)
                            L_alpha.backward()
                            alpha_opt.step()
                            
                            if step_cnt % 50 == 0:
                                print(f"[α-train] step={step_cnt} L_alpha={float(L_alpha):.4f} | "
                                    f"alpha_mean={float(alpha_pred.mean()):.3f}")
                        except Exception:
                            pass
                
                # 终止条件（任一 agent done）
                done_any = any(dones[a] for a in env.agents)
                if render_speed and render_speed > 0:
                    time.sleep(render_speed)
            
            # === 回合结束：按需更新 RL ===
            if mode in ['rl', 'hyybrid', 'hybrid']:  # 兼容笔误
                try:
                    rl_agent.update()
                except Exception as e:
                    print(f"⚠️ RL 更新时出现问题：{e}")
            
            # === 回合统计（示例指标） ===
            print(f"📊 Episode {ep} 结束 | Return={ep_ret:.2f} | Len={ep_len}")
            
            # 记录日志（按需扩展）
            logger.log_episode(ep, ep_ret, {
                'length': ep_len,
            })
            
            # Episode 间隔
            if ep < episodes:
                print("⏸️ 3 秒后开始下一回合...")
                time.sleep(3)
        
        print("\n🎉 可视化训练完成！窗口保持打开，Ctrl+C 退出。")
        
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n👋 退出。")
    
    except KeyboardInterrupt:
        print("\n👋 中断。")

def create_visual_env(config):
    """创建带可视化的环境（从原train.py复制）"""
    env_config = config['environment'].copy()
    env_config['render_mode'] = 'human'  # 强制可视化
    
    env = UAVTopologyEnv(
        render_mode=env_config.get('render_mode'),
        experiment_type=env_config.get('experiment_type', 'normal'),
        num_agents=env_config.get('num_agents', 4),
        num_targets=env_config.get('num_targets', 10),
        max_steps=env_config.get('max_steps', 200),
        min_active_agents=env_config.get('min_active_agents', 3),
        max_active_agents=env_config.get('max_active_agents'),
        world_size=env_config.get('world_size', 1.0),
        max_speed=env_config.get('max_speed', 3.0),
        communication_range=env_config.get('communication_range', 1.0),
        coverage_radius=env_config.get('coverage_radius', 0.5),
        dt=env_config.get('dt', 0.1)
    )
    return env

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="hybrid",choices=["mpc", "rl", "hybrid"],help="训练模式")
    parser.add_argument("--episodes", type=int, default=5,help="训练 episodes 数量")
    parser.add_argument("--speed", type=float, default=0.02,help="渲染速度（秒/步）")
    parser.add_argument("--use-llm", action="store_true", help="启用LLM增强")
    args = parser.parse_args()
    
    run_llm_enhanced_training(args.mode, args.episodes, args.speed, args.use_llm)
