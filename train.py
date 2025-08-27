"""
带可视化的训练脚本 - 实时查看训练效果（融合门控 α 由 GAT 预测，并训练 α / 权重头）
"""

import argparse
import os
import sys
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# === 你项目中的依赖（确保这些模块存在） ===
from env import UAVTopologyEnv
from algo.mpc import MPCController, MPCConfig
from algo.mappo import MAPPO, MAPPOConfig
from algo.world_model import LearnedWorldModel, WorldModelConfig  # 新增：世界模型
from configs.utils import load_config, set_seed, get_device, Logger


# =============================================================================
# GAT → α 的融合头（Fusion Head）
# =============================================================================
class FusionAlphaHead(nn.Module):
    """
    输入：gat_features (N,F) 或 (F,)
    输出：alpha ∈ [0,1]，形状 (N,) 或 (1,)
    """
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, gat: torch.Tensor) -> torch.Tensor:
        # gat: (N,F) 或 (F,)
        if gat.dim() == 1:
            logits = self.net(gat.unsqueeze(0)).squeeze(-1)   # (1,)
        else:
            logits = self.net(gat).squeeze(-1)                # (N,)
        return torch.sigmoid(logits)


def predict_alpha_from_gat(state: dict, fusion_head: FusionAlphaHead, device) -> np.ndarray:
    """
    从 state['gat_features'] 预测 α（逐智能体或标量）；无特征时回退为全 0（仅用 MPC）
    """
    gat = state.get('gat_features', None)
    N = len(state['positions'])
    if gat is None or fusion_head is None:
        return np.zeros((N,), dtype=np.float32)

    gat_t = torch.as_tensor(gat, dtype=torch.float32, device=device)
    with torch.no_grad():
        a = fusion_head(gat_t)
    alpha = a.detach().cpu().numpy().astype(np.float32)

    # 若为标量 α，广播到每个 agent
    if alpha.ndim == 0 or alpha.shape == (1,):
        alpha = np.full((N,), float(alpha), dtype=np.float32)
    return np.clip(alpha, 0.0, 1.0)


# =============================================================================
# 老师信号（与计划时同权重）— a_mpc、r_model、A_mpc、mask 等
# =============================================================================
def compute_teacher_signals(env, mpc_controller, rl_agent, state, obs_array):
    """
    计算老师动作 a_mpc、一步想象 r_model 与 obs_model_next、以及 Adv 过滤用的 A_mpc 和 mask_keep
    返回：
      a_mpc_np (N,2),
      A_mpc_np (N,),
      mask_keep_np (N,),
      r_model_vec (N,),             # 每个 agent 的 r_model（也可用标量）
      obs_model_next (N, obs_dim)   # 供 Critic 估值的 next-obs（这里直接用环境 next_obs 占位）
    """
    # 1) 老师动作（规划）
    a_mpc_np = mpc_controller.plan(state).reshape(env.num_agents, 2).astype(np.float32)

    # 2) r_model：用当前 positions/velocities 计算 single-step cost 的负号
    try:
        r_model_scalar = -float(mpc_controller.compute_step_cost(
            positions=state['positions'],
            velocities=state['velocities'],
            targets=state['targets'],
            active_agents=state['active_agents'],
            comm_range=float(state.get('communication_range', 1.0)),
            cov_radius=state.get('coverage_radius', 0.5)
        ))
    except Exception:
        r_model_scalar = 0.0

    # 逐智能体版本（简单广播；如需更细粒度，可按 agent 局部 cost 拆分）
    r_model_vec = np.full((env.num_agents,), r_model_scalar, dtype=np.float32)

    # 3) 估值 A_mpc：r + γV(s') - V(s)
    obs_model_next = np.array(obs_array, copy=True, dtype=np.float32)
    with torch.no_grad():
        obs_t  = torch.as_tensor(obs_array, dtype=torch.float32, device=rl_agent.device)
        obs1_t = torch.as_tensor(obs_model_next, dtype=torch.float32, device=rl_agent.device)
        V_s  = rl_agent.critic(obs_t).squeeze(-1).cpu().numpy()
        V_s1 = rl_agent.critic(obs1_t).squeeze(-1).cpu().numpy()
    A_mpc_np = (r_model_scalar + rl_agent.config.gamma * V_s1 - V_s).astype(np.float32)
    mask_keep_np = (A_mpc_np > 0).astype(np.float32)

    return a_mpc_np, A_mpc_np, mask_keep_np, r_model_vec, obs_model_next


# =============================================================================
# 创建可视化环境
# =============================================================================
def create_visual_env(config):
    """创建带可视化的环境"""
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


# =============================================================================
# LLM参数验证和应用函数
# =============================================================================
def validate_mpc_params(params):
    """验证MPC参数的合理性"""
    validated = {}
    
    # 权重参数：确保为正数且在合理范围内
    weight_params = ['coverage_weight', 'connectivity_weight', 
                    'collision_weight', 'formation_weight']
    for param in weight_params:
        if param in params:
            value = float(params[param])
            validated[param] = max(0.0, min(10.0, value))  # 限制在[0, 10]
    
    # 安全距离参数
    if 'safety_distance' in params:
        value = float(params['safety_distance'])
        validated['safety_distance'] = max(0.05, min(1.0, value))  # 限制在[0.05, 1.0]
    
    # 规划范围参数
    if 'horizon' in params:
        value = int(params['horizon'])
        validated['horizon'] = max(1, min(20, value))  # 限制在[1, 20]
    
    # CEM参数
    if 'num_samples' in params:
        value = int(params['num_samples'])
        validated['num_samples'] = max(10, min(500, value))  # 限制在[10, 500]
    
    if 'elite_ratio' in params:
        value = float(params['elite_ratio'])
        validated['elite_ratio'] = max(0.1, min(0.5, value))  # 限制在[0.1, 0.5]
    
    return validated

def validate_reward_params(params):
    """验证奖励参数的合理性"""
    validated = {}
    
    # 奖励权重参数：确保为正数且在合理范围内
    reward_params = ['coverage_reward_weight', 'connectivity_reward_weight', 
                    'connectivity_penalty_weight', 'collision_penalty_weight',
                    'formation_reward_weight']
    for param in reward_params:
        if param in params:
            value = float(params[param])
            validated[param] = max(0.0, min(50.0, value))  # 限制在[0, 50]
    
    return validated

def apply_llm_initialization(config, task_description):
    """
    安全地应用LLM生成的参数，失败时保持原配置不变
    """
    try:
        from llm.llm_mbrl import LLMMBRLClient
        
        print("🤖 正在调用LLM生成初始化参数...")
        llm_client = LLMMBRLClient()
        llm_params = llm_client.generate_initial_policy(task_description)
        
        # 备份原配置
        original_config = copy.deepcopy(config)
        
        # 验证并应用MPC参数
        if 'mpc_params' in llm_params:
            validated_mpc = validate_mpc_params(llm_params['mpc_params'])
            config['mpc'].update(validated_mpc)
            print(f"✅ LLM-MPC参数: {validated_mpc}")
        
        # 验证并应用奖励参数
        if 'reward_params' in llm_params:
            validated_reward = validate_reward_params(llm_params['reward_params'])
            if 'reward_params' not in config:
                config['reward_params'] = {}
            config['reward_params'].update(validated_reward)
            print(f"✅ LLM-奖励参数: {validated_reward}")
        
        return config
        
    except Exception as e:
        print(f"❌ LLM参数应用失败: {e}")
        print("📋 回退到默认配置参数")
        # 返回原配置，确保程序继续运行
        return config

def load_config_with_llm_support(config_path, use_llm_arg=False, task_description_arg=None):
    """
    加载配置文件，支持LLM配置但保持向后兼容
    
    Args:
        config_path: 配置文件路径
        use_llm_arg: 命令行参数中是否指定了--use-llm
        task_description_arg: 命令行参数中提供的任务描述
    """
    config = load_config(config_path)
    
    # 如果没有LLM配置段，添加默认值
    if 'llm' not in config:
        config['llm'] = {
            'enabled': False,
            'provider': 'GPT',
            'model': 'gpt-4',
            'task_description': ""
        }
    
    # 命令行参数优先级高于配置文件
    if use_llm_arg:
        config['llm']['enabled'] = True
    
    if task_description_arg:
        config['llm']['task_description'] = task_description_arg
    
    # 如果没有reward_params配置段，添加默认值
    if 'reward_params' not in config:
        config['reward_params'] = {
            'coverage_reward_weight': 10.0,
            'connectivity_reward_weight': 5.0,
            'connectivity_penalty_weight': 5.0,
            'collision_penalty_weight': 2.0,
            'formation_reward_weight': 1.0
        }
    
    # 确保环境配置中包含reward_config
    if 'environment' not in config:
        config['environment'] = {}
    
    # 将奖励参数传递给环境
    config['environment']['reward_config'] = config.get('reward_params', {})
    
    return config

# =============================================================================
# 主循环（动作融合 α 由 GAT 预测；训练 α / 权重头）
# =============================================================================
def run_visual_training(mode='hybrid', episodes=10, render_speed=0.1, 
                       use_llm=False, task_description=None):
    """
    运行可视化训练
    
    Args:
        mode: 训练模式 ('mpc', 'rl', 'hybrid')
        episodes: 训练轮数
        render_speed: 渲染速度
        use_llm: 是否使用LLM初始化参数 (默认: False)
        task_description: 任务描述 (仅在use_llm=True时使用)
    """

    print(f"🎬 启动可视化训练 - 模式: {mode}")
    if use_llm and task_description:
        print(f"🤖 LLM模式: 启用，任务描述: {task_description}")
    else:
        print("📋 标准模式: 使用配置文件参数")
    print("=" * 56)

    # 1) 加载配置与设备
    config = load_config_with_llm_support('configs/config.yaml', use_llm, task_description)
    set_seed(42)
    device = get_device(True)

    # 2) === 🚀 条件性LLM参数接入 ===
    if (use_llm and task_description) or (config['llm'].get('enabled') and config['llm'].get('task_description')):
        try:
            # 优先使用命令行参数，其次使用配置文件中的任务描述
            task_desc = task_description or config['llm'].get('task_description', "")
            if task_desc:
                config = apply_llm_initialization(config, task_desc)
                print("✅ LLM参数初始化完成")
            else:
                print("⚠️ 未提供任务描述，使用默认配置")
        except Exception as e:
            print(f"⚠️ LLM初始化失败，使用默认配置: {e}")
            # 继续使用原配置，不中断程序
    else:
        print("📋 使用配置文件默认参数")

    # 3) 环境 / 算法
    env = create_visual_env(config)

    # 4) 世界模型（新增 - Model-Based RL 的核心）
    world_model = None
    if mode in ['mpc', 'hybrid']:
        # 从配置文件读取世界模型参数
        wm_config_dict = config.get('world_model', {})
        world_model_config = WorldModelConfig(**wm_config_dict)
        world_model = LearnedWorldModel(world_model_config, env.num_agents, device)
        print(f"✅ 学习世界模型创建成功 (集成大小: {world_model_config.ensemble_size})")
        print(f"   融合策略: 初始比例={world_model_config.blend_ratio:.1f}, 自适应={world_model_config.adaptive_blending}")

    # RL（MAPPO）与 MPC
    if mode in ['rl', 'hybrid']:
        mappo_config = MAPPOConfig(**config['mappo'])
        rl_agent = MAPPO(env, mappo_config, device)
        print("✅ MAPPO 智能体创建成功")
    else:
        rl_agent = None

    if mode in ['mpc', 'hybrid']:
        mpc_config = MPCConfig(**config['mpc'])
        # 关键修改：将学习的世界模型传递给MPC
        mpc_controller = MPCController(mpc_config, world_model, device)
        print("✅ MPC 控制器创建成功（集成学习模型）")
    else:
        mpc_controller = None

    # 3) GAT → α 的 Fusion Head（用 reset 后的 gat_features 推断维度）
    fusion_head = None
    try:
        _state0 = env.get_state()
        _gat0 = _state0.get('gat_features', None)
        if _gat0 is not None:
            _gat0_t = torch.as_tensor(_gat0, dtype=torch.float32, device=device)
            in_dim = int(_gat0_t.shape[-1])  # 兼容 (N,F) / (F,)
            fusion_head = FusionAlphaHead(in_dim=in_dim, hidden=32).to(device)
            fusion_head.train()
            print(f"✅ FusionAlphaHead 初始化完成: in_dim={in_dim}")
        else:
            print("⚠️ 未发现 gat_features，FusionAlphaHead 将回退为全零 α（仅 MPC）")
    except Exception as _e:
        print(f"⚠️ FusionAlphaHead 初始化失败，将使用回退 α。错误: {_e}")

    # 4) Optimizers（α 与 weight_head）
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

    # 5) 日志器
    logger = Logger(f"visual_{mode}")
    print(f"\n🎯 将运行 {episodes} 个 episodes")
    print(f"⏱️ 渲染速度: {render_speed:.2f} 秒/步")
    input("\n按 Enter 开始可视化训练...")

    # —— 启发式权重老师：从当前 state 生成（用于 weight_head 暖启动）
    def _heuristic_w_targets_from_state(state):
        pos = state['positions'].astype(np.float32, copy=False)
        idx = np.array(list(state['active_agents']), dtype=int)
        if idx.size == 0:
            return (mpc_controller.config.coverage_weight,
                    mpc_controller.config.connectivity_weight,
                    mpc_controller.config.collision_weight,
                    mpc_controller.config.formation_weight)
        P = pos[idx]
        T = np.asarray(state['targets'], dtype=np.float32)
        # agent-agent
        d2_aa = ((P[:, None, :] - P[None, :, :])**2).sum(-1)
        adj_aa = d2_aa <= (float(state.get('communication_range',1.0))**2)
        np.fill_diagonal(adj_aa, False)
        # agent-target
        d2_at = ((P[:, None, :] - T[None, :, :])**2).sum(-1) if T.size>0 else np.zeros((P.shape[0],0),np.float32)
        # 覆盖半径对齐
        cov_radius = state.get('coverage_radius', 0.5)
        if isinstance(cov_radius, (list, tuple, np.ndarray)):
            rr = np.asarray(cov_radius, dtype=np.float32).reshape(-1)
            cov_r_active = rr[idx] if rr.size >= pos.shape[0] else float(rr[0])
        else:
            cov_r_active = float(cov_radius)
        return mpc_controller._get_adaptive_weights_cached(
            next_pos=pos, P_active=P, d2_aa=d2_aa, adj_aa=adj_aa,
            d2_at=d2_at, cov_r_active=cov_r_active,
            comm_range=float(state.get('communication_range',1.0))
        )

    # —— 用 GAT 与 weight_head 计算预测权重（复用 MPCConfig 的 nonneg/池化设定）
    def _forward_pred_weights_from_gat(state):
        gat = state.get('gat_features', None)
        if gat is None or (mpc_controller is None) or (mpc_controller.weight_head is None):
            return None
        gat_t = torch.as_tensor(gat, dtype=torch.float32, device=w_device)
        if gat_t.dim() == 2:
            if getattr(mpc_controller.config, "gat_pool", "mean") == "mean":
                g = gat_t.mean(dim=0)
            else:
                g = gat_t.max(dim=0).values
        else:
            g = gat_t.view(-1)
        raw = mpc_controller.weight_head(g.unsqueeze(0)).view(-1)  # (4,)
        nonneg = getattr(mpc_controller.config, "weight_nonneg", "softplus")
        w_pred = torch.exp(raw) if nonneg == "exp" else F.softplus(raw)
        base_scale = float(getattr(mpc_controller.config, "base_weight_scale", 1.0))
        return w_pred * base_scale  # (4,)

    # 6) Episodes
    try:
        for ep in range(1, episodes + 1):
            print(f"\n🚀 Episode {ep}/{episodes}")

            # 重置环境与初次渲染
            obs, _ = env.reset()
            env.render()
            if render_speed and render_speed > 0:
                time.sleep(render_speed)

            ep_ret, ep_len = 0.0, 0

            # === 多智能体 obs 打包辅助 ===
            def _pack_obs_array(obs_dict, agents, obs_dim=None):
                first = obs_dict.get(agents[0], None)
                if first is None:
                    d = int(obs_dim) if obs_dim is not None else 0
                    return np.zeros((len(agents), d), dtype=np.float32)
                d = len(first) if obs_dim is None else int(obs_dim)
                out = []
                for aid in agents:
                    v = obs_dict.get(aid, None)
                    if v is None:
                        out.append(np.zeros(d, dtype=np.float32))
                    else:
                        out.append(np.asarray(v, dtype=np.float32))
                return np.stack(out, axis=0)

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
                        wc_star, wcon_star, wcol_star, wform_star = _heuristic_w_targets_from_state(state)
                        w_star = torch.tensor([wc_star, wcon_star, wcol_star, wform_star],
                                              dtype=torch.float32, device=w_device)

                        w_pred = _forward_pred_weights_from_gat(state)
                        if w_pred is not None:
                            # 稳定训练：把两边做“和为常数”的归一，避免尺度抖动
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

                    # 2) RL 动作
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

                    # —— 训练 Fusion α（弱监督）：示例采用 “A_mpc>0 ⇒ α更大”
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


# =============================================================================
# 入口
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="hybrid",choices=["mpc", "rl", "hybrid"],help="训练模式")
    parser.add_argument("--episodes", type=int, default=5,help="训练 episodes 数量")
    parser.add_argument("--speed", type=float, default=0.02,help="渲染速度（秒/步）")
    
    # === 🚀 新增LLM控制参数 ===
    parser.add_argument("--use-llm", action="store_true", default=False,
                       help="是否使用LLM初始化参数")
    parser.add_argument("--task-description", type=str, default="",
                       help="任务描述（仅在--use-llm时生效）")
    
    args = parser.parse_args()
    
    # 只有明确指定才使用LLM
    task_desc = args.task_description if args.use_llm and args.task_description else None
    
    run_visual_training(args.mode, args.episodes, args.speed, 
                       use_llm=args.use_llm, task_description=task_desc)


if __name__ == "__main__":
    main()
