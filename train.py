"""
带可视化的训练脚本 - 实时查看训练效果
"""

import argparse
import os
import sys
import time
import numpy as np
import torch

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env import UAVTopologyEnv
from algo.mpc import MPCController, MPCConfig
from algo.mappo import MAPPO, MAPPOConfig
from utils import load_config, set_seed, get_device, Logger


# ==== Residual Gate ====
def compute_residual_alpha(state, k_neighbors=0.35, k_targets=0.55, base=0.10,
                           target_radius_mult=2.0, target_cap=5):
    """
    基于当前状态的启发式门控:
      - 邻居多(更稳的连通) → α↑
      - 附近目标密度高(更值得探索) → α↑
    """
    positions = state['positions']        # (N,2)
    targets   = state['targets']          # (M,2)
    comm_R    = float(state.get('communication_range', 1.0))
    cov_R     = float(state.get('coverage_radius', 0.5))
    N = len(positions)

    # 预计算：邻居度（归一化到 [0,1]）
    deg_norm = []
    for i in range(N):
        cnt = 0
        for j in range(N):
            if i == j: 
                continue
            if np.linalg.norm(positions[i] - positions[j]) <= comm_R:
                cnt += 1
        deg_norm.append(cnt / max(1, N - 1))
    deg_norm = np.array(deg_norm, dtype=np.float32)

    # 预计算：附近目标密度（半径 target_radius_mult * cov_R 内的数量，归一化截断）
    target_norm = []
    R = target_radius_mult * cov_R
    for i in range(N):
        cnt = 0
        for t in targets:
            if np.linalg.norm(positions[i] - t) <= R:
                cnt += 1
        target_norm.append(min(1.0, cnt / float(target_cap)))
    target_norm = np.array(target_norm, dtype=np.float32)

    alpha = base + k_neighbors * deg_norm + k_targets * target_norm
    alpha = np.clip(alpha, 0.0, 1.0)
    return alpha  # shape (N,)

def compute_teacher_signals(env, mpc_controller, rl_agent, state, obs_array):
    """
    计算老师动作 a_mpc、一步想象的 r_model 与 obs_model_next、以及 Adv 过滤用的 A_mpc 和 mask_keep
    返回：a_mpc_np(N,2), A_mpc_np(N,), mask_keep_np(N,), r_model_vec(N,), obs_model_next(N, obs_dim)
    """
    # 1) MPC 老师动作（加速度域，已统一到 [-1,1]）
    mpc_actions = mpc_controller.plan(state).reshape(env.num_agents, 2)
    a_mpc_np = np.clip(mpc_actions, -1.0, 1.0).astype(np.float32)

    # 2) 一步“想象”下一状态，用 MPCController 的动力学
    pos0, vel0 = state['positions'], state['velocities']
    pos1, vel1 = mpc_controller._predict_next_state(
        positions=pos0, velocities=vel0, actions=a_mpc_np, active_agents=state['active_agents']
    )

    # 3) 用代价函数得到“模型一步奖励”
    step_cost = mpc_controller.compute_step_cost(
        positions=pos1, velocities=vel1, targets=state['targets'],
        active_agents=state['active_agents'],
        comm_range=state['communication_range'],
        cov_radius=state.get('coverage_radius', state.get('coverage_range', 0.5))
    )

    r_model_scalar = -float(step_cost)
    r_model_vec = np.full((env.num_agents,), r_model_scalar, dtype=np.float32)

    # 4) 拿到模型下一观测（严格复用环境的编码，临时覆盖→立刻还原）
    _pos_bk, _vel_bk = env.agent_pos.copy(), env.agent_vel.copy()
    env.agent_pos[:], env.agent_vel[:] = pos1, vel1
    obs_model_next_list = env._get_obs()                # 与 critic 的输入维度一致
    env.agent_pos[:], env.agent_vel[:] = _pos_bk, _vel_bk
    obs_model_next = np.array(obs_model_next_list, dtype=np.float32)

    # 5) 估计 A_mpc = r_model + γ V(s'_model) − V(s)
    with torch.no_grad():
        obs_t  = torch.as_tensor(obs_array, dtype=torch.float32, device=rl_agent.device)
        obs1_t = torch.as_tensor(obs_model_next, dtype=torch.float32, device=rl_agent.device)
        V_s  = rl_agent.critic(obs_t).squeeze(-1).cpu().numpy()
        V_s1 = rl_agent.critic(obs1_t).squeeze(-1).cpu().numpy()
    A_mpc_np = (r_model_scalar + rl_agent.config.gamma * V_s1 - V_s).astype(np.float32)
    mask_keep_np = (A_mpc_np > 0).astype(np.float32)

    return a_mpc_np, A_mpc_np, mask_keep_np, r_model_vec, obs_model_next


def create_visual_env(config):
    """创建带可视化的环境"""
    env_config = config['environment'].copy()
    env_config['render_mode'] = 'human'  # 强制启用可视化
    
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


def run_visual_training(mode='hybrid', episodes=10, render_speed=0.1):
    """运行可视化训练"""
    
    print(f"🎬 启动可视化训练 - 模式: {mode}")
    print("=" * 50)
    
    # 加载配置
    config = load_config('configs/config.yaml')
    
    # 设置随机种子
    set_seed(42)
    
    # 获取设备
    device = get_device(True)
    
    # 创建可视化环境
    env = create_visual_env(config)
    print(f"✅ 环境创建成功 - {env.num_agents}个UAV, {env.num_targets}个目标")
    
    # 创建算法
    if mode in ['rl', 'hybrid']:
        mappo_config = MAPPOConfig(**config['mappo'])
        rl_agent = MAPPO(env, mappo_config, device)
        print("✅ MAPPO智能体创建成功")
    
    if mode in ['mpc', 'hybrid']:
        mpc_config = MPCConfig(**config['mpc'])
        mpc_controller = MPCController(mpc_config, env.gat_model, device)
        print("✅ MPC控制器创建成功")
    
    # 创建日志
    logger = Logger(f"visual_{mode}")
    
    print(f"\n🎯 将运行 {episodes} 个episodes")
    print(f"⏱️  渲染速度: {render_speed:.1f}秒/步")
    print("\n图例说明:")
    print("  🔵 蓝色圆圈 = 活跃UAV")
    print("  ⚪ 灰色圆圈 = 失效UAV") 
    print("  🔴 红色小圆 = 目标点")
    print("  🟢 绿色连线 = UAV通信连接")
    
    input("\n按Enter开始可视化训练...")
    
    try:
        for episode in range(episodes):
            print(f"\n🚀 Episode {episode + 1}/{episodes}")
            
            # 重置环境
            obs, _ = env.reset()
            env.render()  # 初始渲染
            time.sleep(1)
            
            episode_reward = 0
            step_count = 0
            
            def _pack_obs_array(obs_dict, agents, obs_dim=None):
                """
                把多智能体 obs 字典按 agents 顺序打包成 [N, obs_dim] 的 ndarray。
                若个别 agent 暂无观测，则用 0 向量占位，避免 KeyError/UnboundLocalError。
                """
                first = obs_dict.get(agents[0], None)
                d = obs_dim if obs_dim is not None else (len(first) if first is not None else 0)
                out = []
                for aid in agents:
                    v = obs_dict.get(aid, None)
                    if v is None:
                        out.append(np.zeros(d, dtype=np.float32))
                    else:
                        out.append(np.asarray(v, dtype=np.float32))
                return np.stack(out, axis=0)

            # ================== 主循环 ==================
            while True:
                step_count += 1

                # 统一拿一份状态（MPC / α / 老师信号都会用到）
                state = env.get_state()

                # 仅在需要 RL 的模式下，**先**构造 obs_array，避免后面未赋值
                if mode in ['rl', 'hybrid']:
                    # 如果你知道 obs_dim，可传入 _pack_obs_array 的 obs_dim 参数，更快更稳
                    obs_array = _pack_obs_array(obs, env.agents)

                # === 选动作 ===
                if mode == 'mpc':
                    # 纯 MPC
                    mpc_actions = mpc_controller.plan(state).reshape(env.num_agents, 2)
                    actions = {f"agent_{i}": mpc_actions[i] for i in range(env.num_agents)}

                elif mode == 'rl':
                    # 纯 RL
                    rl_actions, rl_logp, rl_value , alpha= rl_agent.get_action(obs_array)  # 确保你的 get_action 返回 (a, logp, value)
                    actions = {agent: rl_actions[i] for i, agent in enumerate(env.agents)}

                elif mode == 'hybrid':
                    # 混合：MPC 老师 + RL 残差
                    rl_actions, rl_logp, rl_value , alpha= rl_agent.get_action(obs_array)

                    mpc_actions = mpc_controller.plan(state).reshape(env.num_agents, 2)
                    alpha = compute_residual_alpha(state)  # (N,)
                    residual_scale = config['training'].get('residual_scale', 0.3)
                    final_actions = mpc_actions + (alpha[:, None] * rl_actions) * residual_scale
                    final_actions = np.clip(final_actions, -1.0, 1.0)
                    actions = {agent: final_actions[i] for i, agent in enumerate(env.agents)}
                else:
                    raise ValueError(f"未知模式: {mode}")

                # === 环境交互 ===
                next_obs, rewards, dones, truncated, info = env.step(actions)

                # === 仅在含 RL 的模式下：写 buffer + 老师信号（需要 obs_array） ===
                if mode in ['rl', 'hybrid']:
                    rew_vec  = np.array([rewards[a] for a in env.agents], dtype=np.float32)
                    done_vec = np.array([dones[a]   for a in env.agents], dtype=np.float32)

                    # 老师信号：用**当前** obs_array（与 rl_actions 同步）
                    a_mpc_np, A_mpc_np, mask_keep_np, r_model_vec, obs_model_next = \
                        compute_teacher_signals(env, mpc_controller, rl_agent, state, obs_array)

                    rl_agent.buffer.store(
                        obs=obs_array,
                        action=rl_actions,
                        reward=rew_vec,
                        value=rl_value,
                        log_prob=rl_logp,
                        done=done_vec,
                        a_mpc=a_mpc_np,
                        A_mpc=A_mpc_np,
                        r_model=r_model_vec,
                        obs_model_next=obs_model_next,
                        mask_keep=mask_keep_np
                    )

                next_obs, rewards, dones, truncated, info = env.step(actions)
                # 累计本步奖励（所有agent求和）
                episode_reward += float(sum(rewards[a] for a in env.agents))
                # 渲染/打印
                obs = next_obs
                env.render()

                # ===== 结束条件 =====
                if all(dones.values()) or step_count >= env.max_steps:
                    # （仅RL/混合）做一次GAE与更新
                    if mode in ['rl', 'hybrid']:
                        obs_array_last = np.stack([obs[a] for a in env.agents], axis=0).astype(np.float32)
                        with torch.no_grad():
                            v_last = rl_agent.critic(torch.as_tensor(obs_array_last, dtype=torch.float32, device=rl_agent.device))\
                                            .squeeze(-1).cpu().numpy()
                        rl_agent.buffer.compute_gae_and_returns(
                            gamma=rl_agent.config.gamma, lam=rl_agent.config.gae_lambda, last_values=v_last
                        )
                        rl_agent.update()
                        rl_agent.buffer.reset()

                    # —— 直接用环境自带的统计接口 —— 
                    cov_rate, fully_conn, max_cov, unconn_cnt, pri_cov = env.calculate_coverage_complete()

                    # 终局打印
                    print(f"\n📊 Episode {episode + 1} 完成:")
                    print(f"  总奖励: {episode_reward:.2f}")
                    print(f"  步数: {step_count}")
                    print(f"  最终覆盖率: {cov_rate:.3f}")                 # 全部目标覆盖率
                    print(f"  优先目标覆盖率: {pri_cov:.3f}")             # 优先子集覆盖率
                    print(f"  最大覆盖率(连通下): {max_cov:.3f}")         # 连通条件下的历史最好覆盖率
                    print(f"  最终连通性: {'✅ 连通' if fully_conn else '❌ 断开'} (未连通数: {unconn_cnt})")

                    # 日志记录（按需精简/调整字段）
                    logger.log_episode(episode, episode_reward, {
                        'coverage_rate': cov_rate,
                        'priority_coverage': pri_cov,
                        'max_coverage': max_cov,
                        'connectivity': float(fully_conn),
                        'unconnected_count': unconn_cnt,
                    })

                    break
            
            # Episode间暂停
            if episode < episodes - 1:
                print(f"\n⏸️  Episode {episode + 1} 完成，3秒后开始下一个episode...")
                time.sleep(3)
        
        print(f"\n🎉 可视化训练完成！")
        print("窗口将保持打开，按Ctrl+C退出")
        
        # 保持窗口打开
        try:
            while True:
                env.render()
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n👋 用户退出")
            
    except KeyboardInterrupt:
        print("\n⏹️  训练被用户中断")
    except Exception as e:
        print(f"\n❌ 训练过程中发生错误: {e}")
        raise
    finally:
        env.close()
        print("🔚 环境已关闭")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="可视化训练脚本")
    parser.add_argument("--mode", type=str, default="hybrid",
                       choices=["mpc", "rl", "hybrid"],
                       help="训练模式")
    parser.add_argument("--episodes", type=int, default=5,
                       help="训练episodes数量")
    parser.add_argument("--speed", type=float, default=0.01,
                       help="渲染速度（秒/步）")
    
    args = parser.parse_args()
    
    run_visual_training(args.mode, args.episodes, args.speed)


if __name__ == "__main__":
    main()
