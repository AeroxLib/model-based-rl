"""
带可视化的训练脚本 - 实时查看训练效果
"""

import argparse
import os
import sys
import time
import numpy as np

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


def create_visual_env(config):
    """创建带可视化的环境"""
    env_config = config['environment'].copy()
    env_config['render_mode'] = 'human'  # 强制启用可视化
    
    env = UAVTopologyEnv(
        render_mode=env_config.get('render_mode'),
        experiment_type=env_config.get('experiment_type', 'normal'),
        num_agents=env_config.get('num_agents', 6),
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
            
            while True:
                step_count += 1
                
                # 根据模式生成动作
                if mode == 'mpc':
                    # 纯MPC控制
                    state = env.get_state()
                    mpc_actions = mpc_controller.plan(state)
                    mpc_actions = mpc_actions.reshape(env.num_agents, 2)
                    actions = {f"agent_{i}": mpc_actions[i] for i in range(env.num_agents)}
                    
                elif mode == 'rl':
                    # 纯RL控制
                    obs_array = np.array([obs[agent] for agent in env.agents if agent in obs])
                    rl_actions, _, _ = rl_agent.get_action(obs_array)
                    actions = {agent: rl_actions[i] for i, agent in enumerate(env.agents)}
                    
                elif mode == 'hybrid':
                    # 混合控制
                    state = env.get_state()
                    mpc_actions = mpc_controller.plan(state)
                    mpc_actions = mpc_actions.reshape(env.num_agents, 2)
                    
                    obs_array = np.array([obs[agent] for agent in env.agents if agent in obs])
                    rl_actions, _, _ = rl_agent.get_action(obs_array)
                    
                    # 混合：MPC + RL残差
                    residual_scale = config['training'].get('residual_scale', 0.3)
                    alpha = compute_residual_alpha(state)          # 形状 (N,)
                    final_actions = mpc_actions + (alpha[:, None] * rl_actions) * residual_scale
                    final_actions = np.clip(final_actions, -1.0, 1.0)

                    
                    actions = {agent: final_actions[i] for i, agent in enumerate(env.agents)}
                
                # 执行动作
                obs, rewards, dones, truncated, info = env.step(actions)
                
                # 渲染
                env.render()
                
                # 显示实时信息
                step_reward = sum(rewards.values())
                episode_reward += step_reward
                
                coverage_rate = info.get('coverage_rate', 0)
                connectivity = info.get('connectivity', False)
                active_count = len(info.get('active_agents', []))
                
                print(f"\rStep {step_count:3d} | "
                      f"奖励: {step_reward:6.1f} | "
                      f"覆盖率: {coverage_rate:.3f} | "
                      f"连通: {'✅' if connectivity else '❌'} | "
                      f"活跃UAV: {active_count}/{env.num_agents}", end="")
                
                # 控制渲染速度
                time.sleep(render_speed)
                
                # 检查结束条件
                if all(dones.values()) or step_count >= env.max_steps:
                    break
            
            # Episode结束统计
            print(f"\n📊 Episode {episode + 1} 完成:")
            print(f"  总奖励: {episode_reward:.2f}")
            print(f"  步数: {step_count}")
            print(f"  最终覆盖率: {coverage_rate:.3f}")
            print(f"  最终连通性: {'✅ 连通' if connectivity else '❌ 断开'}")
            
            # 记录日志
            logger.log_episode(episode, episode_reward, {
                'coverage_rates': [coverage_rate],
                'connectivity_rates': [float(connectivity)]
            })
            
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
