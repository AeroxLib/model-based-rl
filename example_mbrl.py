"""
Model-Based RL 使用示例
展示如何使用新的学习世界模型功能
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train import run_visual_training

def demo_pure_physics():
    """演示：纯物理模型（原始方法）"""
    print("🔧 演示：纯物理模型MPC")
    run_visual_training(mode='mpc', episodes=3, render_speed=0.05)

def demo_mbrl_hybrid():
    """演示：Model-Based RL 混合模式"""
    print("🧠 演示：Model-Based RL（物理+学习模型）")
    run_visual_training(mode='hybrid', episodes=5, render_speed=0.05)

def demo_learning_progression():
    """演示：学习模型的渐进改进"""
    print("📈 演示：世界模型学习进展")
    print("前3个episode：主要使用物理模型（数据收集阶段）")
    run_visual_training(mode='hybrid', episodes=3, render_speed=0.02)
    
    print("\n后续episodes：学习模型权重逐渐增加")
    run_visual_training(mode='hybrid', episodes=3, render_speed=0.02)

if __name__ == "__main__":
    print("🚀 Model-Based RL 演示程序")
    print("=" * 50)
    
    choice = input("""
选择演示模式:
1. 纯物理模型MPC
2. Model-Based RL混合模式  
3. 学习进展演示
请输入选择 (1-3): """)
    
    if choice == "1":
        demo_pure_physics()
    elif choice == "2":
        demo_mbrl_hybrid()
    elif choice == "3":
        demo_learning_progression()
    else:
        print("无效选择，运行默认演示")
        demo_mbrl_hybrid()
