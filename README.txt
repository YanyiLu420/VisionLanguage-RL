Vision-Language Reinforcement Learning for Robotic Grasping
多模态视觉语言强化学习机器人抓取系统
PyBullet · PPO · CLIP · SBERT · UR5 · RL · Robotics

Table of Contents
目录
Introduction | 项目简介


System Architecture | 系统架构


Training Pipeline | 强化学习训练流程


Core Concepts | 核心概念


Key Features | 技术亮点


File Structure | 文件结构


Installation | 环境安装


Run Examples | 运行示例


Vision-Language Extension | 多模态扩展


References | 参考资料


Author | 作者信息



1. Introduction | 项目简介
This project implements a Vision-Language Reinforcement Learning (RL) system for controlling a UR5 robotic arm in a PyBullet simulation environment.
 The agent is trained using PPO (Proximal Policy Optimization) and integrates:
CLIP for visual observation encoding


Sentence-BERT (SBERT) for natural language instruction embedding


PyTorch Actor-Critic neural networks for continuous control


Dense Reward Shaping + Curriculum Learning


Sim2Real design and MoveIt2 interfaces for potential real-robot deployment


本项目基于 PyBullet 仿真环境，构建了一个 多模态视觉 + 语言 + 状态输入 的强化学习抓取系统，采用 PPO 算法训练 UR5 机械臂自动完成抓取任务。系统包含：
CLIP 图像特征提取


SBERT 文本指令编码


Actor-Critic 策略网络实现连续控制


稠密奖励设计与课程学习机制


Sim2Real 思路与 MoveIt2 真机接口（预留）



2. System Architecture | 系统架构
Environment (PyBullet UR5)
    ↓ obs, reward
PPO Agent (Actor-Critic)
    ↓ action
Environment
    ↓ transition
Rollout Buffer (GAE)
    ↓ batch
PPO Trainer
    ↓ policy update
Policy Improvement

Module Description | 模块说明
Module
Description (English)
中文说明
Environment
PyBullet UR5 simulation
仿真场景，提供观测、奖励、下一状态
PPO Agent
Actor-Critic policy/value networks
策略网络与价值网络
Buffer (GAE)
Rollout storage + advantage estimation
轨迹存储 + 优势函数
PPO Trainer
PPO-Clip optimization
PPO 策略更新器
Monitor
Reward/success visualization
展示训练收敛和成功率


3. Training Pipeline | 强化学习训练流程
English
Observe state from UR5 environment


Policy outputs an action


Environment executes action and returns reward + next observation


Store transition in rollout buffer


Compute GAE advantages


Train policy and value networks using PPO


Iterate until convergence


中文
环境返回当前观测


策略网络输出动作


仿真执行动作并返回奖励与下一状态


数据存入缓冲区


使用 GAE 计算优势值


使用 PPO 更新策略与价值网络


反复迭代直至收敛



4. Core Concepts | 核心概念
Concept
English
中文说明
Observation
State input
机械臂状态、目标位置、视觉特征等
Action
Continuous control
末端位移与夹爪控制
Reward
Shaped reward
距离、接触、抓取成功、碰撞惩罚
Policy
Actor network
动作决策
Value
Critic network
状态价值估计
GAE
Advantage estimator
低方差优势估计
PPO
Stable RL algorithm
主流稳定策略优化算法


5. Key Features | 技术亮点
English
Full PPO + GAE implementation


Dense reward shaping


Curriculum learning pipeline


Optimized multimodal input (state + vision + text)


Sim2Real-oriented design


Extendable MoveIt2 real-robot interface


中文
PPO + GAE 全栈自实现


稠密奖励设计（距离、对齐、接触、抓取、提升）


课程学习机制提升成功率


支持多模态输入（状态 + 视觉 + 文本）


考虑 Sim2Real（归一化、domain randomization、视觉冻结等）


预留 MoveIt2 真机控制接口



6. File Structure | 文件结构
VisionLanguage-RL/
│
├── envs/
│   └── ur5_grasp_env.py                PyBullet UR5 抓取环境
│
├── algorithms/
│   ├── policy.py                       策略网络
│   ├── buffer.py                       GAE 缓冲区
│
├── real_robot/                         ROS2 + MoveIt2 真机接口（可选）
│
├── tests/                              单元测试
│
├── train.py                            训练脚本
├── eval.py                             评估脚本
├── requirements.txt                    依赖列表
└── README.md                           文档


7. Installation | 环境安装
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt


8. Run Examples | 运行示例
Run training
python train.py

Run with GUI
python train.py --gui True

Example Output:
[1024] episode return = -0.93
[2048] episode return = -0.65
reward_curve.png saved


9. Vision-Language Extension | 多模态扩展
The system supports the following advanced extensions:
English:
CLIP visual encoder


Sentence-BERT instruction encoder


Multimodal fusion module


Multi-task instruction learning


MoveIt2 trajectory execution


Domain randomization for Sim2Real


中文：
CLIP 视觉编码


SBERT 文本指令


多模态融合网络


多任务指令学习（抓取、放置、推物等）


MoveIt2 真机轨迹控制


领域随机化与视觉冻结策略（Sim2Real）



10. References | 参考资料
Schulman et al., "Proximal Policy Optimization"


OpenAI SpinningUp PPO


CLIP paper


Sentence-BERT paper


PyBullet documentation


CleanRL



11. Author | 作者信息
Author: Yanyi Lu
 Project: Vision-Language RL for Robotic Grasping
 Tech Stack: PyTorch, PyBullet, PPO, CLIP, SBERT
 Period: 2025
中文简介：
 作者：陆嬿伊
 项目：多模态视觉语言强化学习机器人抓取系统
 技术栈：PyTorch, PyBullet, PPO, CLIP, Sentence-BERT
 项目周期：2025

