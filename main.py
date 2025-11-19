from envs.ur5_grasp_env import SimplePandaGraspEnv

if __name__ == "__main__":
    env = SimplePandaGraspEnv(gui=True, debug_camera=True)
    obs = env.reset()
    print("Obs shape:", obs.shape)

    print("尝试一次极简抓取动作（用于演示），请等待仿真...")
    success = env.attempt_simple_grasp()
    print("Grasp success:", success)

    input("按 Enter 退出仿真窗口...")
    env.close()
