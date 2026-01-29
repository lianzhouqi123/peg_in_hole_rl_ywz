import os
import numpy as np
from dm_control import suite

# 尝试不同的渲染后端
backends_to_try = ['glfw', 'egl', 'osmesa']

for backend in backends_to_try:
    os.environ['MUJOCO_GL'] = backend
    print(f"\n=== 测试渲染后端：{backend} ===")
    try:
        # 加载环境
        env = suite.load('cartpole', 'swingup')
        action_spec = env.action_spec()

        # 重置环境获取第一个时间步
        time_step = env.reset()

        # 测试渲染：方式一（检查是否能创建渲染上下文）
        pixels = env.physics.render(camera_id=0, height=240, width=320)
        print(f"  静态渲染成功，图像形状: {pixels.shape}")

        # 测试渲染：方式二（模拟几步并连续渲染）
        print("  正在测试动态渲染性能...")
        import time

        start_time = time.time()
        frame_count = 0

        for i in range(50):  # 减少测试步数以加快测试
            action = np.random.uniform(
                action_spec.minimum,
                action_spec.maximum,
                action_spec.shape
            )
            time_step = env.step(action)

            # 每一帧都渲染
            pixels = env.physics.render(camera_id=0, height=240, width=320)
            frame_count += 1

            # 每10帧输出一个点，显示进度
            if i % 10 == 0:
                print(".", end="", flush=True)

        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\n  动态渲染: {frame_count}帧, {elapsed:.2f}秒, 约{fps:.1f} FPS")

    except Exception as e:
        print(f"  后端 '{backend}' 失败: {type(e).__name__}: {str(e)[:100]}...")