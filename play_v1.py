from BasketBallShooterV1 import BasketballShooterEnv
from stable_baselines3 import PPO
import cv2
import time
import os

# Load model
model = PPO.load("basketball_shooter_fixed_x250")
print("Model loaded. Policy network architecture:")
print(model.policy)

# Create env (MUST be rgb_array)
env = BasketballShooterEnv(render_mode="rgb_array")

# Reset once to get frame size
obs, _ = env.reset()
frame = env.render()
height, width, _ = frame.shape

# Video writer setup
os.makedirs("videos", exist_ok=True)
video_path = "videos/bball_ppo_full_run.mp4"

fps = 24
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

total_episodes = 30
success_count = 0

for ep in range(1, total_episodes + 1):
    terminated = truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)

        # If the env produced multiple intermediate rgb frames during step(),
        # write them all. Otherwise write a single frame from render().
        frames = getattr(env, "_last_frames", None)
        if frames:
            for f in frames:
                frame_bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                video.write(frame_bgr)
            env._last_frames = []
        else:
            frame = env.render()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            video.write(frame_bgr)

    if env.scored:
        success_count += 1
        print(f"Episode {ep} → 🏀 SCORED! reward={reward:.1f}")
    else:
        print(f"Episode {ep} → ❌ Missed")

    print(f"Success rate: {success_count}/{ep} = {success_count/ep:.1%}")

    obs, _ = env.reset()

video.release()
env.close()

print(f"\n🎥 Full gameplay saved to: {video_path}")
