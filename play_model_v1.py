from BasketBallShooterV1 import BasketballShooterEnv
from stable_baselines3 import PPO
import time

model = PPO.load("basketball_shooter_fixed_x250")
print("Model loaded. Policy network architecture:")
print(model.policy)

env = BasketballShooterEnv(render_mode="human")

total_episodes = 30
success_count = 0

obs, _ = env.reset()

for ep in range(1, total_episodes + 1):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)

    if env.scored:
        success_count += 1
        print(f"Episode {ep} → 🏀 SCORED! reward={reward:.1f}")
    else:
        print(f"Episode {ep} → ❌ Missed")

    print(f"Success rate: {success_count}/{ep} = {success_count/ep:.1%}")

    obs, _ = env.reset()
    time.sleep(0.015)

env.close()


