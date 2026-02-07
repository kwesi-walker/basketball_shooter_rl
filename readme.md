# Basketball Shooter AI - PPO Training & Playback

A reinforcement learning project using Stable-Baselines3 PPO to train agents to shoot basketballs through a hoop in a Pygame environment.

## Project Structure

### Core Files

#### **BasketBallShooterV1.py**
- **Purpose**: Basic basketball shooter environment with fixed starting position (x=250)
- **Features**:
  - Fixed horizontal position for consistency
  - Ideal for learning fundamental shooting mechanics
  - Simple physics with realistic gravity and trajectory
- **Training**: `model.learn(total_timesteps=30000)`
- **Logs**: `./basketball_shooter_logs/` (TensorBoard)
- **Output Model**: `basketball_shooter_fixed_x250`

#### **BasketBallShooterV2.py**
- **Purpose**: Advanced environment with variable starting positions and enhanced scoring
- **Features**:
  - Variable start position (x: 100–400) for generalization
  - Improved collision detection using segment-to-circle distance
  - Pass-through scoring logic (ball must go above hoop then pass through)
  - Reward shaping: bonus for getting close to the hoop (+50 max)
  - Radius-aware scoring (accounts for ball and hoop dimensions)
  - Support for `render_mode="rgb_array"` for video capture
- **Physics**:
  - Segment-based trajectory collision detection
  - Downward motion validation
  - Closest approach tracking for gradient rewards
- **Training**: `model.learn(total_timesteps=1_500_000)` (full curriculum-free)
- **Logs**: `./tensorboard/` (TensorBoard)
- **Output Model**: `basketball_shooter_no_curriculum`

### Playback & Visualization

#### **play_v1.py**
- Loads the fixed-position model (`basketball_shooter_fixed_x250`)
- Captures 30 episodes at 24 FPS
- Outputs video: `videos/bball_ppo_full_run.mp4`
- Reports success rate and tracks scores

#### **play.py** (Alternative)
- Similar functionality for V2 models
- Can be adapted for any saved PPO model

#### **play_model.py**
- Standalone script to run trained models interactively
- Loads a model and displays gameplay in real-time
- Configurable for different model checkpoints

## Training

### Train V1 (Fixed Position, Fast)
```bash
python BasketBallShooterV1.py
```
- Trains for 30,000 timesteps at x=250
- Logs to: `./basketball_shooter_logs/`
- Model saved: `basketball_shooter_fixed_x250`

### Train V2 (Variable Position, Full Curriculum-Free)
```bash
python BasketBallShooterV2.py
```
- Trains for 1,500,000 timesteps on full range (x: 100–400)
- Logs to: `./tensorboard/`
- Model saved: `basketball_shooter_no_curriculum`

## Monitoring Training

### Real-time TensorBoard (V1)
```bash
tensorboard --logdir ./basketball_shooter_logs/
```
Open browser: `http://localhost:6006`

**V1 Training Results (Fixed x=250)**  
![V1 TensorBoard Logs](fixed_250_tensorboard.png)

### Real-time TensorBoard (V2)
```bash
tensorboard --logdir ./tensorboard/
```

**V2 Training Results (Cool Shots - Variable Position)**  
![V2 TensorBoard Logs](cool_shots_tensorboard.png)

### Metrics Logged
- Episode reward
- Success rate (shots made / total shots)
- Episode length
- Model loss and value function loss

## Video Generation

### Generate V1 Gameplay Video
```bash
python play_v1.py
```
- Output: `videos/bball_ppo_full_run.mp4`
- Runs 30 episodes, captures all frames at 24 FPS
- Displays: Episode result, cumulative success rate

### Generate V2 Gameplay Video
```bash
python play.py
```
- Adapts automatically to V2 model architecture
- Includes intermediate physics frames for smooth motion

## Environment Details

### Observation Space
- **V1**: `[ball_x, distance_to_hoop]` (normalized)
- **V2**: `[dx, dy]` relative to hoop center (normalized)

### Action Space (Both)
- `action[0]`: Angle (mapped from [-1, 1] to [20°, 80°])
- `action[1]`: Power (mapped from [-1, 1] to [10, 25] units)

### Rendering Modes
- `render_mode="human"`: Display window in real-time
- `render_mode="rgb_array"`: Return RGB frame as NumPy array (for video capture)
- `render_mode="no_render"`: No rendering (fastest training)

### Physics Constants
```python
WIDTH, HEIGHT = 1000, 700
HOOP_X, HOOP_Y = 800, 150
HOOP_RADIUS = 20
BALL_RADIUS = 8
GRAVITY = 0.3
```

### Reward Structure

#### V1
- `+100`: Successful shot (ball center within rim)
- `-10`: Missed shot

#### V2 (Enhanced)
- `+100`: Successful shot (trajectory passes within rim)
- Shaping bonus: Up to +50 for getting close
  - `shaping_bonus = max(0, 50 * (1.0 - closest_distance_to_hoop / 100.0))`
- `-0.01 * distance`: Distance penalty for misses

## Model Files

Saved models are stored as `.zip` archives:
- `basketball_shooter_fixed_x250.zip` → V1 trained model
- `basketball_shooter_no_curriculum.zip` → V2 trained model
- `bball_ppo.zip` → Alternative/previous model

Load a model:
```python
from stable_baselines3 import PPO

model = PPO.load("basketball_shooter_fixed_x250")
# or
model = PPO.load("basketball_shooter_no_curriculum")
```

## Comparison: V1 vs V2

| Aspect | V1 | V2 |
|--------|----|----|
| **Start Position** | Fixed (x=250) | Variable (x: 100–400) |
| **Timesteps** | 30,000 | 1,500,000 |
| **Scoring Logic** | Center-based | Pass-through + segment collision |
| **Reward Shaping** | Binary | Gradient (bonus for proximity) |
| **Use Case** | Quick baseline | Production/deployment |
| **Generalization** | Poor | Strong |

## Quick Start

1. **Train a model**:
   ```bash
   python BasketBallShooterV1.py  # or BasketBallShooterV2.py
   ```

2. **Monitor training**:
   ```bash
   tensorboard --logdir ./basketball_shooter_logs/  # or ./tensorboard/
   ```

3. **Generate gameplay video**:
   ```bash
   python play_v1.py  # or play.py
   ```

4. **View output**:
   - Video: `videos/bball_ppo_full_run.mp4`
   - Metrics: TensorBoard web UI

## Dependencies

```
pygame
gymnasium
stable-baselines3
numpy
opencv-python
tensorboard
tensorflow (for TensorBoard logging)
```

Install all:
```bash
pip install pygame gymnasium stable-baselines3 numpy opencv-python tensorboard tensorflow
```

## Troubleshooting

### TensorBoard not showing logs
- Ensure `tensorboard_log` path exists in PPO constructor
- Check log directory contains `.tfevents` files
- Restart TensorBoard if trained more after launch

### Video is black/empty
- Ensure model file exists and is loadable
- Verify `render_mode="rgb_array"` in environment
- Check OpenCV is installed: `pip install opencv-python`

### Model not improving
- Increase `total_timesteps` in `model.learn()`
- Adjust reward structure (shaping bonus in V2)
- Verify environment `check_env()` passes without errors

## License & Attribution

Built with:
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Gymnasium](https://gymnasium.farama.org/)
- [Pygame](https://www.pygame.org/)
