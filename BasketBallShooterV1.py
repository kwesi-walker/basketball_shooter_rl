import pygame
import math
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.env_checker import check_env

# Initialize Pygame
pygame.init()

# Constants
WIDTH, HEIGHT = 1000, 700
FPS = 60
BALL_RADIUS = 8
HOOP_X, HOOP_Y = 800, 150
HOOP_RADIUS = 20

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
ORANGE = (255, 165, 0)
BROWN = (139, 69, 19)
GREEN = (34, 139, 34)

class BasketballShooterEnv(gym.Env):
    metadata = {"render_modes": ["human", "no_render"], "render_fps": FPS}
    
    def __init__(self, render_mode=None, start_x_range=None):
        super().__init__()
        self.render_mode = render_mode
        self.screen = None
        self.clock = None
        self.font = None
        self.gravity = 0.3
        self.start_x_range = start_x_range or (250, 250)
        
        # Action space: [angle (20-80 degrees), power (10-25)]
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)

        # Observation space: [ball_x (0-WIDTH), distance_to_hoop (0-diagonal of screen)]
        #max_distance = math.sqrt(WIDTH**2 + HEIGHT**2)
        self.observation_space = spaces.Box(low=0, high=1500, shape=(2,), dtype=np.float32)

        self.score = 0
        
    def reset_shot(self, angle=None, power=None):
        self.start_x = random.randint(self.start_x_range[0], self.start_x_range[1])
        self.start_y = HEIGHT - 100

        self.ball_x = self.start_x
        self.ball_y = self.start_y
                
        self.trajectory = [(self.ball_x, self.ball_y)]

        self.shot_complete = False
        self.scored = False
        self.frame_count = 0
        
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_shot()
        return self._get_observation(), {}
        
    
    def _get_observation(self):
        distance = math.sqrt((self.ball_x - HOOP_X)**2 + (self.ball_y - HOOP_Y)**2)
        return np.array([float(self.ball_x), distance], dtype=np.float32)
    
    def step(self, action):
        self.angle = np.interp(action[0], [-1, 1], [20, 80])
        self.power = np.interp(action[1], [-1, 1], [10, 25])  

        angle_rad = math.radians(self.angle)
        self.vx = self.power * math.cos(angle_rad)
        self.vy = -self.power * math.sin(angle_rad)

        terminated = False
        truncated = False
        reward = 0

        self.max_ball_y = self.start_y

        while not self.shot_complete:
            self.vy += self.gravity
            self.ball_x += self.vx
            self.ball_y += self.vy
            
            distance = math.sqrt((self.ball_x - HOOP_X)**2 + (self.ball_y - HOOP_Y)**2)

            self.trajectory.append( (int(self.ball_x), int(self.ball_y)) )
            self.frame_count += 1
            
            if self.ball_y > HEIGHT or self.ball_x > WIDTH or self.frame_count > 400:
                self.shot_complete = True
                break
            
            if self.ball_y <= HOOP_Y and not self.scored:
                distance = math.sqrt((self.ball_x - HOOP_X)**2 + (self.ball_y - HOOP_Y)**2)
                if distance < HOOP_RADIUS:
                    self.scored = True
                    self.score += 1
                    reward = 100 
                    self.shot_complete = True
                    break
            
            if self.ball_y < HOOP_Y - 50 and self.ball_x > HOOP_X - 50:
                self.shot_complete = True
                reward = -10
                break

            if self.render_mode == "human":
                self.render()
            elif self.render_mode == "rgb_array":
                # capture intermediate rgb frames for playback
                frame = self.render()
                if frame is not None:
                    if not hasattr(self, "_last_frames"):
                        self._last_frames = []
                    self._last_frames.append(frame)

        if not self.scored and self.shot_complete:
            reward = -10

        terminated = self.shot_complete
                
        ret = self._get_observation(), reward, terminated, truncated, {}
        return ret
    
    def render(self):
        # Prepare drawing target: either the display surface (human) or a
        # temporary surface (rgb_array). Return a numpy frame for rgb_array.
        target_surface = None

        if self.render_mode == "human":
            if self.screen is None:
                self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
                pygame.display.set_caption("Basketball Shooter AI")
                self.clock = pygame.time.Clock()
                self.font = pygame.font.Font(None, 36)
            target_surface = self.screen
        else:
            # rgb_array or other non-human modes: draw to off-screen surface
            if self.font is None:
                # create a font object for text rendering even if not showing
                self.font = pygame.font.Font(None, 36)
            target_surface = pygame.Surface((WIDTH, HEIGHT))

        # Drawing (same for both surfaces)
        target_surface.fill(GREEN)
        pygame.draw.rect(target_surface, BROWN, (0, HEIGHT - 50, WIDTH, 50))
        pygame.draw.circle(target_surface, RED, (HOOP_X, HOOP_Y), HOOP_RADIUS, 3)
        pygame.draw.line(target_surface, BROWN, (HOOP_X - 30, HOOP_Y - 50), (HOOP_X - 20, HOOP_Y), 3)
        pygame.draw.line(target_surface, BROWN, (HOOP_X + 30, HOOP_Y - 50), (HOOP_X + 20, HOOP_Y), 3)
        
        if len(self.trajectory) > 1:
            pygame.draw.lines(target_surface, WHITE, False, self.trajectory, 1)
        
        pygame.draw.circle(target_surface, ORANGE, (int(self.ball_x), int(self.ball_y)), BALL_RADIUS)
        
        status = "SCORED!" if self.scored else "MISSED!" if self.shot_complete else "SHOOTING..."
        status_color = (0, 255, 0) if self.scored else RED if self.shot_complete else WHITE
        
        status_text = self.font.render(status, True, status_color)
        score_text = self.font.render(f"Score: {self.score}", True, WHITE)
        
        target_surface.blit(status_text, (20, 20))
        target_surface.blit(score_text, (20, 60))
        
        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(FPS)
            pygame.event.pump()
            return None
        else:
            # Return RGB array with shape (H, W, 3)
            arr = pygame.surfarray.array3d(target_surface)
            arr = np.transpose(arr, (1, 0, 2))
            return arr
    
    def close(self):
        if self.screen is not None:
            pygame.quit()

if __name__ == "__main__":
    # Train PPO agent from fixed position x=250 for 30,000 timesteps
    print("\n" + "="*60)
    print("TRAINING: Fixed Position (x=250)")
    print("Total timesteps: 30,000")
    print("="*60 + "\n")
    
    env = BasketballShooterEnv(start_x_range=(250, 250))
    check_env(env)

    vec_env = make_vec_env(
        lambda: BasketballShooterEnv(start_x_range=(250, 250)),
        n_envs=4
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        tensorboard_log="./basketball_shooter_logs/"
    )
    
    model.learn(
        total_timesteps=30000,
        tb_log_name="fixed_x250"
    )

    model.save("basketball_shooter_fixed_x250")
    
    print("\n" + "="*60)
    print("Training complete!")
    print("Model saved as: basketball_shooter_fixed_x250")
    print("\nView TensorBoard logs with:")
    print("tensorboard --logdir ./basketball_shooter_logs/")
    print("="*60 + "\n")
    
    env.close()

    