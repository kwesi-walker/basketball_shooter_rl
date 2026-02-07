import pygame
import math
import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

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
    
    def __init__(self, render_mode=None, phase=1, start_x_range=None):
        super().__init__()
        self.render_mode = render_mode
        self.screen = None
        self.clock = None
        self.font = None
        self.gravity = 0.3
        self.phase = phase
        self.start_x_range = start_x_range or (250, 250) if phase == 1 else (100, 400)
        
        # Action space: [angle (20-80 degrees), power (10-25)]
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)

        # Observation space: [dx, dy] normalized relative to hoop
        self.observation_space = spaces.Box(low=np.array([-1.0, -1.0], dtype=np.float32), 
                                             high=np.array([1.0, 1.0], dtype=np.float32), 
                                             dtype=np.float32)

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
        self.was_above_hoop = False
        self.closest_distance_to_hoop = float('inf')
        
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_shot()
        return self._get_observation(), {}
        
    
    def _get_observation(self):
        dx = HOOP_X - self.ball_x
        dy = self.ball_y - HOOP_Y
        dx /= WIDTH
        dy /= HEIGHT
        return np.array([dx, dy], dtype=np.float32)
    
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
        distance = math.sqrt((self.ball_x - HOOP_X)**2 + (self.ball_y - HOOP_Y)**2)

        while not self.shot_complete:
            # remember previous position for segment-based scoring test
            prev_x, prev_y = self.ball_x, self.ball_y

            self.vy += self.gravity
            self.ball_x += self.vx
            self.ball_y += self.vy

            # distance from hoop center to current ball center
            distance = math.hypot(self.ball_x - HOOP_X, self.ball_y - HOOP_Y)

            self.trajectory.append( (int(self.ball_x), int(self.ball_y)) )
            self.frame_count += 1

            if self.ball_y > HEIGHT or self.ball_x > WIDTH or self.frame_count > 400:
                self.shot_complete = True
                break

            # Track if ball went above hoop at any point (detect when current
            # position is above the hoop or the segment just crossed it)
            if self.ball_y < HOOP_Y or (prev_y >= HOOP_Y and self.ball_y < HOOP_Y):
                self.was_above_hoop = True

            # Track closest distance to hoop for shaping rewards
            self.closest_distance_to_hoop = min(self.closest_distance_to_hoop, distance)

            # When ball passes downwards through the hoop plane, test whether
            # the path segment from prev -> current actually goes through
            # the rim area. Use hoop radius (allows ball to pass through cleanly)
            if self.was_above_hoop and self.vy > 0 and self.ball_y >= HOOP_Y:
                # compute closest distance from hoop center to segment prev->current
                dx = self.ball_x - prev_x
                dy = self.ball_y - prev_y
                seg_len2 = dx*dx + dy*dy
                if seg_len2 == 0:
                    closest_x, closest_y = prev_x, prev_y
                else:
                    t = ( (HOOP_X - prev_x)*dx + (HOOP_Y - prev_y)*dy ) / seg_len2
                    t = max(0.0, min(1.0, t))
                    closest_x = prev_x + t*dx
                    closest_y = prev_y + t*dy

                closest_dist = math.hypot(closest_x - HOOP_X, closest_y - HOOP_Y)
                # Loosen to just HOOP_RADIUS for more lenient scoring
                if closest_dist < HOOP_RADIUS:
                    self.scored = True
                    self.score += 1
                    self.shot_complete = True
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

        if self.scored:
            reward = 100
        else:
            # Shaping reward: give credit for getting close to hoop
            # Maximum shaping bonus of ~50 for being very close
            closest_distance_to_hoop = self.closest_distance_to_hoop
            if closest_distance_to_hoop < float('inf'):
                # Bonus decreases with distance: max 50 at distance 0, 0 at distance 100+
                shaping_bonus = max(0, 50 * (1.0 - closest_distance_to_hoop / 100.0))
                reward = -0.01 * distance + shaping_bonus
            else:
                reward = -0.01 * distance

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
    env = BasketballShooterEnv(phase=2, start_x_range=(100, 400))
    check_env(env)

    vec_env = make_vec_env(
        lambda: BasketballShooterEnv(
            phase=2,
            start_x_range=(100, 400)
        ),
        n_envs=8,
        wrapper_class=Monitor
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        tensorboard_log="./tensorboard/"
    )

    model.learn(
        total_timesteps=1_500_000,
        tb_log_name="no_curriculum"
    )

    model.save("bball_ppo")

    print("\nTraining complete.")
    print("tensorboard --logdir ./tensorboard/")

    env.close()