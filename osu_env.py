
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame # for visualization

from convert import load_osu_beatmap, generate_osu_beatmap
from osu_utils import ar_to_seconds, od_to_hitwindows


# TODO:
#  - [Lincoln] Notelock (see below)
#  - [Lincoln] 2 inputs keys (see below)
#  - [Anyone] Setup framework for hotswappable attributes




class OsuEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None, width=512, height=384, margin=64, max_objects=10):
        super().__init__()

        self.width = width
        self.height = height
        self.margin = margin
        self.max_objects = max_objects

        # Tentative action space: [cursor_x, cursor_y, click_action]
        # [ATTRIBUTE] self.attributes.action  NOTE: click_action may be adjusted via a humanization attribute from [0, 1] to [0, \infty) and be force-based, similar to humanized aim. The registered input would still be active exactly when the key is pressed in [0, 0.5]. I've not explained this well so ask me if you've got questions :D
        # TODO [Lincoln] click_action should be separated into click_action_L and click_action_R  (two input keys, corresponding to Mouse-LEFT and Mouse-RIGHT)
        self.action_space = spaces.Box(
            low=np.array([-margin, -margin, 0.0], dtype=np.float32),
            high=np.array([width+margin, height+margin, 1.0], dtype=np.float32),
            shape=(3,),
            dtype=np.float32
        )
        self.click_to_register = False
        self.click_held = False

        # Tentative observation space: [upcoming objects ... cursor state ... time]
        # [ATTRIBUTE] self.attributes.observation
        obs_dim = self.max_objects * 5 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.dt = 1.0 / 60.0

        self.map_params = {"hp":5.0, "cs":4.0, "od":8.0, "ar":8.0} # default values; generally overwritten
        self.approach_time = ar_to_seconds(self.map_params["ar"])
        self.error_window_300, self.error_window_100, self.error_window_50 = od_to_hitwindows(self.map_params["od"])

        self.cursor_pos = np.zeros(2, dtype=np.float32) # [ATTRIBUTE] NOTE: all action spaces should result in updates to self.cursor_pos in step(). However, they may need to track additional state/observation variables like momentum in order to perform these updates.
        self.current_time = 0.0
        self.current_accuracy = 100.0
        self.hit_objects = []

        # Pygame setup
        self.window = None
        self.clock = None
        if self.render_mode == "human":
            pygame.init()
            pygame.font.init()
            self.font = pygame.font.SysFont("Arial", 18)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_time = 0.0
        self.cursor_pos = np.array([self.width/2, self.height/2], dtype=np.float32)

        # If a beatmap file path is provided in options, load it. Otherwise, use random procedural generation.
        if options and "beatmap_path" in options:
            self.hit_objects, self.map_params = load_osu_beatmap(options["beatmap_path"], self.width, self.height)
        elif options and "beatmap_generation_options" in options:
            gen_options = options["beatmap_generation_options"]
            self.map_params = gen_options["map_params"]
            self.approach_time = ar_to_seconds(self.map_params["ar"])
            self.error_window_300, self.error_window_100, self.error_window_50 = od_to_hitwindows(self.map_params["od"])
            self.hit_objects = generate_osu_beatmap(
                width=self.width, height=self.height,
                notes=gen_options["notes"], bpm=gen_options["bpm"], cs=self.map_params["cs"],
                stream_scale=gen_options["stream_scale"], jump_scale=gen_options["jump_scale"]
            )
        else:
            self.hit_objects = generate_osu_beatmap(width=self.width, height=self.height, notes=33, bpm=80) # default map generation

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {}


    # [ATTRIBUTE] self.attributes.action
    # [ATTRIBUTE] self.attributes.observation
    # [ATTRIBUTE] self.attributes.reward
    def step(self, action):
        # [ATTRIBUTE] self.attributes.action
        target_x, target_y, click_val = action

        # [ATTRIBUTE] self.attributes.action.aim
        self.cursor_pos[0] = np.clip(target_x, -self.margin, self.width+self.margin)
        self.cursor_pos[1] = np.clip(target_y, -self.margin, self.height+self.margin)

        # [ATTRIBUTE] self.attributes.action.click  (NOTE: I think this should probably stay *roughly* as is. The main difference would be making an action space variable that feeds indirectly into click_val via step(), rather than click_val being from the action space directly)
        self.click_to_register = (click_val > 0.5) and not (self.click_held)
        self.click_held = (click_val > 0.5)

        self.current_time += self.dt

        # [ATTRIBUTE] NOTE: these statistics relate to how osu! judges your performance and scores your gameplay. These, or the object states themselves, may be useful for possible reward functions.
        reward = 0.0
        count_missed = 0 # state == 1
        count_300 = 0 # state == 2
        count_100 = 0 # state == 3
        count_50 = 0 # state == 4
        count_total = 0 # state in {1, 2, 3, 4}  (that is: missed, 300, 100, or 50)

        for obj in self.hit_objects:
            if obj["state"] != 0:
                count_total += 1
                if obj["state"] == 1:
                    count_missed += 1
                if obj["state"] == 2:
                    count_300 += 1
                elif obj["state"] == 3:
                    count_100 += 1
                elif obj["state"] == 4:
                    count_50 += 1
                continue

            time_diff = self.current_time - obj["time"]

            # TODO [Lincoln] Notelock (check osu!Lazer github)

            # Miss detection
            # [ATTRIBUTE] self.attributes.reward
            if time_diff > self.error_window_50: # MISS: waited too long
                obj["state"] = 1
                reward -= 1.0
                continue
            if abs(time_diff) > self.error_window_50 and self.click_to_register: # MISS: clicked too early (pseudo notelock)
                dist = np.linalg.norm(self.cursor_pos - np.array([obj["x"], obj["y"]]))
                if dist <= obj["radius"]:
                    self.click_to_register = False
                    obj["state"] = 1
                    reward -= 1.0
                    continue

            # Hit detection
            # [ATTRIBUTE] self.attributes.reward
            if abs(time_diff) <= self.error_window_50 and self.click_to_register:
                dist = np.linalg.norm(self.cursor_pos - np.array([obj["x"], obj["y"]]))
                if dist <= obj["radius"]:
                    self.click_to_register = False
                    if abs(time_diff) <= self.error_window_300:
                        obj["state"] = 2
                        reward += 3.0
                    elif abs(time_diff) <= self.error_window_100:
                        obj["state"] = 3
                        reward += 1.0
                    else:
                        obj["state"] = 4
                        reward += 0.5
                    break

        # Compute current accuracy
        if count_total > 0:
            self.current_accuracy = 100.0 * (300*count_300 + 100*count_100 + 50*count_50) / (300*count_total)
        else:
            self.current_accuracy = 100.0

        terminated = all(obj["state"] != 0 for obj in self.hit_objects) # TODO [Lincoln] tweak object state handling for efficiency
        truncated = False

        if self.render_mode == "human":
            self.render() # Render in real time

        return self._get_obs(), reward, terminated, truncated, {"time": self.current_time, "accuracy":self.current_accuracy}


    # [ATTRIBUTE] self.attributes.observation
    def _get_obs(self):
        upcoming = []
        for obj in self.hit_objects:
            if obj["state"] == 0 and self._is_rendered(obj):
                # [ATTRIBUTE] NOTE: Possibly by altering the return values of _is_rendered(), this may include additional information about the objects, such as how much of the object is obstructed by earlier objects with state 0
                upcoming.append(obj)
                if len(upcoming) >= self.max_objects:
                    break

        # Pad with dummy data if fewer than max_objects remain
        # [ATTRIBUTE] NOTE: There may be other methods of padding, possibly involving clearly distinct padding values (e.g. state = -1)
        while len(upcoming) < self.max_objects:
            upcoming.append({"x": 0.0, "y": 0.0, "time": 999.0, "radius": 0.0, "state": 0})

        obs_list = []
        # [ATTRIBUTE] NOTE: Can apply Gaussian noise to obj x and y here. May be applicable to time_delta as well, though I suspect there may be some complications with self-consistency across nearby timesteps.
        for obj in upcoming:
            time_delta = obj["time"] - self.current_time
            obs_list.extend([obj["x"], obj["y"], time_delta, obj["radius"], float(obj["state"])])

        # Append cursor position and current clock time
        # [ATTRIBUTE] NOTE: Can apply Gaussian noise to cursor_pos here
        obs_list.extend([self.cursor_pos[0], self.cursor_pos[1], self.current_time])

        observation = np.array(obs_list, dtype=np.float32)
        return observation


    # [ATTRIBUTE] self.attributes.observation (?)
    def _is_rendered(self, obj):
        # [ATTRIBUTE] NOTE: this function may be adjusted to return other rendering/visibility statistics, like opacity and render type (hitobject vs. hit effect, etc.)
        return - (0.3 + self.error_window_50) < obj["time"] - self.current_time < self.approach_time


    def render(self):
        if self.render_mode is None:
            return None

        color_bg                = (20, 20, 30) # gray; dark
        color_playfield_border  = (200, 200, 200) # gray; light
        color_cursor_fill       = (255, 255, 255) # white
        color_cursor_outline    = (255, 0, 128) # pink; dark
        color_hit_circle        = (255, 100, 100) # red; light
        color_hit_circle_missed = (255, 200, 50) # orange; light
        color_hit_circle_border = (255, 255, 255) # white
        color_approach_circle   = (200, 200, 200) # gray; light
        color_hit_300           = (50, 200, 50) # green
        color_hit_100           = (50, 140, 210) # blue
        color_hit_50            = (210, 130, 30) # orange
        color_miss              = (150, 50, 50) # red; dark

        canvas = pygame.Surface((self.width+2*self.margin, self.height+2*self.margin))
        canvas.fill(color_bg)

        # Draw playfield border
        pygame.draw.polygon(canvas, color_playfield_border, ((self.margin, self.margin), (self.margin+self.width, self.margin), (self.margin+self.width, self.margin+self.height), (self.margin, self.margin+self.height)), 2)

        # Draw hit objects
        to_render = []
        num_upcoming = 0
        for obj in self.hit_objects:
            if self._is_rendered(obj):
                to_render.append(obj)
                if obj["state"] == 0:
                    num_upcoming += 1
                if num_upcoming >= self.max_objects:
                    break
        to_render.reverse()

        for obj in to_render:
            if obj["state"] == 0: # upcoming
                time_to_hit = obj["time"] - self.current_time
                if time_to_hit > 0:
                    color = color_hit_circle
                    approach_circle_radius = int(obj["radius"] + max(0, time_to_hit) * 60)
                    pygame.draw.circle(canvas, color_approach_circle, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), approach_circle_radius, 2)
                else:
                    color = color_hit_circle_missed
                pygame.draw.circle(canvas, color, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), int(obj["radius"]))
                pygame.draw.circle(canvas, color_hit_circle_border, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), int(obj["radius"]), 2)
            elif obj["state"] in (2, 3, 4): # hit
                color = color_hit_300 if obj["state"]==2 else (color_hit_100 if obj["state"]==3 else color_hit_50)
                pygame.draw.circle(canvas, color, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), 8, 4)
            elif obj["state"] == 1: # missed
                pygame.draw.circle(canvas, color_miss, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), 6)

        # Draw cursor
        pygame.draw.circle(canvas, color_cursor_fill, (int(self.cursor_pos[0]+self.margin), int(self.cursor_pos[1]+self.margin)), 8)
        pygame.draw.circle(canvas, color_cursor_outline, (int(self.cursor_pos[0]+self.margin), int(self.cursor_pos[1]+self.margin)), 8, 2)

        # Render stats
        if hasattr(self, "font"):
            text_surface = self.font.render(f"Time: {self.current_time:.2f}s", True, (200, 200, 200))
            canvas.blit(text_surface, (10, 10))
            text_surface = self.font.render(f"Accuracy: {self.current_accuracy:.2f}%", True, (200, 200, 200))
            canvas.blit(text_surface, (10, 10+self.font.get_linesize()))

        if self.render_mode == "human": # display with pygame
            if self.window is None:
                pygame.display.init()
                self.window = pygame.display.set_mode((self.width+2*self.margin, self.height+2*self.margin))
            if self.clock is None:
                self.clock = pygame.time.Clock()

            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            return None

        elif self.render_mode == "rgb_array": # return pixel array
            return np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))


    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()