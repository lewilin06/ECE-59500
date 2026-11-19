
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame # for visualization

from convert import load_osu_beatmap, generate_osu_beatmap
from osu_utils import ar_to_seconds, od_to_hitwindows
from math_utils import clamp, get_angle
from render_utils import draw_circle_alpha


# TODO:
#  - [Lincoln] Notelock (see below)
#  - [Lincoln] Object stacking
#  - [Lincoln] 2 inputs keys (see below)
#  - [Anyone] Setup framework for hotswappable attributes
#  - [Lincoln] Sliders (slider path; tick positions along path; hit mechanics of slider ticks)




class OsuEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, render_mode=None, width=512, height=384, margin=92, max_objects=10):
        super().__init__()

        # TODO [Lincoln] [constant_angle_nerf] REMOVE
        self.flag_object_state_change = None
        self.constant_angle_nerf_factor = 0.0
        self.max_constant_angle_nerf_factor = 1.0
        self.constant_angle_nerf_momentum = 0.7
        self.constant_angle_nerf_similarity_exp = 4.0
        self.prev_pos = None
        self.prev_dir = None
        self.prev_angle = None
        self.cur_pos = None
        self.cur_dir = None
        self.cur_angle = None

        self.width = width
        self.height = height
        self.margin = margin
        self.max_objects = max_objects

        # Tentative action space: [cursor_x, cursor_y, click_action_L, click_action_R]
        # [ATTRIBUTE] self.attributes.action  NOTE: click_action(s) may be adjusted via a humanization attribute from [0, 1] to (-\infty, 1] and be force-based, similar to humanized aim. The registered input would still be active exactly when the key is pressed in [0, 0.5]. I've not explained this well so ask me if you've got questions :D
        self.action_space = spaces.Box(
            low=np.array([-margin, -margin, 0.0, 0.0], dtype=np.float32),
            high=np.array([width+margin, height+margin, 1.0, 1.0], dtype=np.float32),
            shape=(4,),
            dtype=np.float32
        )
        self.click_val = {'L':0.0, 'R':0.0}
        self.click_to_register = {'L':False, 'R':False}
        self.click_held = {'L':False, 'R':False}

        # Tentative observation space: [upcoming objects ... cursor state ... time]
        # [ATTRIBUTE] self.attributes.observation
        obs_dim = self.max_objects * 5 + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.dt = 1/60.0  # default: 60fps
        self.timewarp = 1.0  # default: 1.0x

        self.map_params = {"hp":5.0, "cs":4.0, "od":8.0, "ar":8.0} # default values; generally overwritten
        self.approach_time = ar_to_seconds(self.map_params["ar"])
        self.error_window_300, self.error_window_100, self.error_window_50 = od_to_hitwindows(self.map_params["od"])
        # TODO [Lincoln] Line 19 in https://github.com/ppy/osu/blob/master/osu.Game.Rulesets.Osu/Scoring/OsuHitWindows.cs

        self.cursor_pos = np.zeros(2, dtype=np.float32) # [ATTRIBUTE] NOTE: all action spaces should result in updates to self.cursor_pos in step(). However, they may need to track additional state/observation variables like momentum in order to perform these updates.
        self.current_time = 0.0
        self.current_timestep = 0
        self.current_accuracy = 100.0
        self.hit_objects = []  # TODO [Lincoln] split into prerender, prehit, posthit, and postrender for efficiency
        self.replay = None

        self.count_missed = 0
        self.count_300 = 0
        self.count_100 = 0
        self.count_50 = 0
        self.count_total = 0

        # Pygame setup
        self.window = None
        self.clock = None
        if self.render_mode == "human":
            pygame.init()
            pygame.font.init()
            self.font = pygame.font.SysFont("Arial", 18)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # TODO [Lincoln] [constant_angle_nerf] REMOVE
        self.flag_object_state_change = False
        self.constant_angle_nerf_factor = 0.0
        self.prev_pos = None
        self.prev_dir = None
        self.prev_angle = None
        self.cur_pos = None
        self.cur_dir = None
        self.cur_angle = None

        self.current_time = 0.0
        self.current_timestep = 0
        self.cursor_pos = np.array([self.width/2, self.height/2], dtype=np.float32)
        self.click_val['L'], self.click_val['R'] = (0.0, 0.0)

        self.count_missed = 0
        self.count_300 = 0
        self.count_100 = 0
        self.count_50 = 0
        self.count_total = 0

        # If a beatmap file path is provided in options, load it. Otherwise, use random procedural generation.
        if options and "beatmap_path" in options:
            self.hit_objects, self.map_params = load_osu_beatmap(options["beatmap_path"], self.width, self.height)
            self.approach_time = ar_to_seconds(self.map_params["ar"])
            self.error_window_300, self.error_window_100, self.error_window_50 = od_to_hitwindows(self.map_params["od"])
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

        if options and "replay" in options:
            self.replay = options["replay"]

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {}


    # [ATTRIBUTE] self.attributes.action
    # [ATTRIBUTE] self.attributes.observation
    # [ATTRIBUTE] self.attributes.reward
    def step(self, action):

        # [ATTRIBUTE] self.attributes.action
        target_x, target_y, self.click_val['L'], self.click_val['R'] = action

        # [ATTRIBUTE] self.attributes.action.aim
        self.cursor_pos[0] = np.clip(target_x, -self.margin, self.width+self.margin)
        self.cursor_pos[1] = np.clip(target_y, -self.margin, self.height+self.margin)

        # [ATTRIBUTE] self.attributes.action.click  (NOTE: I think this should probably stay *roughly* as is. The main difference would be making an action space variable that feeds indirectly into click_val via step(), rather than click_val being from the action space directly)
        self.click_to_register['L'] = (self.click_val['L'] > 0.5) and not (self.click_held['L'])
        self.click_to_register['R'] = (self.click_val['R'] > 0.5) and not (self.click_held['R'])
        self.click_held['L'] = (self.click_val['L'] > 0.5)
        self.click_held['R'] = (self.click_val['R'] > 0.5)
        click_to_register = np.array(list(self.click_to_register.values()), dtype=bool).any()

        if self.replay:
            self.dt = self.replay[self.current_timestep]['time_delta']
            self.current_time += self.dt
        else:
            self.current_time += self.dt * self.timewarp

        # [ATTRIBUTE] NOTE: these statistics relate to how osu! judges your performance and scores your gameplay. These, or the object states themselves, may be useful for possible reward functions.
        reward = 0.0
        self.count_missed = 0 # state == 1
        self.count_300 = 0 # state == 2
        self.count_100 = 0 # state == 3
        self.count_50 = 0 # state == 4
        self.count_total = 0 # state in {1, 2, 3, 4}  (that is: missed, 300, 100, or 50)

        for obj in self.hit_objects:
            if obj["state"] != 0:
                self.count_total += 1
                if obj["state"] == 1:
                    self.count_missed += 1
                if obj["state"] == 2:
                    self.count_300 += 1
                elif obj["state"] == 3:
                    self.count_100 += 1
                elif obj["state"] == 4:
                    self.count_50 += 1
                continue

            time_diff = self.current_time - obj["time"]

            # TODO [Lincoln] Notelock (check osu!Lazer github)

            # Miss detection
            # [ATTRIBUTE] self.attributes.reward
            if time_diff > self.error_window_50: # MISS: waited too long
                self.flag_object_state_change = True
                obj["state"] = 1
                reward -= 1.0
                continue
            if abs(time_diff) > self.error_window_50 and click_to_register: # MISS: clicked too early (pseudo notelock)
                self.flag_object_state_change = True
                click_to_register = False
                dist = np.linalg.norm(self.cursor_pos - np.array([obj["x"], obj["y"]]))
                if dist <= obj["radius"]:
                    obj["state"] = 1
                    reward -= 1.0
                    continue

            # Hit detection
            # [ATTRIBUTE] self.attributes.reward
            if abs(time_diff) <= self.error_window_50 and click_to_register:
                self.flag_object_state_change = True
                click_to_register = False
                dist = np.linalg.norm(self.cursor_pos - np.array([obj["x"], obj["y"]]))
                if dist <= obj["radius"]:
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

            # TODO [Lincoln] [constant_angle_nerf] REMOVE
            if self.flag_object_state_change:
                self.flag_object_state_change = False
                if True:
                    self.prev_pos = self.cur_pos
                    self.prev_dir = self.cur_dir
                    self.prev_angle = self.cur_angle
                    for i, ob in enumerate(self.hit_objects):
                        if ob["state"] == 0:
                            o = self.hit_objects[i-1]
                            self.cur_pos = (o["x"], o["y"])
                            if self.prev_pos:
                                #print(self.cur_pos, self.prev_pos)
                                self.cur_dir = get_angle(self.prev_pos[0], self.prev_pos[1], self.cur_pos[0], self.cur_pos[1]) % (2*np.pi)
                                if self.prev_dir:
                                    #print(self.cur_dir, self.prev_dir)
                                    self.cur_angle = (self.cur_dir-self.prev_dir) % (2*np.pi)
                                    if self.prev_angle:
                                        #print(self.cur_angle, self.prev_angle)
                                        angle_change = min(abs((self.cur_angle-self.prev_angle) % (2*np.pi)), abs((self.prev_angle-self.cur_angle) % (2*np.pi)))
                                        #print(angle_change/np.pi)
                                        angle_similarity = (1-angle_change/np.pi)**self.constant_angle_nerf_similarity_exp
                                        avg_angle_normalized = 2*abs(0.5-(self.cur_angle)/(2*np.pi))  # bad variable name..
                                        angle_readability = max(1.0*avg_angle_normalized**1.0, 0.6*(1-avg_angle_normalized)**2.0)
                                        #print(avg_angle_normalized)
                                        #print(angle_similarity, angle_readability)
                                        self.constant_angle_nerf_factor = (1-self.constant_angle_nerf_momentum)*self.max_constant_angle_nerf_factor*angle_similarity*angle_readability + (self.constant_angle_nerf_momentum)*self.constant_angle_nerf_factor
                                        #print(self.constant_angle_nerf_factor)
                                #print()
                            break
                else:
                    current = None
                    index = None
                    for k, o in enumerate(self.hit_objects):
                        if o["state"] == 0:
                            index = k-1
                            current = self.hit_objects[index]
                            index -= 1

                    minimum_angle_relevancy_time = 2.0
                    maximum_angle_relevancy_time = 0.2

                    constantAngleCount = 0.0
                    currentTimeGap = 0.0

                    loopObjPrev0 = current
                    loopObjPrev1 = None
                    loopObjPrev2 = None

                    while (currentTimeGap < minimum_angle_relevancy_time):

                        if (index < 0):
                            break
                        loopObj = self.hit_objects[index]

                        if (loopObj == None):
                            break

                        longIntervalFactor = 1 - clamp((loopObj.AdjustedDeltaTime - maximum_angle_relevancy_time) / (minimum_angle_relevancy_time - maximum_angle_relevancy_time), 0.0, 1.0)

                        # aaa this requires different handling :<


        # Count one click as registered
        for k in list(self.click_to_register.keys()):
            if self.click_to_register[k]:
                self.click_to_register[k] = False
                break

        # Compute current accuracy
        if self.count_total > 0:
            self.current_accuracy = 100.0 * (300*self.count_300 + 100*self.count_100 + 50*self.count_50) / (300*self.count_total)
        else:
            self.current_accuracy = 100.0

        terminated = all(obj["state"] != 0 for obj in self.hit_objects) # TODO [Lincoln] tweak object state handling for efficiency
        truncated = False

        if self.render_mode == "human":
            self.render() # Render in real time

        self.current_timestep += 1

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


    # [ATTRIBUTE] self.attributes.observation (for all of these rendering statistics)
    def _is_rendered(self, obj):
        return - (0.15 + self.error_window_50) < obj["time"] - self.current_time < self.approach_time

    def _get_opacity(self, obj):
        # TODO [Lincoln] Implement +HD (self.mods["hd"]) support for opacity calculation
        time_to_hit = obj["time"] - self.current_time
        hit_circle_opacity = clamp((self.approach_time - time_to_hit) / (2 / 3 * self.approach_time), 0.0, 1.0)
        approach_circle_opacity = clamp((self.approach_time - time_to_hit) / self.approach_time, 0.0, 1.0)
        opacity_dict = {
            "hit_circle" : hit_circle_opacity,
            "approach_circle" : approach_circle_opacity,
        }
        return opacity_dict

    def _get_visibility(self, obj, object_transparency_factor=0.8, approach_circle_visibility_factor=0.2):
        # Range: [0.0, 1.0],  where 0.0 is complete obstruction or 0% opacity and 1.0 is perfect visibility with no obstruction

        # Find the objects that may be obstructing one's view of obj
        obstructing = []
        for obstructing_obj in self.hit_objects:
            if (obstructing_obj["time"] < obj["time"]) and (obstructing_obj["state"] == 0):
                if (abs(obstructing_obj["x"]-obj["x"]) + abs(obstructing_obj["y"]-obj["y"])) < (obstructing_obj["radius"]+obj["radius"]):
                    obstructing.append(obstructing_obj)
        obstructing.reverse()

        # Draw full opacity, white hit objects
        r = obj["radius"]
        temp_canvas = pygame.Surface((r * 2, r * 2))
        temp_canvas.fill((0, 0, 0))
        for obstructing_obj in obstructing:
            dx = obstructing_obj["x"] - obj["x"]
            dy = obstructing_obj["y"] - obj["y"]
            # TODO [Lincoln] Assuming 100% opacity hit objects is not realistic... Also may want to consider approach circle
            #  -> tentative fix: object_transparency_factor & approach_circle_visibility_factor
            # TODO [Lincoln] Implement +HD (self.mods["hd"]) support for approach_circle_visibility_factor
            draw_circle_alpha(temp_canvas, (255, 255, 255), (r+dx, r+dy), obstructing_obj["radius"], alpha=object_transparency_factor*self._get_opacity(obstructing_obj)["hit_circle"])

        # Mask the canvas with the hit object shape
        mask = pygame.Surface((r * 2, r * 2))
        mask.fill((0, 0, 0))
        pygame.draw.circle(mask, (255, 255, 255), (r, r), r)
        temp_canvas.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)

        # Calculate the averaged visual obstruction
        max_pixel_value = sum(pygame.transform.average_color(mask)[0:3])/3
        total_pixel_value = sum(pygame.transform.average_color(temp_canvas)[0:3])/3
        obstruction = total_pixel_value/max_pixel_value

        # Calculate and return total visibility
        opacity = self._get_opacity(obj)
        # TODO [Lincoln] Better approach circle handling
        obj_visibility = object_transparency_factor*opacity["hit_circle"]*(1.0-obstruction)
        approach_circle_visibility = opacity["approach_circle"]
        visibility = (1-approach_circle_visibility_factor)*obj_visibility + (approach_circle_visibility_factor)*approach_circle_visibility
        return visibility



    def render(self):
        if self.render_mode is None:
            return None

        font_size = 0
        if hasattr(self, "font"):
            font_size = self.font.get_linesize()

        color_bg                = (20, 20, 30) # blue; dark; desaturated
        color_playfield_border  = (200, 200, 200) # gray; light
        color_info_display      = (200, 200, 200) # gray; light
        color_cursor_fill       = (255, 255, 255) # white
        color_cursor_outline    = (255, 0, 128) # pink; dark
        color_key_display       = (255, 255, 255) # white
        color_key_display_bg    = (70, 70, 100) # blue; desaturated
        color_hit_circle        = (255, 100, 100) # red; light
        color_hit_circle_border = (255, 255, 255) # white
        color_approach_circle   = (200, 200, 200) # gray; light
        color_hit_300           = (50, 200, 50) # green
        color_hit_100           = (50, 140, 210) # blue
        color_hit_50            = (210, 130, 30) # orange
        color_miss              = (190, 50, 50) # red

        canvas = pygame.Surface((self.width+2*self.margin, self.height+2*self.margin))
        canvas.fill(color_bg)

        # Draw playfield border
        pygame.draw.polygon(canvas, color_playfield_border, ((self.margin, self.margin), (self.margin+self.width, self.margin), (self.margin+self.width, self.margin+self.height), (self.margin, self.margin+self.height)), 2)

        # TODO [Lincoln] Look into smooth graphics with pygame.gfxdraw (to avoid missing pixels in composed geometry)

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
                hit_circle_opacity, approach_circle_opacity = list(self._get_opacity(obj).values())
                if time_to_hit > 0:
                    approach_circle_radius = int(obj["radius"] * (1 + 3*max(0, time_to_hit)/self.approach_time))
                    draw_circle_alpha(canvas, color_approach_circle, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), approach_circle_radius, int(approach_circle_radius/30)+1, alpha=approach_circle_opacity)
                draw_circle_alpha(canvas, color_hit_circle, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), int(obj["radius"])-int(0.08*obj["radius"]+1), alpha=0.75*hit_circle_opacity)
                draw_circle_alpha(canvas, color_hit_circle_border, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), int(obj["radius"]), int(0.08*obj["radius"]+1), alpha=hit_circle_opacity)
            elif obj["state"] in (2, 3, 4): # hit
                color = color_hit_300 if obj["state"]==2 else (color_hit_100 if obj["state"]==3 else color_hit_50)
                pygame.draw.circle(canvas, color, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), 8, 4)
            elif obj["state"] == 1: # missed
                pygame.draw.circle(canvas, color_miss, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), 6)

        # Draw cursor
        pygame.draw.circle(canvas, color_cursor_fill, (int(self.cursor_pos[0]+self.margin), int(self.cursor_pos[1]+self.margin)), 8)
        pygame.draw.circle(canvas, color_cursor_outline, (int(self.cursor_pos[0]+self.margin), int(self.cursor_pos[1]+self.margin)), 8, 2)

        # Draw keypress display
        c = (self.width + 2*self.margin) / 2  # centering
        s = 30  # size
        d = s + 20  # distance
        if self.click_held['L']:
            pygame.draw.polygon(
                canvas, color_key_display_bg,
                ((c - s/2 - d/2, self.margin/2 - s/2), (c + s/2 - d/2, self.margin/2 - s/2),
                (c + s/2 - d/2, self.margin/2 + s/2), (c - s/2 - d/2, self.margin/2 + s/2)))
            pygame.draw.polygon(
                canvas, color_key_display,
                ((c - s/2 - d/2, self.margin/2 - s/2), (c + s/2 - d/2, self.margin/2 - s/2),
                (c + s/2 - d/2, self.margin/2 + s/2), (c - s/2 - d/2, self.margin/2 + s/2)), 2)
            if hasattr(self, "font"):
                text_surface = self.font.render(f"L", True, color_key_display)
                canvas.blit(text_surface, (c - d/2 - 0.17*font_size, self.margin/2 - 0.45*font_size))
        if self.click_held['R']:
            pygame.draw.polygon(
                canvas, color_key_display_bg,
                ((c - s/2 + d/2, self.margin/2 - s/2), (c + s/2 + d/2, self.margin/2 - s/2),
                (c + s/2 + d/2, self.margin/2 + s/2), (c - s/2 + d/2, self.margin/2 + s/2)))
            pygame.draw.polygon(
                canvas, color_key_display,
                ((c - s/2 + d/2, self.margin/2 - s/2), (c + s/2 + d/2, self.margin/2 - s/2),
                (c + s/2 + d/2, self.margin/2 + s/2), (c - s/2 + d/2, self.margin/2 + s/2)), 2)
            if hasattr(self, "font"):
                text_surface = self.font.render(f"R", True, color_key_display)
                canvas.blit(text_surface, (c + d/2 - 0.19*font_size, self.margin/2 - 0.45*font_size))

        # Render stats
        if hasattr(self, "font"):
            info_display_text = [
                    f"Time: {self.current_time:.2f}s",
                    f"Accuracy: {self.current_accuracy:.2f}%",
                    f"300x{self.count_300:n}",
                    f"100x{self.count_100:n}",
                    f"50x{self.count_50:n}",
                    f"MISSx{self.count_missed:n}",
                    f"{self.constant_angle_nerf_factor:.3f}", # TODO [Lincoln] [constant_angle_nerf] REMOVE
                ]
            for k_lines, text in enumerate(info_display_text):
                text_surface = self.font.render(text, True, color_info_display)
                canvas.blit(text_surface, (10, 10+k_lines*font_size))

        if self.render_mode == "human": # display with pygame
            if self.window is None:
                pygame.display.init()
                self.window = pygame.display.set_mode((self.width+2*self.margin, self.height+2*self.margin))
            if self.clock is None:
                self.clock = pygame.time.Clock()

            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.flip()
            framerate = 1000.0
            if self.dt != 0:
                if self.replay:
                    framerate = self.timewarp/self.dt
                else:
                    framerate = 1/self.dt
            self.clock.tick(framerate) # render frame of near-zero length
            return None

        elif self.render_mode == "rgb_array": # return pixel array
            return np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))


    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()