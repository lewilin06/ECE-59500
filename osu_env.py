
import gymnasium as gym
from gymnasium import spaces
from gymnasium.spaces.utils import flatten_space,unflatten
import numpy as np
import pygame # for visualization

from collections import deque
from typing import Any

from attributes import attributes as attr
from convert import load_osu_beatmap, generate_osu_beatmap
from utils.osu_utils import ar_to_seconds, od_to_hitwindows
from utils.math_utils import clamp
from utils.render_utils import draw_circle_alpha, is_rendered


# TODO:
#  - [Lincoln] Notelock (see below)
#  - [Lincoln] Object stacking
#  - [Lincoln] Sliders (slider path; tick positions along path; hit mechanics of slider ticks)




class OsuEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]} # may be reworked
    state_to_hit_type = {0:"UPCOMING", 1:"MISS", 2:"300", 3:"100", 4:"50", -1:"PLACEHOLDER/PADDING"} # may be reworked

    def __init__(self, render_mode=None, width=512, height=384, margin=92, max_objects=10, a_max=50000, v_max=5000, friction=0.5, sigma_m=0.05):
        super().__init__()

        self.width = width
        self.height = height
        self.margin = margin
        self.max_objects = max_objects

        ## Rendering settings:
        self.render_300s = True  # NOTE: Change to false if hit judgments clutter the playfield too much
        self.render_internal_model = False  # Overlays observations on top of the existing render
        self.render_internal_model_ignore_invalid = True  # Ignores padding objects
        self.render_internal_model_opacity = 0.3

        self.internal_model = None
        self.current_observation_noise_object_position = None

        # Agent takes [self.reaction_time] seconds to notice the object, then an additional [self.focus_time] seconds to fully draw their focus to it.
        self.reaction_time = 0.200  #in seconds
        self.focus_time = 0.350  #time in seconds after reaction time
        self.focus_window = 20.0
        self.distance_focus_weight = 0.1  # NOTE: This is used differently now!!

        self.rng = np.random.default_rng()

        if attr.action.aim.space == "acceleration":
            self.a_max = a_max
            self.v_max = v_max
            self.friction = friction
        if attr.action.aim.noise.type == "gaussian":
            self.sigma_m = sigma_m

        self.time_delta_max = 5.0

        # [ATTRIBUTE] self.attributes.action
        generic_click_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)  # assumes one bounded action per dimension (1D) per key (2 keys) (can be position, velocity, acceleration, etc.)
        action_space_click_list = {
            "position":generic_click_space,  # [keyL, keyR], where a key is valued 1.0 when fully pressed, 0.0 when not pressed at all, and goes negative if the agent's finger is above the key
            "velocity":generic_click_space,  # [d[keyL]/dt, d[keyR]/dt]
            "acceleration":generic_click_space,  # [d^2[keyL]/dt^2, d^2[keyR]/dt^2]
        }
        generic_aim_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)  # assumes one bounded action per dimension (2D) (can be position, velocity, acceleration, etc.)
        action_space_aim_list = {
            "position":generic_aim_space,  # [cursor_x, cursor_y]
            "velocity":generic_aim_space,  # [d[cursor_x]/dt, d[cursor_y]/dt]
            "acceleration":generic_aim_space,  # [d^2[cursor_x]/dt^2, d^2[cursor_y]/dt^2]
        }

        # Build the combined action space
        space_dictionary = {
            "aim" : action_space_aim_list[attr.action.aim.space]
        }
        override = False  # include clicks in the action space even if they're not used
        if override or attr.action.click.automated != "auto_click":
            space_dictionary["click"] = action_space_click_list[attr.action.click.space]
        action_space = spaces.Dict(space_dictionary)

        self.orig_action_space = action_space
        self.action_space = flatten_space(self.orig_action_space)

        self.keys = ['L', 'R']
        self.actuation_point = {'L':0.5, 'R':0.5}  # the point at which each key transitions between active and not active
        self.click_val = {'L':0.0, 'R':0.0}
        self.click_to_register = {'L':False, 'R':False}
        self.click_held = {'L':False, 'R':False}

        # Tentative observation space: [upcoming objects ... cursor state ... time]
        # [ATTRIBUTE] self.attributes.observation
        obs_dim = None
        match attr.action.aim.space:
            case "acceleration":
                obs_dim = self.max_objects * 5 + 2
                if attr.observation.object_position == "absolute":
                    obs_dim += 2
            case "position":
                obs_dim = self.max_objects * 5 + 2
            case _:
                Exception("Unknown action space type:", attr.action.aim.space)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.render_mode = render_mode
        self.dt = 1/60.0  # default: 60fps
        self.timewarp = 1.0  # default: 1.0x
        self.dt *= self.timewarp

        self.map_params = {"hp":5.0, "cs":4.0, "od":8.0, "ar":8.0}  # default values; generally overwritten
        self.approach_time = ar_to_seconds(self.map_params["ar"])
        self.judgement_visibility_time = 0.5
        self.error_window_300, self.error_window_100, self.error_window_50 = od_to_hitwindows(self.map_params["od"])

        self.cursor_pos = np.zeros(2, dtype=np.float32) # [ATTRIBUTE] NOTE: all action spaces should result in updates to self.cursor_pos in step(). However, they may need to track additional state/observation variables like momentum in order to perform these updates.
        self.cursor_velocity = np.zeros(2, dtype=np.float32) #Added from zain
        self.cursor_trail_fadetime = 0.25
        self.cursor_trail_length = int(100*self.cursor_trail_fadetime)
        self.agent_history = []
        self.current_time = 0.0
        self.current_timestep = 0
        self.current_accuracy = 100.0
        self.hit_objects:list[dict] = []  # each hit object has: "x", "y", "time", "radius", "state"
        self.hit_object_splits = {"postrender": 0, "posthit": 0, "prehit": 0, "prerender": 0, "end": None}  # indices defining splits of the self.hit_objects array
        self.replay = None

        self.count_missed = 0
        self.count_300 = 0
        self.count_100 = 0
        self.count_50 = 0
        self.count_total = 0

        # [ATTRIBUTE] self.attributes.reward
        self.total_reward = 0.0
        self.reward_params = {  # NOTE: weights are not necessarily representative of the true relative weight each factor is given in the final reward value
            "hit_results_weight": 1.0,
            "hit_results_values": [None, -5.0, +10.0, +1.0, 0.0],  # state 2 should always give +1.0 reward (adjust further via "hit_results_weight")
            "distance_weight": 0.2,
            "distance_time_cutoff": 0.3,  # [0.0, 1.0)
            "distance_time_dependence": 15.0,
            "extra_click_weight": 0.0,
        }

        # Pygame setup
        self.window = None
        self.clock = None
        if self.render_mode in ("human", "rgb_array"):
            pygame.init()
            pygame.font.init()
            self.font = pygame.font.SysFont("Arial", 18)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_time = 0.0
        self.current_timestep = 0
        self.cursor_pos = np.array([self.width/2, self.height/2], dtype=np.float32)
        self.cursor_velocity = np.zeros(2, dtype=np.float32) #Added from zain
        self.click_val['L'], self.click_val['R'] = (0.0, 0.0)

        self.count_missed = 0
        self.count_300 = 0
        self.count_100 = 0
        self.count_50 = 0
        self.count_total = 0

        self.total_reward = 0.0

        # If a beatmap file path is provided in options, load it. Otherwise, use random procedural generation.
        if options and "beatmap_path" in options:
            self.hit_objects, self.map_params = load_osu_beatmap(options["beatmap_path"], self.width, self.height)
            self.map_params["ar"] = 8
            self.approach_time = ar_to_seconds(self.map_params["ar"])
            self.error_window_300, self.error_window_100, self.error_window_50 = od_to_hitwindows(self.map_params["od"])
        elif options and "beatmap_generation_options" in options:  # assumes *all* options are provided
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
            notes = self.rng.integers(low=10,high=100)
            notes = 50  #hardcoding to 50 for better reward understanding
            bpm = self.rng.integers(low=10,high=300)
            cs = self.rng.uniform(0,11)
            if True:
                rng = self.rng.uniform(0,1)
                if rng < 0.80:  # normal approach rate
                    self.map_params["ar"] = self.rng.uniform(8,10.5)
                elif rng < 0.95:  # low approach rate
                    self.map_params["ar"] = self.rng.uniform(0, 8)
                else:  # high approach rate
                    self.map_params["ar"] = self.rng.uniform(10.5, 11)
                self.approach_time = ar_to_seconds(self.map_params["ar"])
            self.hit_objects = generate_osu_beatmap(width=self.width, height=self.height, notes=notes, bpm=bpm,cs = cs) # default map generation
        self.hit_object_splits = {"postrender": 0, "posthit": 0, "prehit": 0, "prerender": 0, "end": len(self.hit_objects)}

        self.current_observation_noise_object_position = np.zeros((len(self.hit_objects), 2), dtype=np.float32)

        if options and "replay" in options:
            self.replay = options["replay"]
        else:
            self.replay = None

        if self.render_mode == "human":
            self.render()
        elif self.render_mode == "rgb_array":
            rgb_frame = self.render()
            # TODO use to build and save a video file

        return self._get_obs(), {}

    #this will clip the vector to a maximum norm, which will limit acceleration or velocity
    def clip_norm(self, vector, max_norm):
        norm = np.linalg.norm(vector)
        if norm > max_norm:
            return vector * (max_norm / norm)
        return vector

    def normalize_position(self, x, y):
        scale = self.margin + max(self.width, self.height)/2
        offset_x, offset_y = self.width/2, self.height/2
        return (x - offset_x)/scale, (y - offset_y)/scale
    def unnormalize_position(self, x, y):
        scale = self.margin + max(self.width, self.height)/2
        offset_x, offset_y = self.width/2, self.height/2
        return x*scale + offset_x, y*scale + offset_y

    def normalize_distance(self, dx, dy):
        scale = 2*self.margin + max(self.width, self.height)
        return dx/scale, dy/scale
    def unnormalize_distance(self, dx, dy):
        scale = 2*self.margin + max(self.width, self.height)
        return scale*dx, scale*dy

    def _update_agent_state(self, action):
        if self.replay:
            # get info from the replay event
            cursor_pos_x, cursor_pos_y, click_val_L, click_val_R = action

            # set environment values accordingly
            next_pos = np.array([cursor_pos_x, cursor_pos_y])
            self.cursor_pos = np.clip(next_pos, [-self.margin, -self.margin], [self.width + self.margin, self.height + self.margin])
            self.cursor_pos = self.cursor_pos.astype(np.float32)
            self.click_val['L'], self.click_val['R'] = (click_val_L, click_val_R)

            # ignore all attributes in attr.action
            return

        match attr.action.aim.space:
            case "position":
                # get info from the intended action
                intended_pos_x, intended_pos_y = self.unnormalize_position(action[0], action[1])

                # use intended positions directly
                next_pos = np.array([intended_pos_x, intended_pos_y])

                # clip to window bounds
                self.cursor_pos = np.clip(next_pos, [-self.margin, -self.margin], [self.width + self.margin, self.height + self.margin])  # update position and clip to playfield bounds
                self.cursor_pos = self.cursor_pos.astype(np.float32)

            case "acceleration":
                #receive informalized policy action output
                u = np.asarray(action, dtype=np.float32)

                # real-time time delta
                dt = self.dt/self.timewarp

                #calculate intended acceleration
                intended_acceleration = self.a_max * self.clip_norm(u, 1.0)  # scale to a_max

                #add motor noise
                motor_noise = self.np_random.normal(0, self.sigma_m * np.linalg.norm(intended_acceleration), size=2)
                actual_acceleration = self.clip_norm(intended_acceleration + motor_noise, self.a_max)

                #update velocity and position
                self.cursor_velocity = self.clip_norm(self.cursor_velocity * (1-self.friction)**dt + actual_acceleration * dt, self.v_max)  # update velocity with acceleration and clip to v_max

                next_pos = (self.cursor_pos + self.cursor_velocity * dt)
                self.cursor_pos = np.clip(next_pos, [-self.margin, -self.margin], [self.width+self.margin, self.height+self.margin])  # update position and clip to playfield bounds

                self.cursor_velocity[next_pos != self.cursor_pos] = 0.0  # if the cursor hits the boundary, set velocity to zero in that direction

                self.cursor_pos = self.cursor_pos.astype(np.float32)
                self.cursor_velocity = self.cursor_velocity.astype(np.float32)

        match attr.action.click.automated:
            case "auto_click":
                match attr.action.click.space:
                    case "position":
                        self.click_val["L"] = 0.0  # default; maybe be changed below
                        self.click_val["R"] = 0.0  # this key is not used
                        for target in self.get_split("prehit", "prerender"):
                            time_remaining = target["time"] - self.current_time
                            if -self.dt/2 <= time_remaining <= self.dt/2:  # click as close to the target time as the environment's time discretization allows
                                self.click_val["L"] = 1.0
                                break
                    case _:
                        Exception("Unknown value for attribute 'attr.action.click.space':", attr.action.click.space)
            case _:
                Exception("Unknown value for attribute 'attr.action.click.automated':", attr.action.click.automated)

    def _update_hit_object_splits(self):
        postrender, posthit, prehit, prerender, end = self.hit_object_splits["postrender"], self.hit_object_splits["posthit"], self.hit_object_splits["prehit"], self.hit_object_splits["prerender"], len(self.hit_objects)
        for obj in self.hit_objects[prehit:prerender]:  # NOTE: MAY FAIL if more than self.max_objects hitobjects had their states updated in the current timestep (this is only possible if self.max_objects-1 notes share the same start time)
            if obj["state"] != 0:
                prehit += 1
            else:
                break
        for obj in self.hit_objects[prerender:end]:  # NOTE: must follow the update to prehit due to is_rendered() depending on prehit
            if is_rendered(obj, env=self):
                prerender += 1
            else:
                break
        for obj in self.hit_objects[posthit:prehit]:
            if not is_rendered(obj, env=self):
                posthit += 1
            else:
                break
        self.hit_object_splits["postrender"], self.hit_object_splits["posthit"], self.hit_object_splits["prehit"], self.hit_object_splits["prerender"] = postrender, posthit, prehit, prerender

    
    # [ATTRIBUTE] self.attributes.action
    # [ATTRIBUTE] self.attributes.observation
    # [ATTRIBUTE] self.attributes.reward
    def step(self, action):

        # Process the new action
        self._update_agent_state(action)

        # [ATTRIBUTE] self.attributes.action.click  (NOTE: I think this should probably stay *roughly* as is. The main difference would be making an action space variable that feeds indirectly into click_val via step(), rather than click_val being from the action space directly)
        for key in self.keys:
            self.click_to_register[key] = (self.click_val[key] > 0.5) and not (self.click_held[key])  # positive edge check for self.click_held[key]
            self.click_held[key] = (self.click_val[key] > 0.5)
        click_to_register = np.array(list(self.click_to_register.values()), dtype=bool).any()

        if self.replay:  # replays use slightly different timing update mechanics
            self.dt = self.replay.data[self.current_timestep]['time_delta']
        self.current_time += self.dt

        # Update hit object splits
        # TODO [Lincoln] Find a way to remove this (as it's also done below) without messing up initialization
        if self.current_time <= self.approach_time:
            self._update_hit_object_splits()

        # Track newly updated object states to later use in the reward
        hit_results = []

        # Check for objects whose hit windows have passed
        for obj in self.get_split(start="prehit", end="prerender"):
            assert obj["state"] == 0
            time_diff = self.current_time - obj["time"]

            if time_diff > self.error_window_50:  # MISS: waited too long
                obj["state"] = 1
                obj["time_hit"] = self.current_time
                hit_results.append(obj["state"])
                self.count_missed += 1

        # Update hit object splits
        self._update_hit_object_splits()

        # If there's a click to register, find the hit object that was clicked (if any), determine the hit event type, and process the hit event
        # Based on: https://github.com/ppy/osu/blob/master/osu.Game.Rulesets.Osu/UI/StartTimeOrderedHitPolicy.cs
        if click_to_register:
            for k, obj in enumerate(self.get_split(start="prehit", end="prerender")):  # NOTE: obj index is prehit+k
                assert obj["state"] == 0
                time_diff = self.current_time - obj["time"]
                dist = np.linalg.norm(self.cursor_pos - np.array([obj["x"], obj["y"]]))

                if dist <= obj["radius"]:
                    block_hit_event = False
                    obj_blocking = None
                    for obj_blocking_contender in self.get_split(start="prehit", end="prehit", end_offset=k):
                        obj_blocking = obj_blocking_contender  # certain types of hitobjects cannot block future hits, but said types aren't implemented here :)
                    if obj_blocking:
                        if (obj_blocking["state"] == 0) and (self.current_time < obj_blocking["time"]):
                            block_hit_event = True

                    if not block_hit_event:
                        for obj_notelocked in self.get_split(start="prehit", end="prehit", end_offset=k):  # MISS: notelock
                            assert obj_notelocked["state"] == 0
                            obj_notelocked["state"] = 1
                            obj_notelocked["time_hit"] = self.current_time
                            hit_results.append(obj_notelocked["state"])
                            self.count_missed += 1
                        if abs(time_diff) <= self.error_window_300:  # HIT: 300
                            obj["state"] = 2
                            self.count_300 += 1
                        elif abs(time_diff) <= self.error_window_100:  # HIT: 100
                            obj["state"] = 3
                            self.count_100 += 1
                        else:  # HIT: 50
                            obj["state"] = 4
                            self.count_50 += 1
                        obj["time_hit"] = self.current_time
                        hit_results.append(obj["state"])
                    break

        self.count_total = self.count_300 + self.count_100 + self.count_50 + self.count_missed

        # Update hit object splits
        self._update_hit_object_splits()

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

        # Log history information
        cursor_data = {
            "x": self.cursor_pos[0],
            "y": self.cursor_pos[1],
            "time": self.current_time,
            "click_val": self.click_val
        }
        self.agent_history.append(cursor_data)

        # Build the reward for this timestep
        reward = self._get_reward(hit_results)
        self.total_reward += reward

        # Check episode termination criteria
        terminated = (self.hit_object_splits["posthit"]==len(self.hit_objects))  # all objects have been hit (or missed) and finished rendering
        truncated = False

        # Get the observation (must come before rendering!)
        observation = self._get_obs()

        # Render the new frame
        if self.render_mode == "human":
            self.render() # Render in real time
        # TODO [Lincoln] Option to save a video without displaying in real time
        # TODO [Lincoln] Option to save a replay (self.agent_history)

        # Prepare for next step
        self.current_timestep += 1

        # Additional return info
        info: dict[str, Any] = {
            "time":self.current_time,
            "accuracy":self.current_accuracy,
        }
        if terminated:
            info["agent_history"] = self.agent_history

        return observation, reward, terminated, truncated, info

    def get_target(self, offset=0, split="prehit", check_visible=True):
        # Get the next upcoming object, plus an offset if provided
        assert split in self.hit_object_splits
        index = self.hit_object_splits[split] + offset
        if index < 0 or index >= len(self.hit_objects):  # an object with this index does not exist (index out of bounds)
            return None
        obj = self.hit_objects[index]
        if check_visible and not is_rendered(obj, env=self):  # the object is not visible in the current playfield
            return None
        return self.hit_objects[index]

    def get_split(self, start:str, end:str, start_offset:int=0, end_offset:int=0):
        # Get the next upcoming object, plus an offset if provided
        for split in (start, end):
            assert split in self.hit_object_splits
        start_index = self.hit_object_splits[start] + start_offset
        end_index = self.hit_object_splits[end] + end_offset
        assert start_index <= end_index
        for index in (start_index, end_index):
            assert 0 <= index <= len(self.hit_objects)
        return self.hit_objects[start_index:end_index]


    def get_padding_observation_object(self):
        assert attr.observation.object_position == "relative"
        pos_x, pos_y = (0, 0)  # No change in position relative to the previous object
        time_delta = 1  # Normalized: Equivalent to self.time_delta_max
        object_radius = 1  # Normalized: Equivalent to self.width
        object_valid = 0
        new_observation = [pos_x, pos_y, time_delta, object_radius, object_valid]
        return new_observation

    # NOTE: This function has now been integrated into the broader _get_obs(), and is thus no longer used. Keeping here just in case. TODO is this needed?
    def _get_motor_obs(self):
        target = self.get_target()

        if target is None:
            dx = 0.0
            dy = 0.0
            time_remaining = 0.0
            radius = 0.0
        else:
            dx = target["x"] - self.cursor_pos[0]
            dy = target["y"] - self.cursor_pos[1]
            time_remaining = target["time"] - self.current_time
            radius = target["radius"]

        v_x = self.cursor_velocity[0]
        v_y = self.cursor_velocity[1]

        return np.array([v_x/self.v_max, v_y/self.v_max, dx/self.width, dy/self.height, time_remaining, radius/self.width], dtype=np.float32)

    # [ATTRIBUTE] self.attributes.observation
    def _get_obs(self):
        ## Get rendered upcoming objects
        upcoming = []
        for obj in self.get_split("prehit", "prerender"):
            screen_time = self.approach_time - (obj["time"] - self.current_time)
            if screen_time > self.reaction_time:
                upcoming.append(obj)
            if len(upcoming) >= self.max_objects:
                break

        # Pad with dummy data if fewer than max_objects are rendered
        while len(upcoming) < self.max_objects:
            if len(upcoming) > 0:
                pad_object_time = upcoming[-1]["time"] + self.approach_time + len(upcoming)  # certainly beyond the render window, and ensures strictly increasing object times in the array
            else:
                pad_object_time = self.current_time + self.approach_time + 1.0
            upcoming.append({"x": self.width/2, "y": self.height/2, "time": pad_object_time, "radius": self.width, "state": -1})  # using state -1 as the distinct padding state

        ## Begin building the observations
        # [ATTRIBUTE] NOTE: Can apply Gaussian noise to all positions, distances, and velocities. May also be applicable to time_delta, though I suspect there may be some complications with self-consistency across nearby timesteps.
        obs_list = []

        # Append cursor position, if necessary
        if attr.action.aim.space == "position" or attr.observation.object_position == "absolute":
            cursor_pos_normalized_x, cursor_pos_normalized_y = self.normalize_position(self.cursor_pos[0], self.cursor_pos[1])
            obs_list.extend([cursor_pos_normalized_x, cursor_pos_normalized_y])  # ADD OBSERVATIONS: 2 IF attr.action.aim.space == "position"

        # Append cursor velocity, if applicable
        if attr.action.aim.space == "acceleration":
            v_x = self.cursor_velocity[0]
            v_y = self.cursor_velocity[1]
            obs_list.extend([v_x/self.v_max, v_y/self.v_max])  # ADD OBSERVATIONS: 2 IF attr.action.aim.space == "acceleration"

        prev_x, prev_y = self.cursor_pos
        for obj in upcoming:
            screen_time = (self.approach_time - (obj["time"]-self.current_time))/self.timewarp
            if obj["state"]==0 and screen_time > self.reaction_time:
                time_since_reaction = (screen_time - self.reaction_time)/self.timewarp

                ## Case: Focus has converged fully  [NOTE: I believe this conflicts with the usage of distance-based noise], so I've disabled this case for now]
                if False: # screen_time > self.reaction_time + self.focus_time:
                    cur_x, cur_y = obj["x"], obj["y"]

                ## Case: Noticed the object, but has not fully focused on it  (self.reaction_time < screen_time < self.reaction_time + self.focus_time)
                # Focus-induced noise: Decreases exponentially from
                else:
                    ## Assumption: The agent's focus is roughly centered on the cursor
                    # [ATTRIBUTE] NOTE: Could experiment with having the agent control their center of focus (i.e. where their eyes are pointed) by expanding the action space
                    object_location = np.array([obj["x"],obj["y"]])
                    cursor_location = np.array([self.cursor_pos[0],self.cursor_pos[1]])
                    distance = np.linalg.norm(object_location-cursor_location)

                    ## Build and apply the focus-induced noise
                    distance_weight = self.distance_focus_weight
                    time_weight = 1.0
                    # penalties range from 0.0 to 1.0
                    time_penalty_log = 0.0 if (self.focus_time==0) else max(0.0, min(1.0, (self.focus_time-time_since_reaction)/self.focus_time))
                    # exponent ranges from -5.0 to 0.0;  hence, e^x ranges from about 0.01 to 1.0
                    exponent = 5.0 * min(0.0, (time_weight*time_penalty_log) - 1)
                    focus_scale = self.focus_window*np.exp(exponent) + distance_weight*distance

                    id = obj["id"]
                    current_noise = self.current_observation_noise_object_position[id]
                    current_noise_norm = np.linalg.norm(current_noise)
                    for i in range(2):
                        sigma_old = current_noise[i]
                        sigma_new = self.rng.normal(scale=focus_scale)
                        momentum = 0.0 if (self.reaction_time==0.0 or current_noise_norm==0.0) else max(0.0, 1-self.dt/self.reaction_time)  # in [0, 1)
                        current_noise[i] = momentum*sigma_old + (1-momentum)*sigma_new

                    cur_x, cur_y = obj["x"]+current_noise[0], obj["y"]+current_noise[1]
                    self.current_observation_noise_object_position[id] = current_noise

                ## Build observation
                match attr.observation.object_position:
                    case "absolute":
                        pos_x, pos_y = self.normalize_position(cur_x, cur_y)
                    case "relative":
                        pos_x, pos_y = self.normalize_distance(cur_x - prev_x, cur_y - prev_y)
                    case _:
                        Exception("Unknown value of attribute 'attr.observation.object_position':", attr.observation.object_position)
                time_delta = (obj["time"] - self.current_time)/self.time_delta_max/self.timewarp
                object_radius = (obj["radius"] + focus_scale)/self.width            #radius of circle shouldn't exceed screen width
                object_valid = 1.0 if obj["state"]==0 else 0.0  # used solely to ignore state -1 (upcoming objects can otherwise only have state 0)

            ## Case: Has not yet noticed the object
            else:
                cur_x, cur_y = 0, 0
                pos_x, pos_y, time_delta, object_radius, object_valid = self.get_padding_observation_object()

            new_observation = [pos_x, pos_y, time_delta, object_radius, object_valid]
            obs_list.extend(new_observation)  # ADD OBSERVATIONS: 5*self.max_objects
            prev_x, prev_y = cur_x, cur_y

        self.internal_model = np.clip(np.array(obs_list, dtype=np.float32), self.observation_space.low, self.observation_space.high)
        return self.internal_model


    # [ATTRIBUTE] self.attributes.observation (for all of these rendering statistics)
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
        visibility = (1.0-approach_circle_visibility_factor)*obj_visibility + approach_circle_visibility_factor*approach_circle_visibility
        return visibility


    def _get_reward(self, hit_results):
        parameters = self.reward_params

        ## -> Hit Results
        reward_hit_results = 0.0
        for hit_result in hit_results:
            assert hit_result in (1, 2, 3, 4)
            reward_hit_results += parameters["hit_results_values"][hit_result]

        ## -> Proximity
        penalty_distance = 0.0
        prev_obj, next_obj = None, None
        for k, obj in enumerate(self.get_split(start="posthit", end="prerender")):
            if obj["time"] > self.current_time:
                if k >= 1:
                    prev_obj = self.hit_objects[self.hit_object_splits["posthit"]+k-1]
                next_obj = obj
                break
        if next_obj:
            # Distance:
            scale = 0.01 * (self.width+self.height)/2
            normalized_dist = max(0.0, np.linalg.norm(self.cursor_pos - np.array([next_obj["x"], next_obj["y"]])) - next_obj["radius"]) / scale
            # Time:
            next_time = next_obj["time"]
            prev_time = (next_obj["time"] - self.approach_time) if (prev_obj is None) else (prev_obj["time"])
            normalized_time_diff = (next_time - self.current_time) / (next_time - prev_time)
            assert 0.0 <= normalized_time_diff <= 1.0
            # Penalty calculation:
            if normalized_time_diff <= 1-parameters["distance_time_cutoff"]:
                time_dependence = parameters["distance_time_dependence"]
                penalty_distance += normalized_dist / (1.0 + time_dependence*normalized_time_diff)**2
        penalty_distance *= self.dt

        ## -> Extra Click Penalty
        penalty_extra_click = 0.0  # not yet implemented...

        reward = parameters["hit_results_weight"]*reward_hit_results - parameters["distance_weight"]*penalty_distance - parameters["extra_click_weight"]*penalty_extra_click
        return reward






    def render(self):
        if self.render_mode is None:
            return None

        font_size = None
        if hasattr(self, "font"):
            font_size = self.font.get_linesize()

        colors = {
            "gui" : {
                "key_display"       : (255, 255, 255), # white
                "key_display_bg"    : (70, 70, 100), # blue; desaturated
                "info_display"      : (200, 200, 200), # gray; light
            },
            "playfield" : {
                "bg"                : (20, 20, 30), # blue; dark; desaturated
                "playfield_border"  : (200, 200, 200), # gray; light
                "cursor_fill"       : (255, 255, 255), # white
                "cursor_outline"    : (255, 0, 128), # pink; dark
                "cursor_trail"      : (255, 128, 192), # pink
            },
            "hit_objects" : {
                "hit_circle"        : (255, 100, 100), # red; light
                "hit_circle_border" : (255, 255, 255), # white
                "approach_circle"   : (200, 200, 200), # gray; light
                "hit_300"           : (50, 200, 50), # green
                "hit_100"           : (50, 140, 210), # blue
                "hit_50"            : (210, 130, 30), # orange
                "miss"              : (190, 50, 50), # red
            },
            "internal_model" : {
                "hit_circle"        : (0, 0, 150), # blue; dark
                "hit_circle_border" : (70, 70, 255), # blue; light
                "approach_circle"   : (50, 50, 200), # blue
            },
        }


        canvas = pygame.Surface((self.width+2*self.margin, self.height+2*self.margin))
        canvas.fill(colors["playfield"]["bg"])


        def render_obj(obj, render_canvas=canvas, opacity_factor=1.0, render_as_internal_model=False, render_as_shape=None):
            # TODO [Lincoln] implement render_as_shape for visual clarity (?)
            if render_as_shape:
                assert render_as_internal_model
            match obj["state"]:
                case 0:  # upcoming
                    col_hit_obj = colors["internal_model"] if render_as_internal_model else colors["hit_objects"]

                    time_to_hit = obj["time"] - self.current_time
                    hit_circle_opacity, approach_circle_opacity = list(self._get_opacity(obj).values())
                    object_center = (int(obj["x"]+self.margin), int(obj["y"]+self.margin))

                    # draw hit circle
                    draw_circle_alpha(canvas, col_hit_obj["hit_circle"], object_center, int(obj["radius"])-int(0.08*obj["radius"]+1), alpha=0.75*hit_circle_opacity)
                    draw_circle_alpha(canvas, col_hit_obj["hit_circle_border"], object_center, int(obj["radius"]), int(0.08*obj["radius"]+1), alpha=hit_circle_opacity)

                    # draw approach circle
                    if time_to_hit > 0:
                        approach_circle_radius = int(obj["radius"] * (1 + 3*max(0, time_to_hit)/self.approach_time))
                        draw_circle_alpha(canvas, col_hit_obj["approach_circle"], object_center, approach_circle_radius, int(approach_circle_radius/30)+1, alpha=approach_circle_opacity)

                case 1:  # missed
                    dt = self.current_time - obj["time"]
                    alpha = 1.0 * min(1, ((1 - dt/(0.15+self.error_window_50))/0.4)**3)
                    draw_circle_alpha(canvas, colors["hit_objects"]["miss"], (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), 6, alpha=alpha)

                case state if obj["state"] in {2, 3, 4}:  # hit
                    if not (state == 2 and not self.render_300s):
                        dt = self.current_time - obj["time_hit"]
                        alpha = 1.0 * min(1, ((1 - dt/self.judgement_visibility_time)/0.4)**3)
                        hit_type = f"hit_{OsuEnv.state_to_hit_type[state]}"
                        color = colors["hit_objects"][hit_type]
                        draw_circle_alpha(canvas, color, (int(obj["x"]+self.margin), int(obj["y"]+self.margin)), 8, width=4, alpha=alpha)

                case -1:  # padding/placeholder object
                    pass

                case _:  # unknown state
                    Exception("Unknown hitobject state")

        def parse_internal_model(internal_model=self.internal_model, ignore_invalid=True):
            assert attr.observation.object_position == "relative"
            assert attr.action.aim.space == "acceleration"
            hit_objects_perceived = []
            obj_obs_start = 2
            obj_obs_end = len(internal_model)
            obs_per_obj = 5
            x, y = self.cursor_pos
            for start in range(obj_obs_start, obj_obs_end, obs_per_obj):
                obj_obs = internal_model[start:start+obs_per_obj]  # [pos_x, pos_y, time_delta, object_radius, object_valid]
                x_delta_norm, y_delta_norm, time_delta_norm, radius_norm, valid_float = obj_obs
                x_delta, y_delta = self.unnormalize_distance(x_delta_norm, y_delta_norm)
                time_delta_igt = time_delta_norm*self.time_delta_max*self.timewarp
                x += x_delta
                y += y_delta
                time = time_delta_igt + self.current_time
                radius = radius_norm*self.width
                valid = (valid_float==1.0)
                if not (not valid and ignore_invalid):
                    obj = {
                        "x": x,
                        "y": y,
                        "time": time,
                        "radius": radius,
                        "state": 0
                    }
                    hit_objects_perceived.append(obj)
            return hit_objects_perceived


        # Draw playfield border
        pygame.draw.polygon(canvas, colors["playfield"]["playfield_border"], ((self.margin, self.margin), (self.margin+self.width, self.margin), (self.margin+self.width, self.margin+self.height), (self.margin, self.margin+self.height)), 2)

        # TODO [Lincoln] Look into smooth graphics with pygame.gfxdraw (to avoid missing pixels in composed geometry)

        ## Draw hit objects
        to_render = self.get_split(start="posthit", end="prerender")
        to_render.reverse()

        ## Render true hit objects
        for obj in to_render:
            render_obj(obj)

        ## Render perceived hit objects
        if self.render_internal_model and self.internal_model is not None:
            to_render = parse_internal_model(self.internal_model, ignore_invalid=self.render_internal_model_ignore_invalid)
            if to_render is not None:
                to_render.reverse()
                for obj in to_render:
                    render_obj(obj, opacity_factor=self.render_internal_model_opacity, render_as_internal_model=True)

        ## Draw cursor trail
        for h in self.agent_history[-self.cursor_trail_length:]:
            c = (int(h["x"]+self.margin), int(h["y"]+self.margin))  # relative to the window, not the playfield
            t = h["time"]
            dt = self.current_time - t
            if 0 <= dt < self.cursor_trail_fadetime:
                alpha = 0.6 * (1 - dt/self.cursor_trail_fadetime)**3
                draw_circle_alpha(canvas, colors["playfield"]["cursor_trail"], c, 5, alpha=alpha)

        ## Draw cursor
        cursor_center = (int(self.cursor_pos[0]+self.margin), int(self.cursor_pos[1]+self.margin))  # relative to the window, not the playfield
        pygame.draw.circle(canvas, colors["playfield"]["cursor_fill"], cursor_center, 8)
        pygame.draw.circle(canvas, colors["playfield"]["cursor_outline"], cursor_center, 8, 2)

        ## Draw keypress display
        key_list = list(self.click_held.keys())
        s = 30  # size
        d = s + 20  # distance
        c = ((self.width/2 + self.margin) - (len(key_list)*d/2 - s/2), (self.margin/2) - (s/2))  # centering
        for key in key_list:
            if self.click_held[key]:
                o = None  # offset (in the list of key displays)
                a = (None, None)  # adjustment (horizontal and vertical position, font size-independent)
                match key:
                    case 'L':
                        o = 0
                        a = (+0.55, +0.30)
                    case 'R':
                        o = 1
                        a = (+0.50, +0.30)
                    case _:
                        Exception("Unknown keypress")
                c = (c[0]+d*o, c[1])  # top-left centering, in pixels
                a = (a[0]*font_size, a[1]*font_size)  # positional adjustment for text, based on the font, in pixels
                bounds = ((c[0], c[1]), (c[0]+s, c[1]), (c[0]+s, c[1]+s), (c[0], c[1]+s))  # coordinates of vertices for the current key display box
                pygame.draw.polygon(canvas, colors["gui"]["key_display_bg"], bounds)
                pygame.draw.polygon(canvas, colors["gui"]["key_display"], bounds, 2)
                if hasattr(self, "font"):
                    text_surface = self.font.render(key, True, colors["gui"]["key_display"])
                    canvas.blit(text_surface, (c[0]+a[0], c[1]+a[1]))

        ## Render stats
        if hasattr(self, "font"):
            info_display_text = [
                    f"Time: {self.current_time:.2f}s",
                    f"Accuracy: {self.current_accuracy:.2f}%",
                    f"Return: {self.total_reward:.2f}",
                    f"300x{self.count_300:n}",
                    f"100x{self.count_100:n}",
                    f"50x{self.count_50:n}",
                    f"MISSx{self.count_missed:n}",
                ]
            for k_lines, text in enumerate(info_display_text):
                text_surface = self.font.render(text, True, colors["gui"]["info_display"])
                c = (10, 10)  # top-left centering for stats display, in pixels
                o = (0, k_lines*font_size)  # offset for the current stat, in pixels
                canvas.blit(text_surface, (c[0]+o[0], c[1]+o[1]))

        match self.render_mode:
            case "human":  # display with pygame
                if self.window is None:
                    pygame.display.init()
                    self.window = pygame.display.set_mode((
                        self.margin + self.width  + self.margin,
                        self.margin + self.height + self.margin
                    ))
                if self.clock is None:
                    self.clock = pygame.time.Clock()

                self.window.blit(canvas, (0, 0))
                pygame.event.pump()
                pygame.display.flip()

                if self.dt != 0:
                    framerate = self.timewarp / self.dt
                else:
                    framerate = 1000.0  # default: render frame of near-zero length
                self.clock.tick(framerate)
                return None

            case "rgb_array":  # return pixel array
                return np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))

            case _:
                #Exception("Unknown render_mode")  # likely should just allow no rendering
                return None


    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()