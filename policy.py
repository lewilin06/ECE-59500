
import numpy as np

from attributes import attributes as attr
from osu_env import OsuEnv


# for defining (possibly parameterized and possibly stochastic) policies that map OBSERVATION -> (distribution of) ACTION(s)
# [ATTRIBUTE] self.attributes.policy
# [ATTRIBUTE] self.attributes.action.aim.space
# [ATTRIBUTE] self.attributes.action.click.space


def get_action(observation, options=None):
    return None  # may or may not end up using this function which would call one of the particular get_action_[type] functions based on self.attributes.policy


def get_action_hardcoded(env:OsuEnv, options=None):
    # TODO [Lincoln?] use options for absolute positioning, velocity-based, and force-based actions

    current_pos = env.cursor_pos

    # Find the first active unhit object
    target_obj = None
    prehit, prerender, end = env.hit_object_splits["prehit"], env.hit_object_splits["prerender"], len(env.hit_objects)
    if prehit < prerender:
        upcoming_objects = env.hit_objects[prehit:prerender]  # has a perfect view of all *rendered* upcoming hit objects
        target_obj = upcoming_objects[0]  # target the next object

    if target_obj is None:  # no objects remaining; stay stationary
        target_pos = current_pos
        time_diff = 0.0
        radius = 0.0
    else:  # aim for the target object's position
        target_pos = np.array([target_obj["x"], target_obj["y"]], dtype=np.float32)
        time_diff = env.current_time - target_obj["time"]
        radius = target_obj["radius"]

    # Tracking based on osu! auto mod
    direction = target_pos - current_pos
    dist = np.linalg.norm(direction)
    easing = 2.0
    speed = easing * dist/max(1/60, -time_diff)/60  # Max pixels per step

    if dist > speed:
        next_pos = current_pos + (direction / dist) * speed
    else:
        next_pos = target_pos

    # Trigger a click if within time error window and close to the object spatial radius
    is_in_time_window = abs(time_diff) <= 0.01  # error window slightly larger than one 60fps frame
    is_in_spatial_radius = dist <= radius

    # Only uses left-click
    click_action = {
        'L' : 1.0 if (is_in_time_window and is_in_spatial_radius) else 0.0,
        'R' : 0.0,
    }

    return np.array([next_pos[0], next_pos[1], click_action['L'], click_action['R']], dtype=np.float32)


def get_action_from_replay(env:OsuEnv, replay_event, options=None):
    next_cursor = np.array((replay_event['x'], replay_event['y']))

    keys = replay_event['keys']
    click_action = {
        'L' : 1.0 if keys['L'] else 0.0,
        'R' : 1.0 if keys['R'] else 0.0,
    }

    return np.array([next_cursor[0], next_cursor[1], click_action['L'], click_action['R']], dtype=np.float32)