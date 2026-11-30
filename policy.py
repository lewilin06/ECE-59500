
import numpy as np

from attributes import attributes as attr


# for defining (possibly parameterized and possibly stochastic) policies that map OBSERVATION -> (distribution of) ACTION(s)
# [ATTRIBUTE] self.attributes.policy
# [ATTRIBUTE] self.attributes.action.aim.space
# [ATTRIBUTE] self.attributes.action.click.space


def get_action(env, options=None):
    return None  # may or may not end up using this function which would call one of the particular get_action_[type] functions based on self.attributes.policy


def get_action_hardcoded(env, options=None):
    # TODO use options for absolute positioning, velocity-based, and force-based actions

    # Find the first active unhit object
    target_obj = None
    for obj in env.hit_objects:
        if obj["state"] == 0:
            target_obj = obj
            break

    if target_obj is None:
        # Fallback to center if no objects left
        return np.array([env.width / 2, env.height / 2, 0.0], dtype=np.float32)

    current_cursor = env.cursor_pos
    target_pos = np.array([target_obj["x"], target_obj["y"]], dtype=np.float32)

    # Tracking based on osu! auto mod
    direction = target_pos - current_cursor
    dist = np.linalg.norm(direction)
    time_diff = env.current_time - target_obj["time"]
    easing = 2.0
    speed = easing * dist/max(1/60, -time_diff)/60  # Max pixels per step

    if dist > speed:
        next_cursor = current_cursor + (direction / dist) * speed
    else:
        next_cursor = target_pos

    # Trigger a click if within time error window and close to the object spatial radius
    is_in_time_window = abs(time_diff) <= 0.02
    is_in_spatial_radius = dist <= target_obj["radius"]

    # Only uses left-click
    click_action = {
        'L' : 1.0 if (is_in_time_window and is_in_spatial_radius) else 0.0,
        'R' : 0.0,
    }

    return np.array([next_cursor[0], next_cursor[1], click_action['L'], click_action['R']], dtype=np.float32)


def get_action_from_replay(env, replay_event, options=None):
    next_cursor = np.array((replay_event['x'], replay_event['y']))

    keys = replay_event['keys']
    click_action = {
        'L' : 1.0 if keys['L'] else 0.0,
        'R' : 1.0 if keys['R'] else 0.0,
    }

    return np.array([next_cursor[0], next_cursor[1], click_action['L'], click_action['R']], dtype=np.float32)