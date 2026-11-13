import time
import numpy as np
# Assuming your environment and loader are saved in a file named `osu_env.py`
from osu_env import OsuEnv


def run_test(map_path=None):
    env = OsuEnv(render_mode="human", width=512, height=384, max_objects=10)

    num_episodes = 3

    for episode in range(num_episodes):
        options = {}
        if map_path is not None:
            options["beatmap_path"] = map_path
        obs, info = env.reset(options=options)

        terminated = False
        truncated = False
        total_reward = 0.0
        step_count = 0

        print(f"\n--- Starting Episode {episode + 1} ---")

        while not (terminated or truncated):
            # Baseline option 1: Sample completely random actions
            # action = env.action_space.sample()

            # Baseline option 2: Simple tracking heuristic (pulls cursor toward the first upcoming object)
            action = get_tracking_heuristic_action(env)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1

        print(f"Episode {episode + 1} Finished | Steps: {step_count} | Total Reward: {total_reward:.2f}")

        # Short pause between episodes
        time.sleep(1.0)

    env.close()
    print("Test completed successfully!")


def get_tracking_heuristic_action(env): # TODO move to a separate file for organization :D
    """
    A simple heuristic policy that steers the cursor toward the next
    active hit object and clicks periodically when close.
    """
    # Find the first active unhit object
    target_obj = None
    for obj in env.hit_objects:
        if obj["state"] == 0:
            target_obj = obj
            break

    if target_obj is None:
        # Fallback to center if no objects left
        return np.array([env.width / 2, env.height / 2, 0.0], dtype=np.float32)

    # Move towards target object position with some inertia/speed cap
    current_cursor = env.cursor_pos
    target_pos = np.array([target_obj["x"], target_obj["y"]], dtype=np.float32)

    # Simple proportional guidance towards target
    direction = target_pos - current_cursor
    dist = np.linalg.norm(direction)

    speed = 10.0  # Max pixels per step
    if dist > speed:
        next_cursor = current_cursor + (direction / dist) * speed
    else:
        next_cursor = target_pos

    # Trigger a click if within time error window and close to the object spatial radius
    time_diff = env.current_time - target_obj["time"]
    is_in_time_window = abs(time_diff) <= 0.1
    is_in_spatial_radius = dist <= target_obj["radius"]

    click_action = 1.0 if (is_in_time_window and is_in_spatial_radius) else 0.0

    return np.array([next_cursor[0], next_cursor[1], click_action], dtype=np.float32)


if __name__ == "__main__":
    #run_test(map_path="example_osu_file.txt")
    run_test()