import time
import numpy as np

from osu_env import OsuEnv
from policy import get_action, get_action_hardcoded, get_action_from_replay
from replay import get_replay
from convert import get_default_generation_options
from data_analysis import *
from stable_baselines3 import PPO


# Some environment parameters
width, height = (512, 384)
max_objects = 4  # TODO revert to 4


def train(timesteps=100_000, lr=3e-4):
    env = OsuEnv(render_mode="human", width=width, height=height, max_objects=max_objects)
    try: 
        model = PPO.load("ppo_osu", env = env, device='cpu')
    except FileNotFoundError:
        print("No Model File Found. Rerun without loading model.")
        model = PPO("MlpPolicy", env, verbose=1, learning_rate=lr, device='cpu')                #may want to change MLP Policy which is standard NN
    model.learn(total_timesteps=timesteps)
    model.save("ppo_osu")


def run_test(map_paths={}, generate_map=True, action_source="model"):
    env = OsuEnv(render_mode="human", width=width, height=height, max_objects=max_objects)

    num_episodes = 3

    for episode in range(num_episodes):
        options = {}

        # Generate or load a beatmap  [Lincoln: I'll set up map dataset building stuff soon. I know this is messy rn... but it's temporary]
        replay = None
        if map_paths and map_paths != {} and not generate_map:
            beatmap_path = np.random.choice(list(map_paths.keys()))
            if action_source=="replay" and map_paths[beatmap_path]:
                replay_paths = map_paths[beatmap_path]
                replay = get_replay(np.random.choice(replay_paths))
                options["replay"] = replay
            options["beatmap_path"] = beatmap_path
        else:
            options["beatmap_generation_options"] = get_default_generation_options(episode, num_episodes)

        obs, info = env.reset(options=options)

        terminated = False
        truncated = False
        history = []
        step_count = 0

        model = None
        if action_source=="model":
            model = PPO.load("ppo_osu", device='cpu')

        print(f"\n--- Starting Episode {episode + 1} ---")

        while not (terminated or truncated):
            # [ATTRIBUTE] self.attributes.action
            action = None
            match action_source:
                case "replay":  # actions determined by the given replay
                    assert replay is not None
                    action = get_action_from_replay(env, replay_event=replay[step_count])
                case "model":  # actions from our learned policy
                    action, _ = model.predict(obs,deterministic=True)
                case "hardcoded":  # deterministic, hardcoded actions
                    action = get_action_hardcoded(env)
                case _:
                    Exception("Unknown action source:", action_source)

            prev_obs = obs
            obs, reward, terminated, truncated, info = env.step(action)
            step_data = {
                "observation": prev_obs,
                "action": action,
                "reward": reward,
                "next_observation": obs,
            }
            history.append(step_data)
            step_count += 1

        total_reward = 0.0
        for step in history:
            total_reward += step["reward"]
        print(f"Episode {episode + 1} Finished | Steps: {step_count} | Return: {total_reward:.2f}")

        # Short pause between episodes
        time.sleep(1.0)

    env.close()
    print("Test completed successfully!")


if __name__ == "__main__":
    map_paths = {  # format: "[MAP_PATH]":[list of REPLAY_PATHs]
        #"osu_beatmaps/example_osu_file.txt":None,
        "osu_beatmaps/tech/2513884-5544123/beatmap.txt":("osu_beatmaps/tech/2513884-5544123/7288639966.osr",),
    }
    #train(timesteps=100_000, lr=3e-4)
    run_test(map_paths=map_paths, generate_map=False, action_source="model")