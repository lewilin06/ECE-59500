import time
import numpy as np

import data_analysis
from osu_env import OsuEnv
from policy import get_action, get_action_hardcoded, get_action_from_replay
from replay import get_replay, StandardReplay
from convert import get_default_generation_options
from data_analysis import *
from stable_baselines3 import PPO


# Some environment parameters
width, height = (512, 384)
max_objects = 3

# Rediscretization for reconstructed replays
reconstructed_replay_dt = 1/60


def train(timesteps=100_000, lr=3e-4):
    env = OsuEnv(render_mode=None, width=width, height=height, max_objects=max_objects)
    try: 
        model = PPO.load("ppo_osu", env = env, device='cpu')
    except FileNotFoundError:
        print("No Model File Found. Rerun without loading model.")
        model = PPO("MlpPolicy", env, verbose=1, learning_rate=lr, device='cpu')                #may want to change MLP Policy which is standard NN
    model.learn(total_timesteps=timesteps)
    model.save("ppo_osu")


def run_test(map_path:str=None, replay_paths:list[str]=None, generate_map:bool=True, action_source:str="model", deterministic_policy:bool=True):
    env = OsuEnv(render_mode="human", width=width, height=height, max_objects=max_objects)

    num_episodes = 3
    if action_source=="replay":
        num_episodes = len(replay_paths)

    reconstructed_replays: list = []

    for episode in range(num_episodes):
        options = {}

        # Generate or load a beatmap  [Lincoln: I'll set up map dataset building stuff soon. I know this is messy rn... but it's temporary]
        replay = None
        if map_path is not None:
            if action_source=="replay" and replay_paths is not None:
                replay_path = replay_paths[episode]
                replay = get_replay(replay_path)
                options["replay"] = replay
            options["beatmap_path"] = map_path
        else:
            options["beatmap_generation_options"] = get_default_generation_options(episode, num_episodes)

        obs, info = env.reset(options=options)

        terminated = False
        truncated = False
        history = []
        step_count = 0

        model = None
        replay_data = None
        if action_source=="model":
            model = PPO.load("ppo_osu", device='cpu')
        elif action_source=="replay":
            assert replay is not None
            replay_data = replay.data

        print(f"\n--- Starting Episode {episode + 1} ---")

        reconstructed_replay = None
        while not (terminated or truncated):
            # [ATTRIBUTE] self.attributes.action
            action = None
            match action_source:
                case "replay":  # actions determined by the given replay
                    action = get_action_from_replay(env, replay_event=replay_data[step_count])
                case "model":  # actions from our learned policy
                    action, _ = model.predict(obs, deterministic=deterministic_policy)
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

            if terminated and "agent_history" in info:
                reconstructed_replay = StandardReplay(info["agent_history"], source="history", env=env)

        if reconstructed_replay is not None:
            reconstructed_replays.append(reconstructed_replay)

        total_reward = 0.0
        for step in history:
            total_reward += step["reward"]
        print(f"Episode {episode + 1} Finished | Steps: {step_count} | Return: {total_reward:.2f}")

        # Short pause between episodes
        time.sleep(1.0)

    env.close()
    print("Test completed successfully!")

    return reconstructed_replays


if __name__ == "__main__":
    reconstructed_replays: dict[str, dict[str, list]] = {}  # map_path -> action_source -> list[StandardReplay]
    map_dataset = {  # format: "[MAP_PATH]":[list of REPLAY_PATHs]
        #"osu_beatmaps/example_osu_file.txt":None,
        "osu_beatmaps/tech/2513884-5544123/beatmap.txt":("osu_beatmaps/tech/2513884-5544123/7288639966.osr",),
    }
    map_paths = list(map_dataset.keys())

    #train(timesteps=500_000, lr=3e-4)

    action_sources = np.array(["replay", "model", "hardcoded"])  # subset of ["replay", "model", "hardcoded"]
    save_replays = True
    for map_path in map_paths:
        for action_source in action_sources:
            replay_paths = None
            if action_source=="replay":
                replay_paths = map_dataset[map_path]
                assert replay_paths is not None
                rs = [get_replay(path) for path in replay_paths]
            else:
                rs = run_test(map_path=map_path, replay_paths=replay_paths, generate_map=False, action_source=action_source, deterministic_policy=True)
            for r in rs:
                r.rediscretize(dt_new=reconstructed_replay_dt)

            if save_replays and rs is not None:
                # Add: map_path
                if map_path not in reconstructed_replays:
                    reconstructed_replays[map_path] = {}

                # Add: map_path -> action_source
                if action_source not in reconstructed_replays[map_path]:
                    reconstructed_replays[map_path][action_source] = []

                # Add: map_path -> action_source -> [new reconstructed replays]
                reconstructed_replays[map_path][action_source].extend(rs)


    perform_data_analysis = True
    print(f"\n--- Performing Data Analysis ---")
    if perform_data_analysis:
        assert save_replays
        for map_path in reconstructed_replays:
            representative_replay = {}
            for action_source in reconstructed_replays[map_path]:
                # TODO implement and use replay averaging
                #   -> for now, it just uses the first replay
                representative_replay[action_source] = reconstructed_replays[map_path][action_source][0]

            print(">>> Current map:", map_path)
            for type1 in range(len(action_sources)):
                for type2 in range(len(action_sources)):
                    source1, source2 = action_sources[type1], action_sources[type2]
                    if type1 > type2 and source1 in reconstructed_replays[map_path] and source2 in reconstructed_replays[map_path]:
                        print("> Comparing:", source1, source2)
                        results = {
                            "compare_total_distance_traveled": data_analysis.compare_total_distance_traveled(representative_replay[source1], representative_replay[source2]),
                        }
                        print("Results:\n", results)
