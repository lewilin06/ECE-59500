import time
import numpy as np

import replay
from osu_env import OsuEnv
from policy import get_action_hardcoded, get_action_from_replay
from replay import get_replay


def run_test(map_paths={}):
    env = OsuEnv(render_mode="human", width=512, height=384, max_objects=10)

    num_episodes = 3

    for episode in range(num_episodes):
        options = {}
        replay = None
        if map_paths and map_paths != {}:
            beatmap_path = np.random.choice(list(map_paths.keys()))
            if map_paths[beatmap_path]:
                replay_paths = map_paths[beatmap_path]
                replay = get_replay(np.random.choice(replay_paths))
            options["beatmap_path"] = beatmap_path
            options["replay"] = replay
        else:
            diff = (episode+1)/(num_episodes+1) if num_episodes>1 else 0.5
            cs = np.random.uniform(2.0*diff+2.5, 1.2*diff+4.0)
            ar = np.random.uniform(2.0*diff+7.5, 1.5*diff+8.5)
            od = np.random.uniform(2.0*diff+7.0, 1.5*diff+8.5)
            hp = np.random.uniform(2.0*diff+2.5, 2.5*diff+3.5)
            options["beatmap_generation_options"] = {
                "notes" : 33 + 8*int(8*diff),
                "bpm" : np.random.uniform(120*diff+30, 180*diff+45),
                "map_params" : {"hp":hp, "cs":cs, "od":od, "ar":ar},
                "jump_scale" : np.random.uniform(0.3*diff+0.4, 0.5*diff+0.5),
                "stream_scale" : np.random.uniform(0.4*diff+0.05, 1.0*diff**2+0.5*diff+0.2),
            }
        obs, info = env.reset(options=options)

        terminated = False
        truncated = False
        total_reward = 0.0
        step_count = 0

        print(f"\n--- Starting Episode {episode + 1} ---")

        while not (terminated or truncated):
            # [ATTRIBUTE] self.attributes.action
            if replay:  # actions determined by the given replay
                action = get_action_from_replay(env, replay_event=replay[step_count])
            else:  # deterministic, hardcoded actions
                action = get_action_hardcoded(env)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward # [ATTRIBUTE] self.attributes.reward (?)
            step_count += 1

        print(f"Episode {episode + 1} Finished | Steps: {step_count} | Total Reward: {total_reward:.2f}")

        # Short pause between episodes
        time.sleep(1.0)

    env.close()
    print("Test completed successfully!")


if __name__ == "__main__":
    map_paths = {
        #"osu_beatmaps/example_osu_file.txt":None,
        #"osu_beatmaps/tech/2513884-5544123/beatmap.txt":(
        #        "osu_beatmaps/tech/2513884-5544123/7288639966.osr",
        #    ),
        "osu_beatmaps/stream/2588266-5774158/beatmap.txt":(
                "osu_beatmaps/stream/2588266-5774158/7346217987.osr",
            ),
    }
    run_test(map_paths=map_paths)