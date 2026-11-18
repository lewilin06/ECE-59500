
import osrparse  # pip install osrparse
from osrparse import Replay, Key, parse_replay_data


""" REPLAY ATTRIBUTES
r.mode, r.game_version, r.beatmap_hash, r.username,
r.replay_hash, r.count_300, r.count_100, r.count_50,
r.count_geki, r.count_miss, r.score, r.max_combo, r.perfect,
r.mods, r.life_bar_graph, r.timestamp, r.replay_data,
r.replay_id, r.rng_seed
"""

# TODO [Lincoln] Figure out how to save experiences from osu_env as replays w/ replay.write_path()
# TODO [Lincoln] Pull mods list from the replay and apply the mods to the map


def get_replay(path):
    replay = Replay.from_path(path)
    replay_data = replay.replay_data
    replay_data = [replay_event.__dict__ for replay_event in replay_data]
    for replay_event in replay_data:

        # Reformat "keys" entry: Convert from bit flags to Boolean dictionary
        keys = Key(replay_event["keys"]).__dict__['_name_']
        if keys:
            keys_split = keys.split("|")
            key_L = ('M1' in keys_split) or ('K1' in keys_split)
            key_R = ('M2' in keys_split) or ('K2' in keys_split)
        else:
            key_L = False
            key_R = False
        replay_event["keys"] = {'L':key_L, 'R':key_R}

        # Reformat "time_delta" entry: Convert from milliseconds to seconds
        replay_event["time_delta"] /= 1000.0

    return replay_data

