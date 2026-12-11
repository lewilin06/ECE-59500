
import osrparse  # pip install osrparse
from osrparse import Replay, Key, parse_replay_data

from osu_env import OsuEnv

""" REPLAY ATTRIBUTES
r.mode, r.game_version, r.beatmap_hash, r.username,
r.replay_hash, r.count_300, r.count_100, r.count_50,
r.count_geki, r.count_miss, r.score, r.max_combo, r.perfect,
r.mods, r.life_bar_graph, r.timestamp, r.replay_data,
r.replay_id, r.rng_seed
"""

# TODO [Lincoln] Figure out how to save experiences from osu_env as replays w/ replay.write_path()
# TODO [Lincoln] Pull mods list from the replay and apply the mods to the map


class StandardReplay:
    def __init__(self, data:list, env:OsuEnv|None=None, source:str="replay"):
        self.data = []
        match source:
            case "replay":
                self.data = data
                self.data = [replay_event.__dict__ for replay_event in self.data]
                for replay_event in self.data:

                    # Reformat "keys" entry: Convert from bit flags to Boolean dictionary
                    keys = Key(replay_event["keys"]).__dict__['_name_']
                    if keys:
                        keys_split = keys.split("|")
                        key_L = ('M1' in keys_split) or ('K1' in keys_split)
                        key_R = ('M2' in keys_split) or ('K2' in keys_split)
                    else:
                        key_L = False
                        key_R = False
                    replay_event["keys"] = {'L': key_L, 'R': key_R}

                    # Reformat "time_delta" entry: Convert from milliseconds to seconds
                    replay_event["time_delta"] /= 1000.0

            case "history":
                # INPUT FORMAT:  {"x": self.cursor_pos[0], "y": self.cursor_pos[1], "time": self.current_time, "click_val": self.click_val}
                # OUTPUT FORMAT: {'time_delta': -0.902, 'x': 268.0, 'y': 160.0, 'keys': {'L': False, 'R': True}}
                assert env is not None
                time_prev = 0.0
                for h in data:
                    x, y = h["x"], h["y"]
                    time_cur = h["time"]
                    time_delta = time_cur - time_prev
                    click_val_L, click_val_R = h["click_val"]["L"], h["click_val"]["R"]
                    key_L, key_R = (click_val_L > env.actuation_point), (click_val_R > env.actuation_point)
                    replay_event = {
                        'time_delta': time_delta,
                        'x': x,
                        'y': y,
                        'keys': {
                            'L': key_L,
                            'R': key_R
                        },
                    }
                    self.data.append(replay_event)
                    time_prev = time_cur

            case _:
                Exception(f"Unknown replay source: {source}")

    def rediscretize(self, dt):
        pass


def get_replay(path) -> StandardReplay:
    replay_osrparse = Replay.from_path(path)
    replay_data = replay_osrparse.replay_data
    replay = StandardReplay(replay_data)
    return replay

