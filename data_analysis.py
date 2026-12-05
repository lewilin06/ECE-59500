
from osu_env import OsuEnv


# for gathering and analyzing various data points from human and model experiences


def example_analysis_function(env:OsuEnv):
    cursor_position_history = env.cursor_pos_history  # each cursor data point has: "x", "y", "time"
    hit_objects = env.hit_objects  # each hit object has: "x", "y", "time", "radius", "state"
    for state in OsuEnv.state_to_hit_type:
        print(state, ": ", OsuEnv.state_to_hit_type[state], sep="")