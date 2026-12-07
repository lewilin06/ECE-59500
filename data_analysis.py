
from osu_env import OsuEnv


# for gathering and analyzing various data points from human and model experiences


def example_analysis_function(env:OsuEnv):
    cursor_position_history = env.cursor_pos_history  # each cursor data point has: "x", "y", "time"
    hit_objects = env.hit_objects  # each hit object has: "x", "y", "time", "time_hit", "radius", "state" | "time" is the actual fixed time of the target, whereas "time_hit" is the time at which the object's state was changed from UPCOMING to one of 300/100/50/MISS
    for state in OsuEnv.state_to_hit_type:
        print(state, ": ", OsuEnv.state_to_hit_type[state], sep="")