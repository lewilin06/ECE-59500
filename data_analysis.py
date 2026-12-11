import numpy as np

from osu_env import OsuEnv
from replay import StandardReplay


# for gathering and analyzing various data points from human and model experiences


def compare_total_distance_traveled(r1:StandardReplay, r2:StandardReplay, smoothing=0.7):

    def sum_distance(r:StandardReplay):
        assert 0 <= smoothing < 1
        pos_prev = np.array((0, 0))
        distance = 0
        data = r.data
        for event in data:
            pos_cur = smoothing*pos_prev + (1-smoothing)*np.array((event["x"], event["y"]))
            distance += np.linalg.norm(pos_prev - pos_cur)
            pos_prev = pos_cur
        return distance

    d1, d2 = sum_distance(r1), sum_distance(r2)
    difference = d2 - d1
    average = (d2 + d1) / 2
    normalized_difference = abs(difference/average)
    results = {
        "d1" : d1,
        "d2" : d2,
        "diff" : normalized_difference,
    }
    return results