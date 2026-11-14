
import numpy as np

from math_utils import shift_point_radial
from osu_utils import cs_to_radius

# Access text file
# Read text
# Separate [Difficulty] & [TimingPoints] & [HitObjects]
# Set parameters via [Difficulty]
# Ignore [TimingPoints] for now? Seems hard :<
# Parse [HitObjects] line-by-line and iterate to build state space

def load_osu_beatmap(file_path, target_width=512, target_height=384):
    """
    Parses a standard .osu plaintext file and extracts hit objects
    formatted for the OsuEnv environment.
    """
    hit_objects = []
    in_hit_objects_section = False

    # Standard osu! editor playfield dimensions
    OSU_WIDTH = 512.0
    OSU_HEIGHT = 384.0

    with open(file_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()

            # Skip empty lines or comments
            if not line or line.startswith("//"):
                continue

            # Check section headers
            if line.startswith("[") and line.endswith("]"):
                in_hit_objects_section = (line == "[HitObjects]")
                continue

            if in_hit_objects_section:
                parts = line.split(",")
                if len(parts) < 4:
                    continue

                # Extract basic parameters
                x = float(parts[0])
                y = float(parts[1])
                time_ms = float(parts[2])
                obj_type = int(parts[3])

                # Scale coordinates if your environment dimensions differ from standard 512x384
                scaled_x = (x / OSU_WIDTH) * target_width
                scaled_y = (y / OSU_HEIGHT) * target_height

                # Convert time from milliseconds to seconds
                time_sec = time_ms / 1000.0

                # Determine object radius (default standard circle radius is ~30-35 pixels)
                # TODO parse [Difficulty] CircleSize (CS) to calculate true radius
                radius = 30.0

                # We prioritize basic hit circles (bit 0) and slider heads (bit 1) as discrete click targets
                is_circle = (obj_type & 1) != 0
                is_slider = (obj_type & 2) != 0

                if is_circle or is_slider:
                    hit_objects.append({
                        "x": float(scaled_x),
                        "y": float(scaled_y),
                        "time": float(time_sec),
                        "radius": float(radius),
                        "state": 0  # 0 = unhit, 1 = hit successfully, 2 = missed
                    })

    # Ensure objects are strictly sorted chronologically by time
    hit_objects.sort(key=lambda obj: obj["time"])
    return hit_objects


def generate_osu_beatmap(width, height, notes, bpm=120, t_init=1.0, cs=None, radius=None):
    assert (cs is None) or (radius is None)
    if radius is None:
        if cs is None:
            cs = 4.0
        radius = cs_to_radius(cs)
    frequency = 60/bpm


    time = t_init
    time_delta = t_init
    time_snap_mode = np.random.choice((2, 4))

    pos = (np.random.uniform(width*0.25, width*0.75), np.random.uniform(height*0.25, height*0.75))
    bounds = ((0, width), (0, height))
    scale = (width+height)/2.0
    r = 0.0
    theta = np.random.uniform(0.0, 2.0*np.pi)

    stream_direction = np.random.choice((-1, 1))
    stream_angle = np.random.uniform(0.2*np.pi, 0.3*np.pi)
    stream_velocity = np.random.uniform(scale * 0.06, scale * 0.10)

    hit_objects = []
    for i in range(notes):

        time_snap = (time-t_init)/frequency % 1.0
        if (np.random.rand() < 0.3) and (time_snap == 0):
            time_snap_mode = 6 - time_snap_mode # switch modes
            stream_direction = np.random.choice((-1, 1))
            stream_angle = np.random.uniform(0.2*np.pi, 0.3*np.pi)
            stream_velocity = np.random.uniform(scale*0.06, scale*0.10)

        if time_snap_mode == 2: # 1/2 notes ; Jump mode
            r = np.random.uniform(scale*0.2, scale*0.5)
            theta = (theta + np.random.uniform(0.3*np.pi, 1.7*np.pi))  % (np.pi*2.0)
        elif time_snap_mode == 4: # 1/4 notes ; Stream mode
            r = stream_velocity
            if np.random.rand() < 0.15:
                stream_direction = - stream_direction
            theta = (theta + stream_angle*stream_direction)  % (np.pi*2.0)
        else:
            Exception("Unknown or unimplemented time_snap_mode")

        time_delta = frequency / time_snap_mode
        if hit_objects != []:
            time += time_delta

        x, y = shift_point_radial(pos, r, theta)
        if x < bounds[0][0] or x > bounds[0][1] or y < bounds[1][0] or y > bounds[1][1]:
            theta = (theta + np.pi)  % (np.pi*2.0)
            x, y = shift_point_radial(pos, r, theta)
        if x < bounds[0][0] or x > bounds[0][1] or y < bounds[1][0] or y > bounds[1][1]:
            theta = (theta + np.pi)  % (np.pi*2.0)
            x, y = shift_point_radial(pos, r, theta, bounds=bounds)
        pos = (x, y)

        hit_objects.append({
            "x": x,
            "y": y,
            "time": time,
            "radius": radius,
            "state": 0
        })
    return hit_objects
