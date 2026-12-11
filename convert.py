
import numpy as np

from utils.math_utils import shift_point_radial
from utils.osu_utils import cs_to_radius

def build_map_dataset():
    pass  # TODO grab paths from get_beatmap_paths() -> build a list with a mix of sampled paths and randomly generated beatmaps


def load_osu_beatmap(file_path, target_width=512, target_height=384):
    """
    Parses a standard .osu plaintext file and extracts hit objects
    formatted for the OsuEnv environment.
    """
    hit_objects = []
    hp = None
    cs = None
    od = None
    ar = None

    in_hit_objects_section = False
    in_difficulty_section = False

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
                in_difficulty_section = (line == "[Difficulty]")
                continue

            if in_difficulty_section:
                parts = line.split(":")
                assert len(parts) == 2
                type, value = parts
                if type == "HPDrainRate":
                    continue # not yet implemented...
                elif type == "CircleSize":
                    cs = float(value)
                elif type == "OverallDifficulty":
                    od = float(value)
                elif type == "ApproachRate":
                    ar = float(value)

            if in_hit_objects_section: # TODO sliders
                parts = line.split(",")
                if len(parts) < 4:
                    continue

                # Extract basic parameters
                x = float(parts[0])
                y = float(parts[1])
                time_ms = float(parts[2])
                obj_type = int(parts[3])

                # Scale coordinates if the environment dimensions differ from standard 512x384
                scaled_x = (x / OSU_WIDTH) * target_width
                scaled_y = (y / OSU_HEIGHT) * target_height

                # Convert time from milliseconds to seconds
                time_sec = time_ms / 1000.0

                # Determine object radius
                radius = cs_to_radius(cs)

                # We prioritize basic hit circles (bit 0) and slider heads (bit 1) as discrete click targets
                is_circle = (obj_type & 1) != 0
                is_slider = (obj_type & 2) != 0
                is_spinner = None  # not yet implemented...

                if is_circle or is_slider:
                    hit_objects.append({
                        "id": len(hit_objects),
                        "x": float(scaled_x),
                        "y": float(scaled_y),
                        "time": float(time_sec),
                        "time_hit": None,
                        "radius": float(radius),
                        "state": 0  # 0 = unhit, 1 = hit successfully, 2 = missed
                    })

    # Ensure objects are strictly sorted chronologically by time
    hit_objects.sort(key=lambda obj: obj["time"])
    return hit_objects, {"hp":hp, "cs":cs, "od":od, "ar":ar}

def get_beatmap_paths():
    pass  # TODO go through the osu_beatmaps folder and build a properly formatted dictionary of [map file path] -> [list of replay paths]


def generate_osu_beatmap(width=512, height=384, notes=65, bpm=120, t_init=1.0, stream_scale=0.7, jump_scale=0.7, cs=None, radius=None):
    assert (cs is None) or (radius is None)
    if radius is None:
        if cs is None:
            cs = 4.0
        radius = cs_to_radius(cs)
    
    frequency = 60/bpm

    time = t_init
    time_delta = 0.0
    time_snap_mode = np.random.choice((2, 4))

    pos = (np.random.uniform(width*0.25, width*0.75), np.random.uniform(height*0.25, height*0.75))
    bounds = ((0, width), (0, height))
    scale = (width+height)/2.0
    r = 0.0
    theta = np.random.uniform(0.0, 2.0*np.pi)

    def sample_stream_parameters():
        return np.random.choice((-1, 1)), np.random.uniform(stream_scale*0.3*np.pi, stream_scale*0.45*np.pi), np.random.uniform(stream_scale*scale*0.12, stream_scale*scale*0.16)
    stream_direction, stream_angle, stream_velocity = sample_stream_parameters()

    hit_objects = []
    for _ in range(notes):

        time_snap = (time-t_init)/frequency % 1.0
        if (np.random.rand() < 0.6) and (time_snap <= 0.001 or time_snap >= 0.999):
            time_snap_mode_new = np.random.choice((2, 4))
            if time_snap_mode_new != time_snap_mode:
                time_snap_mode = time_snap_mode_new
                stream_direction, stream_angle, stream_velocity = sample_stream_parameters()

        if time_snap_mode == 2: # 1/2 notes ; Jump mode
            r = np.random.uniform(jump_scale*scale*0.4, jump_scale*scale*0.6)
            theta = (theta + np.random.uniform(0.3*np.pi, 1.7*np.pi))  % (np.pi*2.0)
        elif time_snap_mode == 4: # 1/4 notes ; Stream mode
            r = stream_velocity
            if np.random.rand() < 0.18:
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
            "id": len(hit_objects),
            "x": x,
            "y": y,
            "time": time,
            "time_hit": None,
            "radius": radius,
            "state": 0
        })
    return hit_objects

def get_default_generation_options(episode, num_episodes):
    diff = (episode + 1) / (num_episodes + 1) if num_episodes > 1 else 0.5
    cs = np.random.uniform(2.0 * diff + 2.5, 1.2 * diff + 4.0)
    ar = np.random.uniform(2.0 * diff + 7.5, 1.5 * diff + 8.5)
    od = np.random.uniform(2.0 * diff + 7.0, 1.5 * diff + 8.5)
    hp = np.random.uniform(2.0 * diff + 2.5, 2.5 * diff + 3.5)
    beatmap_generation_options = {
        "notes": 33 + 8 * int(8 * diff),
        "bpm": np.random.uniform(120 * diff + 30, 180 * diff + 45),
        "map_params": {"hp": hp, "cs": cs, "od": od, "ar": ar},
        "jump_scale": np.random.uniform(0.3 * diff + 0.4, 0.5 * diff + 0.5),
        "stream_scale": np.random.uniform(0.4 * diff + 0.05, 1.0 * diff ** 2 + 0.5 * diff + 0.2),
    }
    return beatmap_generation_options
