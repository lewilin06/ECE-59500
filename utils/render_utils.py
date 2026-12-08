
import pygame

from utils.math_utils import clamp


def draw_circle_alpha(target_surf, color, center, radius, width=0, alpha=1.0):
    if alpha <= 0 or radius <= 0:
        return

    r = int(round(radius))
    # Create a surface just large enough for the circle's diameter
    temp_surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)

    # Draw onto the local surface center (r, r) with full alpha
    rgba = (*color[:3], int(255*clamp(alpha, 0.0, 1.0)))
    pygame.draw.circle(temp_surf, rgba, (r, r), r, width=int(width))

    # Blit onto the main screen
    target_surf.blit(temp_surf, (int(center[0] - r), int(center[1] - r)))

def is_rendered(obj, env):
    # in_window: obj is within env.approach_time
    in_window = (obj["time"] - env.current_time < env.approach_time)

    # in_object_limit: obj respects env.max_objects
    max_render_index = env.hit_object_splits["prehit"] + env.max_objects
    in_object_limit = (max_render_index >= len(env.hit_objects)) or (obj["time"] < env.hit_objects[max_render_index]["time"])

    # is_recent: obj hasn't passed by and unrendered
    assert (obj["time_hit"] is None) == (obj["state"] == 0)
    is_recent = (obj["time_hit"] is None) or (env.current_time - obj["time_hit"] < env.judgement_visibility_time)

    # Check that all conditions are true
    return in_window and in_object_limit and is_recent
