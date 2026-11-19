
import math

def shift_point_radial(pos, r, theta, is_degrees=False, bounds=None):
    if is_degrees:
        theta = math.radians(theta)

    x, y = pos
    dx = r * math.cos(theta)
    dy = r * math.sin(theta)

    x += dx
    y += dy
    if bounds is not None:
        if x < bounds[0][0]:
            x = bounds[0][0]
        elif x > bounds[0][1]:
            x = bounds[0][1]
        if y < bounds[1][0]:
            y = bounds[1][0]
        elif y > bounds[1][1]:
            y = bounds[1][1]

    return x, y


def clamp(x, low, high):
    return max(min(x, high), low)


def get_angle(x0, y0, x1, y1):
    return math.atan2(y0 - y1, x1 - x0)
