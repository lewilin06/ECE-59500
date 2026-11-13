
def cs_to_radius(cs):
    return (54.4 - 4.48 * cs) * 1.00041

def apply_ez(map_attributes):
    cs, ar, od, hp = map_attributes
    map_attributes_new = (cs/2, ar/2, od/2, hp/2)
    return map_attributes_new

def apply_hr(map_attributes):
    cs, ar, od, hp = map_attributes
    map_attributes_new = [cs * 1.3, ar * 1.4, od * 1.4, hp * 1.4]
    for i in range(4):
        map_attributes_new[i] = min(map_attributes_new[i], 10.0)
    return tuple(map_attributes_new)