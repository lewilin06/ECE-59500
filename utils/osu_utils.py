
def cs_to_radius(cs):
    assert cs < 11.0  # true upper limit: 85/7  (12 + 1/7)
    return (54.4 - 4.48 * cs) * 1.00041

def ar_to_seconds(ar):
    assert ar < 13.0 # true upper limit: 13
    return 1.2 + 0.12*(5-ar) if ar<5.0 else 1.2 - 0.15*(ar-5)

def od_to_hitwindows(od):
    assert od < 10.5 # true upper limit: 40/3  (13 + 1/3)
    return 0.080-0.006*od, 0.140-0.008*od, 0.200-0.010*od

def apply_ez(map_attributes):
    cs, ar, od, hp = map_attributes
    map_attributes_new = (cs*0.5, ar*0.5, od*0.5, hp*0.5)
    return map_attributes_new

def apply_hr(map_attributes):
    cs, ar, od, hp = map_attributes
    map_attributes_new = [cs*1.3, ar*1.4, od*1.4, hp*1.4]
    for i in range(4):
        map_attributes_new[i] = min(map_attributes_new[i], 10.0)
    return tuple(map_attributes_new)