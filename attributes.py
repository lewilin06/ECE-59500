
import numpy as np  # primarily for np.inf
from dataclasses import dataclass


# [ATTRIBUTE] self.attributes (all of them :D)

# Hot swapping:
#   - string settings are done with arrays  |  change ONLY the index  |  Ex: ["none", "gaussian"][0])
#   - float settings are done with functions that take one input, normalized to [0.0, 1.0] where possible  |  change ONLY the input value, x  |  Ex: linear(0.5, a=255))

# When and how to use attributes:
#   - attributes are used to change fundamental behavior of our model, either through the environment, policy, or optimization methods
#   - note that attributes are hardcoded within this file, and cannot be changed during runtime!  TODO [Lincoln] is that actually true?


## Functions for setting numeric attribute values
def linear(x, a=1.0, b=0.0, low=0.0, high=1.0):
    assert low <= x <= high
    return a * x + b


# [ATTRIBUTE] noise (generic)
@dataclass(frozen=True)
class Noise:
    type: str = ["none", "gaussian"][0]
    strength: float = linear(0.0, high=np.inf)

# [ATTRIBUTE] self.attributes
@dataclass(frozen=True)
class Attributes:
    action: None = None
    observation: None = None
    reward: None = None
    policy: None = None
    optimization: None = None
attributes = Attributes()