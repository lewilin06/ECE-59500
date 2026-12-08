
import numpy as np  # primarily for np.inf
from dataclasses import dataclass


# [ATTRIBUTE] self.attributes (all of them :D)

# Hot swapping:
#   - string settings are done with arrays  |  change ONLY the index  |  Ex: ["none", "gaussian"][0])
#   - float settings are done with functions that take one input, normalized to [0.0, 1.0] where possible  |  change ONLY the input value, x  |  Ex: linear(0.5, a=255))

# When and how to use attributes:
#   - attributes are used to change fundamental behavior of our model, either through the environment (e.g. spaces, transition function) or agent (e.g. policy, optimization methods)
#   - note that attributes are hardcoded within this file, and cannot be changed during runtime!  TODO [Lincoln] is that actually true?


## Functions for setting numeric attribute values
def linear(x, a=1.0, b=0.0, low=0.0, high=1.0):
    assert low <= x <= high
    return a * x + b


# [ATTRIBUTE] noise (generic)
@dataclass(frozen=True)
class Noise:  # used in [self.attributes.action.aim, self.attributes.action.click]; not all settings are supported
    # TODO NOTE [Lincoln] attribute for something like "limited focus" that increases noise to all action types when using focus (e.g. difficult reading makes aim and tapping less precise, even if they can read it perfectly fine)
    type: str = ["none", "gaussian"][0]
    strength: float = linear(0.0, high=np.inf)

# [ATTRIBUTE] self.attributes.action.aim
@dataclass(frozen=True)
class Aim:
    space: str = ["position", "velocity", "acceleration"][0]  # currently supports space(s) [0], but not space(s) [1, 2]
    noise: Noise = Noise()  # currently supports noise type(s) [0], but not type(s) [1]
    # NOTE: ^^ this is noise present in the step() function, *not* noise induced by a stochastic policy
# [ATTRIBUTE] self.attributes.action.click
@dataclass(frozen=True)
class Click:
    automated: bool = ["auto_click"][0]  # policies that handle click actions are not yet supported...
    space: str = ["position", "velocity", "acceleration"][0]  # currently supports space(s) [0], but not space(s) [1, 2]
    noise: Noise = Noise()  # currently supports noise type(s) [0], but not type(s) [1]
    # NOTE: ^^ this is noise present in the step() function, *not* noise induced by a stochastic policy
# [ATTRIBUTE] self.attributes.action
@dataclass(frozen=True)
class Action:
    aim: Aim = Aim()
    click: Click = Click()

# [ATTRIBUTE] self.attributes
@dataclass(frozen=True)
class Attributes:
    action: Action = Action()
    observation: None = None
    reward: None = None
    policy: None = None
    optimization: None = None
attributes = Attributes()