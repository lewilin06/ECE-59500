
import torch  # pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
from stable_baselines3 import PPO  # pip install stable-baselines3

from attributes import attributes as attr


# for implementing optimization algorithms for the policy
# [ATTRIBUTE] self.attributes.optimization
# [ATTRIBUTE] self.attributes.reward (?)