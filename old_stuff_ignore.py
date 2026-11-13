
import time
import math
from typing import TYPE_CHECKING

import Box2D
from Box2D.b2 import (
    circleShape,
    contactListener,
)

import numpy as np

import gymnasium as gym
from gymnasium.spaces import Tuple, Box, Discrete
from gymnasium.error import DependencyNotInstalled
from gymnasium.experimental.functional import ActType, FuncEnv
from gymnasium.utils import EzPickle

if TYPE_CHECKING:
    import pygame


class ContactDetector(contactListener):
    def __init__(self, env):
        contactListener.__init__(self)
        self.env = env

    def BeginContact(self, contact):
        if (
            self.env.lander == contact.fixtureA.body
            or self.env.lander == contact.fixtureB.body
        ):
            self.env.game_over = True
        for i in range(2):
            if self.env.legs[i] in [contact.fixtureA.body, contact.fixtureB.body]:
                self.env.legs[i].ground_contact = True

    def EndContact(self, contact):
        for i in range(2):
            if self.env.legs[i] in [contact.fixtureA.body, contact.fixtureB.body]:
                self.env.legs[i].ground_contact = False


class OsuBotParams:
    """Parameters for the jax OsuBot environment."""

    # environmental parameters
    circle_radius = 0.07 # TODO write an external conversion for this
    slider_tick_scale_factor = 1.5 # TODO unknown true value
    playfield_width = None # TODO unknown true value; add handling to state/action spaces
    playfield_height = None # TODO unknown true value; add handling to state/action spaces

    # agentic parameters
    cursor_accel_noise_factor = 0.05
    reaction_time = 0.2
    sample_period = 0.001


class OsuBot(gym.Env, EzPickle):

    # TODO should I use gym spaces or np arrays?

    # gym.spaces.Box # for real-valued entries (e.g. cursor x & y; should circle positions be real or discrete? Are real-valued states learned with more structure?)
    # gym.spaces.Discrete # for discrete entries (e.g. circle vs. slider tick)
    # gym.spaces.Tuple # for joining spaces, possibly of mixed type

    state_space_list = { # TODO note count handling
        "twoNote" : Box(-1, 1, shape=(4,2)),  # (dx, dy, r, dt),upcoming_notes | dx, dy, and r normalized to the playfield dimensions, dt in seconds
        "nNote-absolute" : Box(0, 1, shape=(4,8)),  # (x, y, r, t),all_notes | x, y, and r normalized to the playfield dimensions, t in seconds
        "twoNote-reactionTime" : Box(-1, 1, shape=(4,2,200)),  # (dx, dy, r, dt),upcoming_notes,reaction_time_ms | dx, dy, and r normalized to the playfield dimensions, dt in seconds
    }
    observation_space_list = { # TODO I would love if hitObject observation were an unordered, unbounded set... idk how this would work tho?
        "twoNote" : Box(-1, 1, shape=(4,2)),  # (dx, dy, r, dt),upcoming_notes | dx, dy, and r normalized to the playfield dimensions, dt in seconds
        "twoNote-absolute" : Box(0, 1, shape=(4,2)),  # (x, y, r, t),upcoming_notes | x, y, and r normalized to the playfield dimensions, t in seconds
    }
    action_space_aim_list = { # TODO hard bounds are not realistic. Consider better options of constraining actions (e.g. work minimization/balance, where work increases linearly at low force and exponentially at high force? idk check some basic biomechanics)
        "pos" : Box(0, 1, shape=(2,)),  # (x, y)
        "vel-bounded" : Box(-1, 1, shape=(2,)),  # (x, y)
        "vel-bounded-radial" : Box(0, 1, shape=(2,)),  # (\theta, r)
        "accel-bounded" : Box(-1, 1, shape=(2,)),  # (d^2 x, d^2 y)
    }
    action_space_tap_list = {
        "exact" : Discrete(2),  # (1[tap])
    }

    state_space = state_space_list["twoNote"] # TODO do I actually even need a defined state space? I mean, may be helpful for conceptual consistency, but not actually used in the code
    observation_space = observation_space_list["twoNote"]
    action_space_aim = action_space_aim_list["pos"]
    action_space_tap = action_space_tap_list["exact"]
    action_space = Tuple((action_space_aim, action_space_tap))

    def __init__(
        self,
        params: OsuBotParams = OsuBotParams,
    ):
        EzPickle.__init__(
            self,
            params,
        )

        # TODO make and use .osu conversion

        # TODO NOTE simplified hit mechanics assumed for initial testing VVV
        self.world = Box2D.b2World(gravity=(0, 0))
        self.t = 0.0
        self.dt = 0.001
        self.next_object = 0
        # TODO maybe make an infinite test map generator if this can work with infinite horizon learning
        self.objects = np.array([[1.5, 0.1, 0.1, 0.05], [2.0, 0.3, 0.2, 0.05], [3.0, 0.9, 0.9, 0.05]]) # TODO [0, 1] -> playfield conversion

