import functools
import gymnasium
import numpy as np
from gymnasium.spaces import Discrete, Box
from pettingzoo import AECEnv
from pettingzoo.utils import agent_selector, wrappers

from ..renderer import popup_renderer
from ..dataset import cifar as cf

INCREASE = 0
DECREASE = 1
NONE = 2

MAX_ITERS = 255


def make_env(render_mode=None, test_mode=False):
    internal_render_mode = render_mode if render_mode != "ansi" else "human"
    env = raw_env(render_mode=internal_render_mode, test_mode=test_mode)
    if render_mode == "ansi":
        env = wrappers.CaptureStdoutWrapper(env)
    env = wrappers.AssertOutOfBoundsWrapper(env)
    env = wrappers.OrderEnforcingWrapper(env)
    return env


class raw_env(AECEnv):
    metadata = {"render_modes": ["human"],
                "name": "pixel_pertubation-v1",
                "is_parallelizable": True}

    def __init__(self,  test_mode, render_mode):
        """
        The init method takes in environment arguments and
         should define the following attributes:
        - possible_agents
        - render_mode
        """
        self.test_mode = test_mode
        self.desired_class = 1
        self.target_class = 0
        self.images, self.labels = cf.load_data(
            train=True, target_class=self.target_class)
        self.classifier = cf.CifarClassifier()
        self.reset_count = 0
        self.num_cycles = 0
        self.active_idx = -1
        self.skip_rate = 100
        self.image_shape = (32, 32, 3)
        self.possible_agents = [f"agent_{x}x{y}x{z}"
                                for x in range(self.image_shape[0])
                                for y in range(self.image_shape[1])
                                for z in range(self.image_shape[2])]

        agent_targets = map(lambda x: list(
            map(int, x.replace("agent_", "").split("x"))), self.possible_agents)

        self.agent_target_mapping = dict(
            zip(self.possible_agents, agent_targets)
        )

        self.render_mode = render_mode

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        return Box(low=0, high=255, shape=(1,), dtype=np.uint8)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return Discrete(3)

    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn(
                "You are calling render method without specifying any render mode."
            )
            return
        if self.render_mode == "popup":
            source_certainty = self.source_dist[self.source_pred]
            prev_certainty = self.prev_dist[self.prev_pred]

            popup_renderer.render(self.source, self.observations,
                            self.source_pred, source_certainty,
                            self.prev_pred, prev_certainty)

    def observe(self, agent):
        return np.array([self.observations[*self.agent_target_mapping[agent]]])

    def close(self):
        pass

    def reset(self, seed=None, options=None):
        """
        Reset needs to initialize the following attributes
        - agents
        - rewards
        - _cumulative_rewards
        - terminations
        - truncations
        - infos
        - agent_selection
        """
        target_image = options.get("target", None) if options is not None else None
        self.reset_count += 1
        if self.reset_count % self.skip_rate == 0:
            self.active_idx += 1

        self.source: np.ndarray = self.images[self.active_idx] if target_image is None else target_image
        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self.observations = self.source.copy()

        self.num_cycles = 0
        self.source_pred, self.source_dist = self.classifier.predict(
            self.observations)
        self.prev_pred, self.prev_dist, self.prev_state = self.source_pred, self.source_dist, self.observations.copy()

        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()

    def evaluate(self) -> float:
        current_pred, current_dist = self.classifier.predict(
            self.observations)
        prev_certainty = self.prev_dist[self.source_pred]
        current_certainty = current_dist[self.source_pred]
        distortion_reward = 100 * (prev_certainty - current_certainty)

        proximity_reward = -100 * \
            abs(int(self.prev_state.sum()) - int(self.observations.sum())) \
            / int(self.prev_state.sum())
        prev_accuracy = self.prev_dist[self.desired_class]
        current_accuracy = current_dist[self.desired_class]
        accuracy_reward = 100*(current_accuracy - prev_accuracy)
        iteration_reward = -0.001

        reward = accuracy_reward + distortion_reward + \
            proximity_reward + iteration_reward
        is_done = current_pred != self.source_pred
        if is_done:
            reward += 100
        # print(reward, iteration_reward, proximity_reward,
        #       distortion_reward, accuracy_reward)
        if not self.test_mode and reward < -1:
            is_done = True

        self.prev_pred, self.prev_dist, self.prev_state = current_pred, current_dist, self.observations.copy()
        return reward, is_done

    def step(self, action):
        """
        step(action) takes in an action for the current agent (specified by
        agent_selection) and needs to update
        - rewards
        - _cumulative_rewards (accumulating the rewards)
        - terminations
        - truncations
        - infos
        - agent_selection (to the next agent)
        And any internal state used by observe() or render()
        """
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            self._was_dead_step(action)
            return

        agent = self.agent_selection
        self._cumulative_rewards[agent] = 0.0

        target_pixel = self.agent_target_mapping[agent]
        pixel_value = self.observations[*target_pixel]

        if action == INCREASE and pixel_value < 255:
            pixel_value = pixel_value+1
        elif action == DECREASE and pixel_value > 0:
            pixel_value = pixel_value-1

        self.observations[*target_pixel] = pixel_value
        # collect reward if it is the end of the cycle
        if self._agent_selector.is_last():
            cycle_reward, should_terminate = self.evaluate()
            agent_reward = cycle_reward/self.num_agents
            # rewards for all agents are placed in the .rewards dictionary
            for agent in self.agents:
                self.rewards[agent] = agent_reward

            self.num_cycles += 1
            # The truncations dictionary must be updated for all players.
            should_truncate = self.num_cycles >= MAX_ITERS
            # if should_truncate:
            #     print("truncating", self.num_cycles)
            self.truncations = {
                agent: should_truncate for agent in self.agents
            }
            # if should_terminate:
            #     print("terminating", self.num_cycles)
            self.terminations = {
                agent: should_terminate for agent in self.agents
            }
            self._accumulate_rewards()
        else:
            self._clear_rewards()

        self.agent_selection = self._agent_selector.next()

        if self.render_mode == "human":
            self.render()
