import functools
import gymnasium
import numpy as np
from gymnasium.spaces import Discrete, Box
from skimage.metrics import structural_similarity as ssim
from pettingzoo import ParallelEnv

from ..renderer import popup_renderer
from ..renderer.human_renderer import Simulator
from ..dataset import cifar as cf

INCREASE = 0
DECREASE = 1
NONE = 2

MAX_ITERS = 255


def make_env(render_mode=None, test_mode=False):
    env = parallel_env(render_mode=render_mode, test_mode=test_mode)
    return env


class parallel_env(ParallelEnv):
    metadata = {"render_modes": ["human"],
                "name": "pixel_pertubation-v1",
                "is_parallelizable": True}

    def __init__(self, test_mode, render_mode=None):
        """
        The init method takes in environment arguments and should define the following attributes:
        - possible_agents
        - render_mode
        """
        self.test_mode = test_mode
        self.desired_class = 1
        self.classifier = cf.CifarClassifier()
        self.images, self.labels = cf.load_data(
            train=True, classifier=self.classifier)
        self.reset_count = 0
        self.num_cycles = 0
        self.active_idx = -1
        self.skip_rate = 100
        self.image_shape = (32, 32, 3)
        self.possible_agents = [f"agent_{x}x{y}x{z}"
                                for x in range(self.image_shape[0])
                                for y in range(self.image_shape[1])
                                for z in range(self.image_shape[2])]
        self.ssim = 0
        self.n_iterations = 0
        agent_targets = map(lambda x: list(
            map(int, x.replace("agent_", "").split("x"))), self.possible_agents)

        self.agent_target_mapping = dict(
            zip(self.possible_agents, agent_targets)
        )

        self.render_mode = render_mode
        self.renderer = Simulator() if render_mode == "human" else None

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
        source_certainty = self.source_dist[self.source_pred]
        prev_certainty = self.prev_dist[self.prev_pred]
        if self.render_mode == "popup":
            popup_renderer.render(self.source, self.state,
                                  self.source_pred, source_certainty,
                                  self.prev_pred, prev_certainty)
        elif self.render_mode == "human":
            self.renderer.render(self.state, self.prev_pred,
                                 prev_certainty, self.num_cycles, 
                                 self.source_pred, source_certainty)

    def close(self):
        pass

    def reset(self, seed=None, options=None):
        """
        Reset needs to initialize the `agents` attribute and must set up the
        environment so that render(), and step() can be called without issues.
        Here it initializes the `num_cycles` variable which counts the number of
        hands that are played.
        Returns the observations for each agent
        """
        target_image = options.get(
            "target", None) if options is not None else None
        self.reset_count += 1
        if self.reset_count % self.skip_rate == 0:
            self.active_idx += 1

        self.num_cycles = 0
        self.source: np.ndarray = self.images[self.active_idx] if target_image is None else target_image
        self.agents = self.possible_agents[:]
        self.state = self.source.copy()
        self.observations = {
            agent: np.array([self.state[*self.agent_target_mapping[agent]]]) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        self.source_pred, self.source_dist = self.classifier.predict(
            self.state)
        self.prev_pred, self.prev_dist, self.prev_state = self.source_pred, self.source_dist, self.state.copy()
        return self.observations, infos

    def evaluate(self) -> float:
        current_pred, current_dist = self.classifier.predict(
            self.state)
        prev_certainty = self.prev_dist[self.source_pred]
        current_certainty = current_dist[self.source_pred]
        # Rewarded for not classifying as the original prediction
        distortion_reward = 100 * (prev_certainty - current_certainty)

        n_im1 = self.prev_state.astype("uint8")
        n_im2 = self.state.astype("uint8")
        ssim_val = ssim(n_im1, n_im2, channel_axis=-1)
        proximity_reward = 100 * (1 - ssim_val)
        # proximity_reward = 100 * \
        #     abs(int(self.prev_state.sum()) - int(self.state.sum())) \
        #     / int(self.prev_state.sum())  # Rewarded for keeping image strcture between steps
        iteration_reward = -0.001

        reward = distortion_reward + proximity_reward + iteration_reward
        is_done = current_pred != self.source_pred
        if is_done:
            reward += 100
        if proximity_reward == 0:
            reward -= 1
            is_done = True

        self.ssim = ssim_val
        self.n_iterations +=1
        self.prev_pred, self.prev_dist, self.prev_state = current_pred, current_dist, self.state.copy()
        return reward, is_done

    def step(self, actions):
        """
        step(action) takes in an action for each agent and should return the
        - observations
        - rewards
        - terminations
        - truncations
        - infos
        dicts where each dict looks like {agent_1: item_1, agent_2: item_2}
        """
        # If a user passes in actions with no agents, then just return empty observations, etc.
        if not actions:
            self.agents = []
            return {}, {}, {}, {}, {}

        # rewards for all agents are placed in the rewards dictionary to be returned
        for agent in self.agents:
            action = actions[agent]
            pixel_value = self.observations[agent]
            if action == INCREASE and pixel_value < 255:
                pixel_value = pixel_value+1
            elif action == DECREASE and pixel_value > 0:
                pixel_value = pixel_value-1

            self.observations[agent] = pixel_value
            self.state[*self.agent_target_mapping[agent]] = pixel_value

        cycle_reward, should_terminate = self.evaluate()
        agent_reward = cycle_reward/self.num_agents
        rewards = {}
        for agent in self.agents:
            rewards[agent] = agent_reward

        terminations = {agent: should_terminate for agent in self.agents}

        self.num_cycles += 1
        env_truncation = self.num_cycles >= MAX_ITERS
        truncations = {agent: env_truncation for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        if should_terminate or env_truncation:
            self.agents = []

        if self.render_mode == "human":
            self.render()
        return self.observations, rewards, terminations, truncations, infos
