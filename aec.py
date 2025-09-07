from pixel_pertubation_env import aec_env, PPOLogger, time_it
from pixel_pertubation_env.dataset import cifar as cf

from stable_baselines3 import PPO
import supersuit as ss
from pettingzoo.utils import aec_to_parallel

save_dir = "models/aec"


@time_it
def run():
    env = aec_env.make_env(render_mode="popup")
    env.reset(seed=42)
    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()
        if termination or truncation:
            break
        action = env.action_space(agent).sample()
        env.step(action)
    env.close()


@time_it
def train(timesteps=5_000_000):
    env = aec_env.make_env(render_mode="popup")
    env = aec_to_parallel(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, 1, base_class="stable_baselines3")

    model = PPO("MlpPolicy", env, verbose=2, n_steps=10)
    model.learn(total_timesteps=timesteps, callback=PPOLogger())
    model.save(f"{save_dir}/ppo_policy_{timesteps:,}")


def test():
    model = PPO.load(f"{save_dir}/ppo_policy_5,000,000.zip")
    env = aec_env.make_env(render_mode="popup", test_mode=True)
    images, labels = cf.load_data(train=False, target_class=0)

    @time_it
    def process(image):
        env.reset(seed=42, options={"target": image})
        for agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            if termination or truncation:
                break
            action = model.predict(observation, deterministic=True)[0]
            env.step(action)

    for image in images:
        process(image)
        env.render()
    env.close()


# train()
test()
