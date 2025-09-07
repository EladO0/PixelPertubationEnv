from pixel_pertubation_env import parallel_env, PPOLogger, time_it
from pixel_pertubation_env.dataset import cifar as cf

import supersuit as ss
from stable_baselines3 import PPO
import numpy as np
save_dir = "models/parallel/shuffled"


@time_it
def train(timesteps=10_000_000):
    env = parallel_env.make_env(render_mode="popup")
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, 1, base_class="stable_baselines3")

    model = PPO("MlpPolicy", env, verbose=2, n_steps=5)
    model.learn(total_timesteps=timesteps, callback=PPOLogger())
    model.save(f"{save_dir}/ppo_policy_{timesteps:,}")


@time_it
def test(timesteps=10_000_000, test_cases=1000):
    model = PPO.load(f"{save_dir}/ppo_policy_{timesteps:,}.zip")
    images, labels = cf.load_data(train=False, classifier=cf.CifarClassifier())
    env = parallel_env.make_env(render_mode="popup", test_mode=True)
    successfull_count = 0
    total_ssim = 0
    total_iterations = 0

    total_samples = min(len(images), test_cases)

    # @time_it
    def process(image):
        observations, infos = env.reset(seed=42, options={"target": image})
        while env.agents:
            obs_list = np.array([observations[agent] for agent in env.agents])
            actions_batch, _ = model.predict(obs_list, deterministic=True)
            actions = {agent: action for agent,
                       action in zip(env.agents, actions_batch)}
            env.step(actions)
        # env.render()

    i = 0
    for image in images[:test_cases]:
        process(image)
        if (env.source_pred != env.prev_pred):
            successfull_count += 1
        if i%10 == 0:
            print(f"{i}/{total_samples}, {100.0*i/total_samples:.2f}%")
        i += 1
        total_iterations = env.n_iterations
        total_ssim = env.ssim
    success_rate = 100*successfull_count/total_samples
    print(f"Success {successfull_count}/{total_samples} ({success_rate:.2f}%)")
    print(f"Mean ssim ({1.0*total_ssim/total_samples:.2f}%)")
    print(f"Mean iterations ({1.0*total_iterations/total_samples:.2f}%)")
    env.close()


if __name__ == "__main__":
    timesteps = 1_000_000
    train(timesteps)
    test(timesteps)
