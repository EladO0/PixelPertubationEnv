from stable_baselines3.common.callbacks import BaseCallback
import functools
from math import ceil
import sys
import os
from datetime import datetime


def print_progress_bar(iteration: int, total: int, length: int = 30, fill='█'):
    percent = f"{100 * (iteration / float(total)):.1f}"
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    sys.stdout.write(f'\r#{iteration:,}/{total:,} |{bar}| {percent}%\n')


class PPOLogger(BaseCallback):
    def __init__(self, print_freq=1, verbose=2):
        super().__init__(verbose)
        self.print_freq = print_freq
        self.cycles = 0

    @functools.lru_cache(maxsize=None)
    def calc_settings(self):
        min_steps = self.model.n_envs
        total_cycles = ceil(self.model._total_timesteps / min_steps)
        n_cycles = max(total_cycles, self.model.n_steps)
        return n_cycles, self.print_freq * self.model.n_steps

    def _on_step(self) -> bool:
        self.cycles += 1
        total_cycles, freq = self.calc_settings()
        if self.cycles % freq == 0:
            os.system("cls")
            print_progress_bar(self.cycles, total_cycles)
        return True


def time_it(func):
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        result = func(*args, **kwargs)
        end_time = datetime.now()
        seconds_elapsed = (end_time - start_time).total_seconds()
        print(
            f"Function {func.__name__} Ran for {seconds_elapsed:.2f} seconds")

        return result
    return wrapper
