from setuptools import setup, find_packages

setup(
    name="pixel_pertubation_env",
    version="1",
    packages=find_packages(),
    install_requires=[
        "gymnasium == 1.1.1",
        "matplotlib == 3.10.1",
        "numpy == 2.1.3",
        "pettingzoo == 1.24.3",
        "tensorflow == 2.19.0",
        "stable-baselines3 >= 2.0.0",
        "supersuit >= 3.9.0",
        "scikit-image",
        "pygame"
    ],     
)


# package
# |
# |
# |_____env.py
# |_____ renderer.py
# |_____package
#             |
#             |___cifar.py
#             |___mnist.py
