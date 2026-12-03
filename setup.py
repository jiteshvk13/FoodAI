from setuptools import setup, find_packages

with open("requirements.txt", "r") as f:
    requirements = f.read().splitlines()


setup(
    name="Food-AI",
    version="0.1",
    author="Jitesh",
    description="Food Recipe and Nutritional Value Generator",
    packages=find_packages(),
    install_requires=requirements,
)
