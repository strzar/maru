from setuptools import setup, find_packages

# Read dependencies from requirements.txt
with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="maru",
    version="0.1.0",
    author="Efstratios Zaradoukas, Yuxiao Li, Davide Gabrielli, Gjergji Kasneci",
    url="https://github.com/strzar/maru",
    description="Mode-Avoiding Unlearning via Negative-Order Renyi Divergence (built on OpenUnlearning).",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    license="MIT",
    packages=find_packages(),
    install_requires=requirements,  # Uses requirements.txt
    extras_require={
        "lm-eval": [
            "lm-eval==0.4.12",
        ],  # Install using `pip install ".[lm-eval]"`
        "dev": [
            "pre-commit==4.0.1",
            "ruff==0.6.9",
        ],  # Install using `pip install ".[dev]"`
    },
    python_requires=">=3.11",
)
