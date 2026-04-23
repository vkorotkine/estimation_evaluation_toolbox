from setuptools import setup, find_packages

setup(
    name="estimation_evaluation_toolbox",
    version="0.0.1",
    description="Tools to run estimators and process their outputs. ",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.2",
        "scipy>=1.7.1",
        "matplotlib>=3.4.3",
        "seaborn>=0.11.2",
    ],
    url="https://bitbucket.org/decargroup/estimation_evaluation_toolbox",
)