from setuptools import setup, find_packages 

setup(
    name = "MemEvol",
    version = "0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch",
        "transformers",
        "sentence-transformers",
        "faiss-cpu",
        "scikit-learn",
        "tqdm",
        "numpy"
    ],
    entry_points={
        "console_scripts": [
            "amc=amc.cli:main",
            "amc-analyze=amc.scripts.analyze_results:main",
            "amc-aggregate=amc.scripts.aggregate_runs:main",
            "amc-plot=amc.scripts.plot_results:main",
            "amc-plot-aggregate=amc.scripts.plot_aggregate:main"
        ],
    },
)