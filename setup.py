"""
Package setup for house_price_prediction.
"""

from setuptools import setup, find_packages

setup(
    name="house_price_prediction",
    version="1.0.0",
    description="Production-grade house price prediction system using the Ames Housing dataset.",
    author="Akash Khairal",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "pandas>=2.0",
        "numpy>=1.24",
        "scikit-learn>=1.3",
        "xgboost>=2.0",
        "shap>=0.44",
        "matplotlib>=3.7",
        "seaborn>=0.13",
        "fastapi>=0.100",
        "uvicorn>=0.30",
        "pydantic>=2.0",
        "mlflow>=2.10",
        "joblib>=1.3",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0",
            "httpx>=0.27",
        ],
    },
    entry_points={
        "console_scripts": [
            "train=scripts.run_training:main",
        ],
    },
)
