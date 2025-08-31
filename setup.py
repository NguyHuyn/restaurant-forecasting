from setuptools import setup, find_packages

setup(
    name="lstm-prediction-tool",
    version="1.0.0",
    description="Outil de prédiction LSTM optimisé pour séries temporelles",
    author="Votre Nom",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "pandas>=1.5.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0"
    ],
    python_requires=">=3.8",
)