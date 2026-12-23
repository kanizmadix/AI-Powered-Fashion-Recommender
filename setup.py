from setuptools import setup, find_namespace_packages

setup(
    name="fashion-recommender",
    version="0.1.0",
    packages=find_namespace_packages(include=["*"]),
    package_dir={"": "."},
    install_requires=[
        "networkx>=3",
        "streamlit>=1.55,<2",
        "numpy>=1.26,<3",
        "pandas>=2.2,<3",
        "plotly>=5.18.0",
        "matplotlib>=3.7.1",
        "statsmodels>=0.14.1",
        "joblib>=1.3.2",
        "scikit-learn>=1.0.2",
        "fastapi>=0.115,<1",
        "uvicorn>=0.27.0",
        "python-dotenv>=1.0.0",
        "httpx>=0.27.0",
    ],
    python_requires=">=3.11",
)
