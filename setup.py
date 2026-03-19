#!/usr/bin/env python3
"""
Setup configuration for TITAN framework.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="titan-framework",
    version="1.1.0",
    author="Robin Sandhu",
    author_email="",
    description="A Standardized Framework for Clinical Prediction Model Development",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/robin-sandhu/testing-titan",
    packages=find_packages(exclude=["tests", "tests.*", "benchmarks", "benchmarks.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "shap>=0.41.0",
        "statsmodels>=0.13.0",
        "pingouin>=0.5.0",
        "lifelines>=0.27.0",
        "openpyxl>=3.0.0",
        "networkx>=2.6.0",
        "joblib>=1.1.0",
        "fpdf2>=2.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov",
            "black",
            "flake8",
            "mypy",
        ],
        "medical": [
            "scispacy>=0.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "titan=TITAN:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.json", "*.json.gz", "*.md"],
    },
    zip_safe=False,
)
