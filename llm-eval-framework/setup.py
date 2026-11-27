from setuptools import setup, find_packages

setup(
    name="llm-eval-framework",
    version="1.0.0",
    description="Production evaluation framework for LLM-powered features",
    author="Haseeb Ahmad",
    author_email="haseb_ahmad@yahoo.com",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "openai>=1.30.0",
        "ragas>=0.1.9",
        "scikit-learn>=1.4.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
    ],
)
