import sys
from importlib import import_module

MODULES = [
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "statsmodels",
    "matplotlib",
    "yaml",
    "pytest",
]


def main():
    print(f"Python {sys.version.split()[0]}")
    print(f"Environment: {sys.prefix}")
    for name in MODULES:
        module = import_module(name)
        print(f"{name:<12} {module.__version__}")



if __name__ == "__main__":
    main()