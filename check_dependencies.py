#!/usr/bin/env python3
"""
Check if all required dependencies are installed correctly.
This script is used to verify that all necessary packages are available
before starting the Streamlit app.
"""

import importlib
import os
import sys

# List of required packages
REQUIRED_PACKAGES = [
    "streamlit",
    "opencv-python-headless",
    "numpy",
    "pandas",
    "matplotlib",
    "scikit-image",
    "scikit-learn",
    "tensorflow",
    "keras",
    "keras_preprocessing",
    "PIL",  # Pillow
    "seaborn",
    "requests",
    "tifffile",
    "imageio",
]

def check_package(package_name):
    """Check if a package is installed and can be imported."""
    try:
        if package_name == "PIL":
            # Special case for Pillow
            importlib.import_module("PIL")
        else:
            importlib.import_module(package_name)
        return True
    except ImportError:
        return False

def main():
    """Check all required packages and report any missing ones."""
    missing_packages = []
    
    # Print environment information
    port = os.environ.get("PORT", "Not set")
    print(f"Environment PORT: {port}")
    
    print("Checking required packages...")
    for package in REQUIRED_PACKAGES:
        if check_package(package):
            print(f"✅ {package} is installed")
        else:
            print(f"❌ {package} is NOT installed")
            missing_packages.append(package)
    
    if missing_packages:
        print("\n⚠️ The following packages are missing:")
        for package in missing_packages:
            print(f"  - {package}")
        print("\nPlease install the missing packages before running the app.")
        sys.exit(1)
    else:
        print("\n✅ All required packages are installed!")
        sys.exit(0)

if __name__ == "__main__":
    main()
