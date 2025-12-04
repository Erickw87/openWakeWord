#!/bin/bash
# Quick fix script for NumPy compatibility issue in running container

echo "=========================================="
echo "Fixing NumPy compatibility issue..."
echo "=========================================="

# Check current NumPy version
echo -e "\nCurrent NumPy version:"
python -c "import numpy; print(f'NumPy: {numpy.__version__}')"

# Downgrade NumPy to 1.x
echo -e "\nDowngrading NumPy to 1.x..."
pip install "numpy<2" --force-reinstall -q

# Verify new version
echo -e "\nNew NumPy version:"
python -c "import numpy; print(f'NumPy: {numpy.__version__}')"

# Test imports
echo -e "\nTesting critical imports..."
python -c "
import torch
import torchmetrics
import openwakeword
print('✓ torch')
print('✓ torchmetrics')
print('✓ openwakeword')
print('\nAll imports successful!')
" 2>&1 | grep -E "✓|All imports"

echo -e "\n=========================================="
echo "Fix completed!"
echo "=========================================="
