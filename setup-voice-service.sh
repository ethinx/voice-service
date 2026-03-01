#!/bin/bash
# Voice Service Setup and Installation Script
# Run this on the HOST machine (not in container)

set -e

echo "=== Voice Service Setup ==="
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.9 or higher."
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "✓ Python version: $PYTHON_VERSION"

# Check for GPU
if command -v nvidia-smi &> /dev/null; then
    echo "✓ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    HAS_GPU=true
else
    echo "⚠ No NVIDIA GPU detected. Will use CPU (slower)."
    HAS_GPU=false
fi

# Create virtual environment
VENV_DIR="$HOME/repo/ai/nanoclaw-space/voice-service/.voice-service-venv"
if [ ! -d "$VENV_DIR" ]; then
    echo ""
    echo "Creating virtual environment at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

# Activate virtual environment
source "$VENV_DIR/bin/activate"

echo ""
echo "Installing Python packages..."
pip install --upgrade pip

# Install requirements
pip install -r voice-requirements.txt

# Install Flash Attention if GPU available
if [ "$HAS_GPU" = true ]; then
    echo ""
    echo "Installing Flash Attention 2 for better performance..."
    pip install flash-attn --no-build-isolation || echo "⚠ Flash Attention installation failed (optional)"
fi

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To start the voice service, run:"
echo "  $VENV_DIR/bin/python voice-service.py"
echo ""
echo "Or use the start script:"
echo "  ./start-voice-service.sh"
