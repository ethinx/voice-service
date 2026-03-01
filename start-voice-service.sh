#!/bin/bash
# Start Voice Service
# Run this on the HOST machine

VENV_DIR="$HOME/repo/ai/nanoclaw-space/voice-service/.voice-service-venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "❌ Virtual environment not found. Please run setup-voice-service.sh first."
    exit 1
fi

export PATH="/opt/homebrew/bin:$PATH"

echo "Starting Voice Service API on port 8765..."
source "$VENV_DIR/bin/activate"
ls -al $VENV_DIR/bin/activate
python voice-service.py
