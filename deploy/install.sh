#!/usr/bin/env bash
# Sets up EyeCom on a Raspberry Pi Zero 2 W running 64-bit Raspberry Pi OS.
# Run from the repository: ./deploy/install.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$(uname -m)" != "aarch64" ]; then
    echo "This needs 64-bit Raspberry Pi OS: TensorFlow Lite has no 32-bit build." >&2
    exit 1
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-picamera2 python3-gpiozero python3-lgpio
sudo raspi-config nonint do_i2c 0

# picamera2 comes from apt, so the environment has to see system packages.
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e '.[device]'
.venv/bin/python -m eyecom.device.main --benchmark

sed -e "s|@USER@|$USER|" -e "s|@DIR@|$PWD|g" deploy/eyecom.service | sudo tee /etc/systemd/system/eyecom.service >/dev/null
sudo systemctl daemon-reload
echo "Installed. Edit config/glasses.toml for your display, then start it with:"
echo "  sudo systemctl enable --now eyecom"
