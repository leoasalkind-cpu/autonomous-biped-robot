#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
sudo apt-get install -y python3-venv python3-scipy python3-serial python3-spidev python3-pil python3-numpy python3-picamera2 python3-simplejpeg alsa-utils unzip curl
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p models
model=vosk-model-small-en-us-0.15
if [[ ! -f "models/$model/am/final.mdl" ]]; then
    tmp=$(mktemp -d models/.download-XXXXXX)
    trap 'rm -rf -- "$tmp"' EXIT
    curl -fL --retry 2 "https://alphacephei.com/vosk/models/$model.zip" -o "$tmp/model.zip"
    unzip -q "$tmp/model.zip" -d "$tmp"
    test -s "$tmp/$model/am/final.mdl"
    if [[ -e "models/$model" ]]; then
        echo "Incomplete models/$model already exists. Move it aside and run setup again." >&2
        exit 1
    fi
    mv -- "$tmp/$model" models/
fi
if [[ ! -e sensors.local.json ]]; then
    cp sensors.example.json sensors.local.json
fi
.venv/bin/python -c 'import serial, spidev, vosk, server, hub; print("Sensor tools and dashboard hub ready.")'
