# EyeCom

EyeCom is a pair of low-cost AR glasses that let people with ALS type and communicate with their eyes. A small camera watches one eye, a gaze network on a Raspberry Pi Zero 2 W works out where it is looking, and holding your gaze on a key types it.

The gaze network is a compact DenseElNet, quantized to 8-bit integers and run with TensorFlow Lite.

## Try it on a computer

You need Python 3.11 or 3.12. The simulator shows the glasses' keyboard on your screen and tracks your eyes with your webcam, using the method from my earlier project, [Gaze Mouse Control](https://github.com/tejgluth/gaze-mouse-control): OpenCV and MediaPipe track the irises, and an SVR regression maps gaze to the screen.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-sim.txt
python simulate.py
```

Look at each of the nine dots until it moves, then hold your gaze on a key for 0.8 seconds to type it. Keep your head still after calibrating. On macOS, allow your terminal under System Settings -> Privacy & Security -> Camera.

| Command | What it does |
|---|---|
| `python simulate.py` | Type with your eyes through the webcam |
| `python simulate.py --tracker model` | Same, but the glasses' own DenseElNet reads a crop of your eye (works best fine-tuned on your eyes, see below) |
| `python simulate.py --input mouse` | The mouse pointer stands in for your gaze; no webcam needed |
| `python simulate.py --input demo` | A rendered eye calibrates and types by itself through the full glasses software |

Keys: **Esc** quit, **C** recalibrate, **P** pause, **D** show the camera. Add `--size 640x400` to match a glasses display, or see `--help` for the rest.

## Run it on the glasses

On a Raspberry Pi Zero 2 W with 64-bit Raspberry Pi OS:

```sh
git clone https://github.com/tejgluth/EyeCom.git && cd EyeCom
./deploy/install.sh
```

Set your display and camera crop in `config/glasses.toml`, then run `sudo systemctl enable --now eyecom`. The first start calibrates and saves the result. A short press of the temple button pauses; holding it for 1.5 seconds recalibrates. `python -m eyecom.device.main --benchmark` times the gaze network on your Pi.

## How it works

```
camera -> DenseElNet (iris + pupil) -> calibration -> smoothing -> dwell -> keyboard -> display
```

The simulator and the glasses run the same session, keyboard and calibration code. Only the camera, tracker and display change.

## Fine-tuning the gaze model

The bundled model was trained on rendered eyes. To record your own eyes and fine-tune it:

```sh
python -m training.record_eyes --out recordings/me.npz
pip install tensorflow==2.19.1
python -m training.train_gaze_net --real recordings/me.npz \
    --init models/dense_el_net_weights.npz --images 6000 --epochs 6 --out models/my_gaze_net.tflite
python simulate.py --tracker model --model models/my_gaze_net.tflite
```

Recordings and `models/my_*` are gitignored. On the glasses, use images from the glasses camera rather than a webcam.

## Status

- The bundled gaze network was trained only on rendered eyes, and its accuracy has not been measured on people.
- The display, button, LED and battery code is tested against simulated hardware. Check it on your own build before relying on it.
- Self-correcting calibration (`--adapt`) is experimental. It has only been tested in simulation.
- This is a prototype and not a medical device.

## Repository layout

- `simulate.py`: the desktop simulator
- `eyecom/`: tracking, calibration, typing and word prediction; `eyecom/device/` runs the Pi hardware
- `training/`: trains, fine-tunes and quantizes the gaze network, and records eyes for it
- `models/`: the trained TensorFlow Lite model and its test results
- `config/`, `deploy/`: glasses settings and Pi installer
- `tools/`: synthetic trace generation, session replay and field evaluation
- `hardware/`, `firmware/`, `optics/`: parts list, display link notes and COMSOL scan analysis
- `tests/`: run with `python -m unittest discover -s tests`
