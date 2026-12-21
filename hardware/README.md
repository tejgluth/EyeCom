# EyeCom hardware

The prototype uses a Raspberry Pi Zero 2 W mounted in the right temple, a Pi Camera Module 3 with the lens removed and a short M12 adapter, and a small 0.49-inch see-through display reflected into the right eye. A 3D-printed PETG frame holds the camera at about 12 mm from the eye.

## Subsystems

- **Capture:** 640x480 grayscale frames at 30 Hz, cropped around the eye to keep CPU load low.
- **Compute:** Pi Zero 2 W running the gaze pipeline; a lightweight model is used when the full calibration model is too slow.
- **Display:** 640x400 monochrome OLED behind a 45-degree combiner.
- **Power:** 1200 mAh LiPo in the left temple with a USB-C charge board and a 5 V boost converter.

See `bom.csv` for the parts list.
