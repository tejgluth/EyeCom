# Display link firmware

Most builds do not need this: the Pi draws straight to an OLED or framebuffer (`display.kind` in `config/glasses.toml`).

With `kind = "serial"`, the Pi instead sends cursor and click state to a separate display board as compact binary frames. That board draws the keyboard and cursor itself; all gaze processing stays on the Pi. No firmware for such a board is included here.

The wire format and reference encoder and decoder live in `eyecom/protocol.py` and are covered by unit tests.
