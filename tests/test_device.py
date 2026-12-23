import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from eyecom import protocol
from eyecom.config import CameraConfig, ControlsConfig, DisplayConfig, PowerConfig, load_config
from eyecom.device.camera import crop_frame
from eyecom.device.controls import Controls
from eyecom.device.display import FramebufferDisplay, OledDisplay, SerialDisplay
from eyecom.device.main import load_saved, save_calibration
from eyecom.device.power import Battery, FrameRateGovernor, read_temperature
from eyecom.calibration import CalibrationModel
from eyecom.session import CALIBRATING, PAUSED, Session

try:
    import gpiozero
    from gpiozero.pins.mock import MockFactory, MockPWMPin
except ImportError:
    gpiozero = None
try:
    import luma.oled
except ImportError:
    luma = None

ROOT = Path(__file__).resolve().parent.parent


class ConfigTests(unittest.TestCase):
    def test_shipped_config_loads(self):
        config = load_config(ROOT / "config" / "glasses.toml")
        self.assertEqual(config.display.size, (128, 64))
        self.assertEqual(config.controls.button_pin, 27)

    def test_typos_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.toml"
            path.write_text("[display]\nsizes = [1, 2]\n")
            with self.assertRaisesRegex(ValueError, "display.sizes"):
                load_config(path)


class CameraTests(unittest.TestCase):
    def test_crop_and_flip(self):
        frame = np.arange(12, dtype=np.uint8).reshape(3, 4)
        view = crop_frame(frame, CameraConfig(crop=(1, 1, 2, 2), flip=True))
        self.assertEqual(view.tolist(), [[6, 5], [10, 9]])
        with self.assertRaises(ValueError):
            crop_frame(frame, CameraConfig(crop=(3, 0, 4, 3)))


class DisplayTests(unittest.TestCase):
    def test_serial_frames_decode(self):
        sent = bytearray()
        display = SerialDisplay(DisplayConfig(kind="serial"), port=SimpleNamespace(write=sent.extend, close=lambda: None))
        session = Session((640, 400))
        session.update([0.5] * 4, 0.0)
        display.show(session)
        session.presses.append("A")
        display.show(session)
        frames = protocol.FrameDecoder().feed(bytes(sent))
        self.assertEqual([f.seq for f in frames], [0, 1])
        self.assertEqual((frames[0].x, frames[0].y), (64, 40))
        self.assertEqual(frames[0].flags, protocol.FLAG_TRACKING)
        self.assertEqual(frames[1].flags, protocol.FLAG_TRACKING | protocol.FLAG_CLICK)

    def test_framebuffer_respects_depth_and_stride(self):
        for bits, stride in ((16, 300), (32, 512)):
            with tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                (folder / "virtual_size").write_text("128,64\n")
                (folder / "bits_per_pixel").write_text(f"{bits}\n")
                (folder / "stride").write_text(f"{stride}\n")
                screen = folder / "fb0"
                screen.write_bytes(b"\0" * stride * 64)
                display = FramebufferDisplay(DisplayConfig(size=(128, 64), device=str(screen)), sysfs=folder)
                session = Session((128, 64))
                session.update([0.5] * 4, 0.0)
                display.show(session)
                display.close()
                data = np.frombuffer(screen.read_bytes(), np.uint8).reshape(64, stride)
                shown = data[:, : 128 * bits // 8].reshape(64, 128, -1).max(-1)
                self.assertTrue(np.array_equal(shown > 0, np.asarray(session.render()) > 7))
                self.assertFalse(data[:, 128 * bits // 8 :].any())


@unittest.skipUnless(gpiozero, "needs gpiozero")
class PiPartsTests(unittest.TestCase):
    """The real gpiozero and luma drivers on pretend pins and a pretend bus."""

    def setUp(self):
        gpiozero.Device.pin_factory = MockFactory(pin_class=MockPWMPin)
        self.addCleanup(gpiozero.Device.pin_factory.reset)

    def test_button_and_led(self):
        config = ControlsConfig()
        controls = Controls(config)
        self.addCleanup(controls.close)
        session = Session((128, 64), calibration=CalibrationModel([0] * 7, [0] * 7))
        controls.update(session)
        self.assertAlmostEqual(controls.led.value, 0.03, places=2)
        session.update([0.5] * 4, 0.0)
        controls.update(session)
        self.assertAlmostEqual(controls.led.value, 0.3, places=2)

        pin = gpiozero.Device.pin_factory.pin(config.button_pin)
        pin.drive_low()
        time.sleep(0.06)
        pin.drive_high()
        time.sleep(0.06)
        controls.update(session)
        self.assertEqual(session.state, PAUSED)

        controls._on_hold()  # what gpiozero calls after 1.5 s
        controls._on_release()
        controls.update(session)
        self.assertEqual(session.state, CALIBRATING)

    @unittest.skipUnless(luma, "needs luma.oled")
    def test_oled_receives_a_full_frame(self):
        sent = []
        link = SimpleNamespace(command=lambda *a: None, data=lambda d: sent.append(bytes(d)), cleanup=lambda: None)
        with mock.patch("luma.core.interface.serial.i2c", lambda **k: link):
            display = OledDisplay(DisplayConfig())
        session = Session((128, 64), calibration=CalibrationModel([0] * 7, [0] * 7))
        sent.clear()
        display.show(session)
        self.assertEqual(sum(map(len, sent)), 128 * 64 // 8)
        self.assertTrue(any(any(chunk) for chunk in sent))


class PowerTests(unittest.TestCase):
    def test_slows_when_steady_and_recovers(self):
        governor = FrameRateGovernor(PowerConfig(), 30.0)
        self.assertEqual(governor.fps((0, 0), 10, 0.0), 30.0)
        self.assertEqual(governor.fps((1, 1), 10, 1.0), 20.0)
        self.assertEqual(governor.fps((50, 50), 10, 1.1), 30.0)

    def test_heat_limits_with_hysteresis(self):
        governor = FrameRateGovernor(PowerConfig(), 30.0)
        limits = []
        for celsius in (60, 71, 68, 66, 80, 76, 74, 60, None):
            governor.set_temperature(celsius)
            limits.append(governor.limit)
        self.assertEqual(limits, [30, 15, 15, 30, 8, 8, 15, 30, 30])
        self.assertIsNone(read_temperature(Path("/nonexistent")))

    def test_battery_undoes_the_divider(self):
        raw = int(1.85 / 4.096 * 32768)
        bus = SimpleNamespace(write_i2c_block_data=lambda *a: None,
                              read_i2c_block_data=lambda *a: [raw >> 8, raw & 0xFF])
        battery = Battery(PowerConfig(), bus)
        self.assertAlmostEqual(battery.volts(), 3.7, places=2)
        self.assertFalse(battery.is_low())


class CalibrationFileTests(unittest.TestCase):
    def test_round_trip_and_damage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "calibration.json"
            self.assertIsNone(load_saved(path))
            save_calibration(CalibrationModel([1] * 7, [2] * 7, 9, [0.5] * 4, [0.1] * 4), path)
            loaded = load_saved(path)
            self.assertEqual((loaded.mean, loaded.scale, loaded.num_samples), ([0.5] * 4, [0.1] * 4, 9))
            path.write_text("{broken")
            with self.assertLogs("eyecom", "WARNING"):
                self.assertIsNone(load_saved(path))


if __name__ == "__main__":
    unittest.main()
