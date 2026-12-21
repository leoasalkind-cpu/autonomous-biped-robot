"""Sensor entry points for Blue-Bot on Raspberry Pi OS."""
import csv
import json
import os
import re
import struct
import subprocess
import time
import uuid
import wave
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import events
import hub_client
from devices import owned
from heading import get_heading

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "vosk-model-small-en-us-0.15"


def settings_file():
    """sensors.local.json, or a temporary configuration named by BLUEBOT_SETTINGS (used by hub.sh start)."""
    override = os.environ.get("BLUEBOT_SETTINGS")
    return Path(override).resolve() if override else ROOT / "sensors.local.json"


def setting(name, default=None):
    config = settings_file()
    return json.loads(config.read_text()).get(name, default) if config.exists() else default


def duration(seconds):
    if type(seconds) is not int or not 1 <= seconds <= 60:
        raise ValueError("Choose a whole number of seconds from 1 through 60.")


@contextmanager
def capture(suffix):
    from paths import CAPTURES as folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:12]}{suffix}"
    temp = path.with_name("." + path.name)
    try:
        yield temp, path
        if not temp.is_file() or temp.stat().st_size == 0:
            raise RuntimeError("Device produced no output.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_device(cmd, timeout):
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"{cmd[0]} exited {result.returncode}")
    return result.stdout


def capture_id(path):
    return Path(path).stem


def jpeg_size(path):
    from PIL import Image
    with Image.open(path) as photo:  # reads the header only
        return photo.size


def take_image_direct() -> dict:
    """Full-resolution still with rpicam-still. Caller must own the camera."""
    with capture(".jpg") as (temp, path):
        rotation = ["--rotation", "180"] if int(setting("camera_rotation", 0)) == 180 else []
        run_device(["rpicam-still", "--nopreview", "--timeout", "2000", *rotation, "-o", str(temp)], 18)
    width, height = jpeg_size(path)
    return {"image_path": str(path), "capture_id": capture_id(path), "width": width, "height": height}


def via_hub(op, params, timeout, direct):
    """Run `op` in the hub if it is running, else `direct()` in this process."""
    try:
        return hub_client.call(op, params, timeout)
    except hub_client.HubUnavailable:
        return direct()


def Take_Image() -> dict:
    """Capture one full-resolution JPEG from the Pi camera. Return its local path."""
    with events.action("Take_Image") as act:
        def direct():
            with owned("camera", None, "Take_Image (direct)"):
                return take_image_direct()
        result = via_hub("take_image", {}, 40, direct)
        pause = result.get("preview_pause_s")
        act.finish(f"{result['width']}×{result['height']} JPEG" + (f" · live preview paused {pause:.2f} s" if pause else ""),
                   [{"kind": "image", "path": result["image_path"], "label": "original"}])
        return result


def mic_device():
    configured = setting("microphone_device")
    if configured:
        return configured
    listing = run_device(["env", "LC_ALL=C", "arecord", "-l"], 5)
    devices = []
    for line in listing.splitlines():
        match = re.search(r"^card (\d+): .*?, device (\d+):", line)
        if match and "usb" in line.lower():
            devices.append("plughw:" + ",".join(match.groups()))
    if len(devices) != 1:
        raise RuntimeError("Select your USB microphone with microphone_device in sensors.local.json. See arecord -l.")
    return devices[0]


@lru_cache(maxsize=1)
def speech_model():
    from vosk import Model
    if not MODEL.is_dir():
        raise RuntimeError("Speech model missing. Run bash setup.sh.")
    return Model(str(MODEL))


def Record_Task(seconds: int = 5) -> dict:
    """Record the USB microphone and transcribe English offline. Return text and WAV path."""
    with events.action("Record_Task") as act:
        result = record_task_direct(seconds)
        heard = f"\u201c{result['text']}\u201d" if result["text"] else "no speech recognized"
        act.finish(f"{seconds} s, {heard}", [{"kind": "audio", "path": result["audio_path"], "label": "WAV"}])
        return result


def arecord_command(device, seconds, path):
    return ["arecord", "-q", "-D", device, "-t", "wav", "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", str(seconds), str(path)]


def transcribe_wav(path):
    """The one offline transcription path (Vosk, English) for Record_Task and the agent's task recording."""
    from vosk import KaldiRecognizer
    recognizer = KaldiRecognizer(speech_model(), 16000)
    parts = []
    with wave.open(str(path), "rb") as audio:
        while chunk := audio.readframes(4000):
            if recognizer.AcceptWaveform(chunk):
                parts.append(json.loads(recognizer.Result())["text"])
    parts.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(filter(None, parts))


def record_task_direct(seconds):
    duration(seconds)
    speech_model()                      # load before capture starts, as before
    device = mic_device()
    with owned("microphone", None, f"Record_Task ({seconds} s)"):
        with capture(".wav") as (temp, path):
            run_device(arecord_command(device, seconds, temp), seconds + 8)
    text = transcribe_wav(path)
    return {"text": text, "speech_detected": bool(text), "audio_path": str(path), "seconds": seconds}


def repair_wav(path):
    """Rewrite the header from the audio actually written. arecord stopped early by SIGINT keeps the
    length it precomputed from -d, so readers would see a longer clip than was recorded."""
    with wave.open(str(path), "rb") as audio:
        params = audio.getparams()
        frames = audio.readframes(audio.getnframes())
    temp = Path(path).with_name("." + Path(path).name + ".fix")
    with wave.open(str(temp), "wb") as out:
        out.setparams(params)
        out.writeframes(frames)
    temp.replace(path)
    return len(frames) / (params.sampwidth * params.nchannels) / params.framerate


class MicRecording:
    """start_mic_recording(): one bounded microphone clip that can also be finished early.

    Holds the microphone ownership lock from start until the clip is saved, so Record_Task in another
    process gets a clear "in use" error instead of competing for the device.
    finish() ends it now (SIGINT; arecord closes the file); otherwise it ends at max_seconds.
    result() waits for the clip, repairs its header, transcribes it once and returns the same keys as
    Record_Task plus finished_by ("button", "duration" or "aborted").
    """

    def __init__(self, max_seconds, purpose="agent task recording"):
        import signal  # noqa: F401  (used in finish)
        duration(max_seconds)
        speech_model()
        device = mic_device()
        self.max_seconds = max_seconds
        self.finished_by = None
        self.owner = __import__("devices").acquire("microphone", None, purpose)
        try:
            from paths import CAPTURES
            CAPTURES.mkdir(parents=True, exist_ok=True)
            self.path = CAPTURES / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:12]}.wav"
            self.temp = self.path.with_name("." + self.path.name)
            self.started = time.time()
            self.proc = subprocess.Popen(arecord_command(device, max_seconds, self.temp), stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE, text=True)
        except BaseException:
            self.owner.release()
            raise

    def finish(self, by="button"):
        import signal
        if self.proc.poll() is None:
            self.finished_by = self.finished_by or by
            self.proc.send_signal(signal.SIGINT)

    def abort(self):
        self.finish("aborted")
        try:
            self.proc.wait(3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.temp.unlink(missing_ok=True)
        self.owner.release()

    def result(self):
        try:
            try:
                _, err = self.proc.communicate(timeout=self.max_seconds + 8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                raise RuntimeError("arecord did not finish in time.")
            if self.finished_by == "aborted":
                raise RuntimeError("Recording aborted.")
            interrupted = self.finished_by is not None
            if self.proc.returncode and not interrupted:
                raise RuntimeError((err or "").strip() or f"arecord exited {self.proc.returncode}")
            if not self.temp.is_file() or self.temp.stat().st_size <= 44:
                raise RuntimeError("Microphone produced no audio.")
            seconds = repair_wav(self.temp)
            self.temp.replace(self.path)
        finally:
            self.temp.unlink(missing_ok=True)
            self.owner.release()
        text = transcribe_wav(self.path)
        return {"text": text, "speech_detected": bool(text), "audio_path": str(self.path),
                "seconds": round(seconds, 2), "max_seconds": self.max_seconds,
                "finished_by": self.finished_by or "duration"}


def start_mic_recording(max_seconds=10, purpose="agent task recording"):
    """Start one microphone clip (finish early with .finish(), collect with .result())."""
    return MicRecording(max_seconds, purpose)


def crc8_bitwise(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ (0x4d if crc & 0x80 else 0)) & 0xff
    return crc


_CRC_TABLE = bytes(crc8_bitwise([i]) for i in range(256))


def crc8(data):
    """LD19 CRC-8 (polynomial 0x4D), table-driven; equal to crc8_bitwise."""
    crc = 0
    for byte in data:
        crc = _CRC_TABLE[crc ^ byte]
    return crc


def decode(frame):
    """One verified 47-byte LD19 frame -> (speed_deg_s, start_centideg, sensor_ms, [(angle_deg, mm, intensity)] * 12).

    Returns None for frames with out-of-range angles. Angles are in the LiDAR's own frame.
    """
    speed, a = struct.unpack_from("<HH", frame, 2)
    b, stamp = struct.unpack_from("<HH", frame, 42)
    if max(a, b) >= 36000:
        return None
    span = (b - a) % 36000
    points = [((a + i * span / 11) % 36000 / 100, mm, intensity)
              for i, (mm, intensity) in enumerate(struct.iter_unpack("<HB", frame[6:42]))]
    return speed, a, stamp, points


def packets(buffer):
    header = b"\x54\x2c"
    while True:
        idx = buffer.find(header)
        if idx < 0:
            del buffer[:-1]
            return
        del buffer[:idx]
        if len(buffer) < 47:
            return
        frame = bytes(buffer[:47])
        if crc8(frame[:-1]) != frame[-1]:
            del buffer[0]
            continue
        del buffer[:47]
        yield frame


def lidar_port():
    port = setting("lidar_port")
    if not port:
        raise RuntimeError("Set lidar_port in sensors.local.json to the verified LiDAR adapter. See README.md.")
    return port


def Record_Lidar(seconds: int = 10) -> dict:
    """Record D300 / LD19 points to CSV for the requested interval. Times are in seconds."""
    with events.action("Record_Lidar") as act:
        duration(seconds)

        def direct():
            with owned("LiDAR", lidar_port(), "Record_Lidar (direct)"):
                return record_lidar_direct(seconds)
        result = via_hub("record_lidar", {"seconds": seconds}, seconds + 25, direct)
        act.finish(f"{result['packets']} packets, {result['points']} points, "
                   f"longest gap {result['longest_packet_gap_s']} s",
                   [{"kind": "scan", "path": result["csv_path"], "label": "CSV"}])
        return result


def record_lidar_direct(seconds):
    """Record from the serial port. Caller must own the LiDAR."""
    duration(seconds)
    import serial
    port = lidar_port()
    buffer = bytearray()
    count = 0
    with serial.Serial(port, 230400, timeout=0.02, exclusive=True) as lidar, capture(".csv") as (temp, path):
        with temp.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["host_elapsed_s", "sensor_time_ms", "angle_deg", "distance_mm", "intensity"])
            lidar.reset_input_buffer()
            start = last_packet = time.monotonic()
            max_gap = 0.0
            while time.monotonic() - start < seconds:
                buffer.extend(lidar.read(min(lidar.in_waiting, 2048) or 1))
                now = time.monotonic()
                for frame in packets(buffer):
                    decoded = decode(frame)
                    if decoded is None:
                        continue
                    _, _, stamp, points = decoded
                    max_gap = max(max_gap, now - last_packet)
                    last_packet = now
                    for angle, mm, intensity in points:
                        writer.writerow([round(now - start, 5), stamp, round(angle, 3), mm, intensity])
                    count += 1
            max_gap = max(max_gap, time.monotonic() - last_packet)
            if not count:
                raise RuntimeError(f"No valid LD19 packets on {port} at 230400 baud.")
    return {"csv_path": str(path), "seconds": seconds, "packets": count, "points": count * 12,
            "longest_packet_gap_s": round(max_gap, 3)}


def heading_direct(reset_reference=False):
    return get_heading(setting("forward_axis", "+x"), reset_reference)


def Get_Direction_from_IMU(reset_reference: bool = False) -> dict:
    """Get relative forward yaw in degrees, positive left. Hold still on first use or reset."""
    with events.action("Get_Direction_from_IMU") as act:
        if type(reset_reference) is not bool:
            raise ValueError("reset_reference must be true or false.")
        result = via_hub("imu", {"reset_reference": reset_reference}, 12,
                         lambda: heading_direct(reset_reference))
        act.finish(("Reference reset. " if reset_reference else "")
                   + f"{result['heading_deg']:+.1f}° (positive left), reference age {result['reference_age_s']} s")
        return result


def Get_Image_Detail(image: str, left: float = 0.0, top: float = 0.0, right: float = 1.0, bottom: float = 1.0,
                     units: str = "fraction", max_edge: int = 1600) -> dict:
    """Return a closer view of a saved Take_Image capture without taking a new photo.

    image is a capture ID (e.g. 20261203-004047-0cd60544ecd5) or the JPEG path. The region
    (left, top, right, bottom) has its origin at the top-left; units are "fraction" (0-1),
    "overview_px" (pixels in the ~1600 px copy Take_Image sent) or "original_px".
    The crop is taken from the full-resolution original and shrunk only if its long edge
    exceeds max_edge (64-2400). Returns the saved detail path and both sizes.
    """
    import imaging
    with events.action("Get_Image_Detail") as act:
        result = imaging.detail(image, left, top, right, bottom, units, max_edge)
        x0, y0, x1, y1 = result["region_original_px"]
        act.finish(f"region {x1 - x0}×{y1 - y0} px of {result['width']}×{result['height']} "
                   f"→ {result['sent_width']}×{result['sent_height']}",
                   [{"kind": "image", "path": result["sent_path"], "label": "detail"},
                    {"kind": "image", "path": result["image_path"], "label": "original"}])
        return result
