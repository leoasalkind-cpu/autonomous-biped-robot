"""Live IMX519 preview with full-resolution stills, owned by one thread in the hub.

Preview: 1024x768 YUV420 from the 2328x1748 binned sensor mode (full field of
view) at up to 15 fps, JPEG-encoded only while someone is watching.
Still: the camera thread stops the preview, reconfigures to the 4656x3496 mode,
keeps the first frame (exposure carries over from the preview), switches back to
preview and only then encodes the JPEG, so encoding never extends the pause.
Measured on this Pi: about 1.07 s between preview frames around a still.
"""
import threading
import time
from collections import deque

import simplejpeg

PREVIEW_SIZE = (1024, 768)
PREVIEW_FPS = 15
PREVIEW_QUALITY = 80
SENSOR_PREVIEW_MODE = (2328, 1748)
STILL_SIZE = (4656, 3496)
STILL_QUALITY = 93


def encode_yuv420(array, width, height, quality):
    """JPEG from a Picamera2 YUV420 array, whose rows may be padded past `width`."""
    stride = array.shape[1]
    y = array[:height, :width]
    u = array[height:height + height // 4].reshape(height // 2, stride // 2)[:, :width // 2]
    v = array[height + height // 4:height + height // 2].reshape(height // 2, stride // 2)[:, :width // 2]
    return simplejpeg.encode_jpeg_yuv_planes(y, u, v, quality=quality)


class Camera(threading.Thread):
    def __init__(self, on_frame, rotation=0):
        super().__init__(daemon=True, name="camera")
        self.on_frame = on_frame          # called from this thread with no arguments
        self.rotation = rotation
        self.viewers = 0                  # encode preview frames only while > 0
        self.stop_event = threading.Event()
        self.jobs = deque()
        self.wake = threading.Event()
        self.state = "starting"           # starting | live | capturing | error | stopped
        self.error = None
        self.latest = None                # (seq, monotonic_ts, wall_ts, jpeg_bytes)
        self.seq = 0
        self.frame_times = deque(maxlen=60)
        self.last_frame_mono = None
        self.last_frame_wall = None
        self.last_pause_s = None
        self.pause_started = None         # set during a still until the first preview frame returns
        self.resumed = threading.Event()
        self.ownership = None
        self.controls = {}
        self.properties = {}
        self.probe = None                 # {"controls", "frames", "rows", "done"} while collecting metadata

    # ---------------------------------------------------------------- public

    def fps(self):
        times = [t for t in self.frame_times if time.monotonic() - t < 3]
        return round((len(times) - 1) / (times[-1] - times[0]), 1) if len(times) > 2 and times[-1] > times[0] else 0.0

    def capture_still(self, path, timeout=30):
        """Ask the camera thread for a full-resolution still. Returns timing details."""
        job = {"path": path, "done": threading.Event(), "result": None, "error": None}
        self.jobs.append(job)
        self.wake.set()
        if not job["done"].wait(timeout):
            raise RuntimeError(f"Camera did not complete the still within {timeout} s.")
        if job["error"]:
            raise RuntimeError(job["error"])
        return job["result"]

    FOCUS_CONTROLS = {"AfMode", "AfTrigger", "AfRange", "AfSpeed", "AfMetering", "AfWindows", "AfPause", "LensPosition"}

    def focus_probe(self, controls, frames=30, timeout=15):
        """Apply focus controls in the camera thread and return per-frame focus metadata."""
        unknown = set(controls) - self.FOCUS_CONTROLS
        if unknown:
            raise ValueError(f"Only focus controls may be set here, not {sorted(unknown)}.")
        probe = {"controls": controls, "frames": int(frames), "rows": [], "done": threading.Event(), "applied": False}
        self.probe = probe
        if not probe["done"].wait(timeout):
            self.probe = None
            raise RuntimeError("Camera did not deliver frames for the focus probe.")
        return probe["rows"]

    def stop(self):
        self.stop_event.set()
        self.wake.set()

    # ---------------------------------------------------------------- thread

    def run(self):
        import devices
        while not self.stop_event.is_set():
            cam = None
            try:
                self.ownership = devices.acquire("camera", None, "Blue-Bot hub live preview")
                cam = self._open()
                self.state, self.error = "live", None
                self._loop(cam)
            except Exception as exc:
                self.state, self.error = "error", {"ts": time.time(), "error": str(exc) or type(exc).__name__}
                self._fail_jobs(f"Camera unavailable: {self.error['error']}")
            finally:
                if cam is not None:
                    try:
                        cam.stop()
                        cam.close()
                    except Exception:
                        pass
                if self.ownership:
                    self.ownership.release()
                    self.ownership = None
            if not self.stop_event.is_set():
                self.wake.wait(5)  # retry later; a still request wakes us immediately
                self.wake.clear()
        self.state = "stopped"

    def _open(self):
        from libcamera import Transform
        from picamera2 import Picamera2
        cam = Picamera2()
        transform = Transform(hflip=1, vflip=1) if self.rotation == 180 else Transform()
        self.video_config = cam.create_video_configuration(
            main={"size": PREVIEW_SIZE, "format": "YUV420"},
            sensor={"output_size": SENSOR_PREVIEW_MODE, "bit_depth": 10},
            controls={"FrameRate": PREVIEW_FPS}, buffer_count=4, transform=transform)
        self.still_config = cam.create_still_configuration(
            main={"size": STILL_SIZE, "format": "YUV420"}, buffer_count=1, transform=transform)
        cam.configure(self.video_config)
        cam.start()
        self.controls = {name: [str(v) for v in limits] for name, limits in cam.camera_controls.items()}
        self.properties = {k: str(v) for k, v in cam.camera_properties.items()}
        return cam

    def _loop(self, cam):
        while not self.stop_event.is_set():
            if self.jobs:
                self._still(cam, self.jobs.popleft())
                continue
            probe = self.probe
            if probe is not None and not probe["applied"]:
                cam.set_controls(probe["controls"])
                probe["applied"] = True
                probe["t0"] = time.monotonic()
            request = cam.capture_request()
            try:
                now = time.monotonic()
                if probe is not None:
                    md = request.get_metadata()
                    probe["rows"].append({"t": round(now - probe["t0"], 3), "AfState": md.get("AfState"),
                                          "LensPosition": md.get("LensPosition"), "FocusFoM": md.get("FocusFoM")})
                    if len(probe["rows"]) >= probe["frames"]:
                        self.probe = None
                        probe["done"].set()
                self.frame_times.append(now)
                self.last_frame_mono, self.last_frame_wall = now, time.time()
                if self.pause_started is not None:
                    self.last_pause_s = round(now - self.pause_started, 3)
                    self.pause_started = None
                    self.resumed.set()
                if self.viewers > 0 or self.resumed.is_set():
                    jpeg = encode_yuv420(request.make_array("main"), *PREVIEW_SIZE, PREVIEW_QUALITY)
                    self.seq += 1
                    self.latest = (self.seq, now, self.last_frame_wall, jpeg)
                    self.on_frame()
                    self.resumed.clear()
            finally:
                request.release()

    def _still(self, cam, job):
        self.state = "capturing"
        self.resumed.clear()
        before = self.last_frame_mono or time.monotonic()
        still = metadata = None
        try:
            try:
                cam.stop()
                cam.configure(self.still_config)
                cam.start()
                request = cam.capture_request()
                try:
                    still = request.make_array("main").copy()
                    metadata = request.get_metadata()
                finally:
                    request.release()
            finally:
                # Always try to restore the preview, even if the still failed.
                cam.stop()
                cam.configure(self.video_config)
                cam.start()
                self.pause_started = before   # the next delivered frame ends the pause
                self.state = "live"
        except Exception as exc:
            job["error"] = f"Still capture failed: {exc}"
            job["done"].set()
            if self.state == "capturing":
                self.state = "error"
                raise  # preview could not be restored: reopen the camera
            return
        # Encode on another core so preview frames flow again immediately.
        threading.Thread(target=self._finish_still, args=(job, still, metadata), daemon=True).start()

    def _finish_still(self, job, still, metadata):
        try:
            started = time.monotonic()
            jpeg = encode_yuv420(still, *STILL_SIZE, STILL_QUALITY)
            with open(job["path"], "wb") as handle:
                handle.write(jpeg)
            encode_s = round(time.monotonic() - started, 3)
            self.resumed.wait(3)
            job["result"] = {"preview_pause_s": self.last_pause_s if self.resumed.is_set() else None,
                             "encode_s": encode_s, "exposure_us": metadata.get("ExposureTime"),
                             "analogue_gain": round(metadata.get("AnalogueGain", 0), 2)}
        except Exception as exc:
            job["error"] = f"Still capture failed while saving: {exc}"
        finally:
            job["done"].set()

    def _fail_jobs(self, message):
        while self.jobs:
            job = self.jobs.popleft()
            job["error"] = message
            job["done"].set()
