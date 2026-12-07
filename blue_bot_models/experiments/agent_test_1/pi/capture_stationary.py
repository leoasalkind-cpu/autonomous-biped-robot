#!/usr/bin/env python3
"""Blue Bot agent test 1: 10 STATIONARY real-sensor captures for offline agent testing (camera, LiDAR, microphone).

    cd ~/agent_test_1 && ~/bluebot-peripherals/.venv/bin/python capture_stationary.py

Uses the EXISTING sensor functions of ~/bluebot-peripherals/sensors.py exactly as registered there (the MCP server registers
Record_Task, Record_Lidar and Take_Image; there are no record_lidar / take_image / record_task_from_mic names). Each JSON records
the name actually called. Nothing in ~/bluebot-peripherals is modified; this script only wraps sensors.run_device inside its own
process to time the device commands (rpicam-still, arecord) and to print "Speak now" when the WAV file starts receiving audio.

Order (Enter between captures, so you can aim the robot / change the scene):
  scene_01..scene_03: Take_Image() then Record_Lidar(10) from the same stationary viewpoint (shared scene_id)
  scene_04, scene_05: Take_Image() only
  mic_01: Record_Task(10)  - say "Walk forward, then stop"
  mic_02: Record_Task(10)  - say "Turn right, then walk forward"
Every capture is written immediately: <out>/<lidar|camera|mic>/<capture>.json + a copy of the original sensor file (the original stays
in ~/bluebot-peripherals/captures/). A failed capture can be retried or skipped; partial sessions keep what was captured.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
import wave
from pathlib import Path

PERIPH = Path.home() / 'bluebot-peripherals'
sys.path.insert(0, str(PERIPH))
os.environ.setdefault('BLUEBOT_EVENT_SOURCE', f'agent_test_1 capture_stationary (pid {os.getpid()})')
import sensors  # noqa: E402

SESSION = 'agent_test_1'
TIMING = []                              # device command timings of the current capture


def now():
    return {'unix': round(time.time(), 6), 'iso': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'monotonic': round(time.monotonic(), 6)}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_orig_run_device = sensors.run_device


def timed_run_device(cmd, timeout):
    """Same behaviour as sensors.run_device (same command, same error handling); adds timestamps. For arecord, prints 'Speak now'
    when the output WAV first holds audio samples (= recording has actually begun)."""
    rec = {'cmd': list(cmd), 'launched': now()}
    if cmd and cmd[0] == 'arecord':
        out = Path(cmd[-1])
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        t_wait = time.monotonic()
        while p.poll() is None and time.monotonic() - t_wait < 5.0:
            if out.exists() and out.stat().st_size > 44 + 3200:          # WAV header + >= 0.1 s of 16 kHz 16-bit audio
                break
            time.sleep(0.005)
        rec['audio_flowing'] = now()
        print(f"\n>>> Speak now  (recording since {time.strftime('%H:%M:%S')}; {cmd[cmd.index('-d') + 1]} s)", flush=True)
        try:
            stdout, stderr = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            raise
        rec['returned'] = now()
        TIMING.append(rec)
        print('>>> Recording finished.', flush=True)
        if p.returncode:
            raise RuntimeError(stderr.strip() or f'{cmd[0]} exited {p.returncode}')
        return stdout
    try:
        return _orig_run_device(cmd, timeout)
    finally:
        rec['returned'] = now()
        TIMING.append(rec)


sensors.run_device = timed_run_device


def lidar_stats(csv_path):
    n = zero = 0
    bins = [0] * 36
    dist = []
    t_last, stamps = 0.0, set()
    with open(csv_path, newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            n += 1
            a = float(row['angle_deg'])
            d = int(row['distance_mm'])
            t_last = float(row['host_elapsed_s'])
            stamps.add(int(row['sensor_time_ms']))
            if d == 0:
                zero += 1
            else:
                dist.append(d)
                bins[int(a // 10) % 36] += 1
    dist.sort()
    return {'rows': n, 'missing_returns_distance_0': zero, 'valid_points': len(dist),
            'distance_mm_min_median_max': [dist[0], dist[len(dist) // 2], dist[-1]] if dist else None,
            'angle_bins_10deg_with_valid_points': sum(1 for b in bins if b), 'host_elapsed_s_last': t_last, 'distinct_sensor_time_ms': len(stamps)}


def image_info(p):
    from PIL import Image
    with Image.open(p) as im:
        im.verify()
    with Image.open(p) as im:
        exif = im.getexif() if hasattr(im, 'getexif') else {}
        return {'width': im.size[0], 'height': im.size[1], 'mode': im.mode, 'exif_datetime': exif.get(306) if exif else None,
                'opens_with_PIL': True}


def wav_info(p):
    with wave.open(str(p), 'rb') as w:
        return {'channels': w.getnchannels(), 'sample_rate_hz': w.getframerate(), 'sample_width_bytes': w.getsampwidth(),
                'frames': w.getnframes(), 'duration_s': round(w.getnframes() / w.getframerate(), 3), 'opens_with_wave': True}


class Session:
    def __init__(self, out):
        self.out = out
        for sub in ('lidar', 'camera', 'mic'):
            (out / sub).mkdir(parents=True, exist_ok=True)
        self.index = out / 'session_index.json'
        self.items = json.loads(self.index.read_text())['captures'] if self.index.exists() else []

    def save(self, rec, payload_src, sub, name):
        dst = self.out / sub / (name + Path(payload_src).suffix)
        shutil.copy2(payload_src, dst)
        rec['payload'] = {'file': f'{sub}/{dst.name}', 'original_path_on_pi': str(payload_src), 'bytes': dst.stat().st_size, 'sha256': sha256(dst)}
        js = self.out / sub / f'{name}.json'
        js.write_text(json.dumps(rec, indent=1))
        self.items.append({'capture': name, 'kind': rec['kind'], 'json': f'{sub}/{js.name}', 'payload': rec['payload']['file'], 'scene_id': rec.get('scene_id'),
                           'function_called': rec['function_called'], 'status': 'ok'})
        self.index.write_text(json.dumps({'session': SESSION, 'host': socket.gethostname(), 'captures': self.items}, indent=1))
        print(f'   saved {js.relative_to(self.out)} + {dst.name}', flush=True)

    def done(self, name):
        return any(i['capture'] == name for i in self.items)


def attempt(fn_name, call, describe):
    while True:
        TIMING.clear()
        t0 = now()
        try:
            res = call()
            return t0, now(), res, list(TIMING)
        except Exception as e:                                  # noqa: BLE001 - hardware errors are meaningful: show them
            print(f'\n   {fn_name} FAILED: {type(e).__name__}: {e}', flush=True)
            a = input('   r = retry, s = skip this capture, q = quit (keeps what was saved): ').strip().lower()
            if a == 'q':
                raise SystemExit('quit by operator; saved captures are kept')
            if a == 's':
                return t0, now(), {'error': f'{type(e).__name__}: {e}', 'traceback': traceback.format_exc()[-1200:]}, list(TIMING)


def base(kind, name, fn, args, t0, t1, timing, res):
    return {'session': SESSION, 'capture': name, 'kind': kind, 'function_called': fn, 'module': str(PERIPH / 'sensors.py'),
            'module_sha256': sha256(PERIPH / 'sensors.py'), 'args': args, 'host': socket.gethostname(),
            'call_started': t0, 'call_returned': t1, 'device_commands': timing, 'returned': res,
            'clock_note': 'unix = wall clock (NTP); monotonic = Pi time.monotonic() in seconds (same clock as the walking launcher logs)',
            'robot_state': 'stationary (operator-placed); servos not commanded by this script'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help='output folder (default ~/agent_test_1/stationary_<time>); an existing folder resumes')
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path.home() / SESSION / f"stationary_{time.strftime('%Y%m%d_%H%M%S')}"
    S = Session(out)
    print(f'Blue Bot agent test 1 - 10 stationary captures -> {out}')
    print('Functions (as registered in ~/bluebot-peripherals): Take_Image(), Record_Lidar(seconds=10), Record_Task(seconds=10).')
    try:
        import hub_client
        hub_client.call('status', {}, 2)
        print('note: the dashboard hub is running; captures go through it (it owns the devices).')
    except Exception:                                           # noqa: BLE001
        print('dashboard hub not reachable: captures open the devices directly (one owner at a time).')
    for k in range(1, 6):
        scene = f'scene_{k:02d}'
        paired = k <= 3
        if S.done(f'{scene}_image') and (not paired or S.done(f'{scene}_lidar')):
            continue
        input(f"\n[{scene}] Aim the robot / set the scene and keep it STILL{' for about 15 s (photo + 10 s LiDAR)' if paired else ''}. Press Enter: ")
        if not S.done(f'{scene}_image'):
            t0, t1, res, tm = attempt('Take_Image', sensors.Take_Image, scene)
            rec = base('camera_image', f'{scene}_image', 'Take_Image', {}, t0, t1, tm, res)
            rec['scene_id'] = scene
            rec['paired_with'] = f'{scene}_lidar' if paired else None
            if 'error' not in res:
                rec['image'] = image_info(res['image_path'])
                rec['camera'] = {'sensor': 'IMX519 (rpicam-still --timeout 2000)', 'rotation_setting_deg': int(sensors.setting('camera_rotation', 0)),
                                 'image_axes': 'origin top-left, x right, y down (pixels)'}
                S.save(rec, res['image_path'], 'camera', f'{scene}_image')
            else:
                (out / 'camera' / f'{scene}_image.FAILED.json').write_text(json.dumps(rec, indent=1))
        if paired and not S.done(f'{scene}_lidar'):
            print(f'   [{scene}] LiDAR 10 s - keep the robot and the scene still...', flush=True)
            t0, t1, res, tm = attempt('Record_Lidar', lambda: sensors.Record_Lidar(10), scene)
            rec = base('lidar_scan', f'{scene}_lidar', 'Record_Lidar', {'seconds': 10}, t0, t1, tm, res)
            rec['scene_id'] = scene
            rec['paired_with'] = f'{scene}_image'
            if 'error' not in res:
                rec['lidar'] = {'sensor': 'D300 / LD19 at 230400 baud, CRC-checked packets', 'port': sensors.setting('lidar_port'),
                                'csv_columns': {'host_elapsed_s': 's since the recorder started reading (Pi host clock)', 'sensor_time_ms': 'LD19 packet timestamp, ms (wraps)',
                                                'angle_deg': 'bearing in the LiDAR\'s OWN frame as reported by the sensor (0-360); mounting direction relative to '
                                                             'Blue Bot\'s forward axis is NOT calibrated in this repo', 'distance_mm': 'raw range, mm; 0 = missing return',
                                                'intensity': 'LD19 intensity 0-255'},
                                'stats': lidar_stats(res['csv_path'])}
                S.save(rec, res['csv_path'], 'lidar', f'{scene}_lidar')
            else:
                (out / 'lidar' / f'{scene}_lidar.FAILED.json').write_text(json.dumps(rec, indent=1))
    for k, phrase in ((1, 'Walk forward, then stop'), (2, 'Turn right, then walk forward')):
        name = f'mic_{k:02d}'
        if S.done(name):
            continue
        input(f'\n[{name}] You will say: "{phrase}". Press Enter, wait for ">>> Speak now", then speak (10 s): ')
        print('   loading the speech model (recording starts after it loads)...', flush=True)
        t0, t1, res, tm = attempt('Record_Task', lambda: sensors.Record_Task(10), name)
        rec = base('microphone_task', name, 'Record_Task', {'seconds': 10}, t0, t1, tm, res)
        rec['intended_utterance_operator'] = phrase
        rec['transcript_actual'] = res.get('text')
        rec['transcript_note'] = 'Vosk small English model, offline, exactly as returned (recognition mistakes kept); intended_utterance is what the operator planned to say'
        if 'error' not in res:
            rec['audio'] = wav_info(res['audio_path'])
            S.save(rec, res['audio_path'], 'mic', name)
            print(f'   transcript: "{res.get("text")}"', flush=True)
        else:
            (out / 'mic' / f'{name}.FAILED.json').write_text(json.dumps(rec, indent=1))
    n = len(S.items)
    print(f'\nDONE: {n} captures saved in {out}  (index: session_index.json)')


if __name__ == '__main__':
    main()
