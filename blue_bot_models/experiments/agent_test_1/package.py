#!/usr/bin/env python3
"""Build ~/Desktop/agent_test_1_using_real_data/ and ~/Desktop/agent_test_1_using_real_data.zip from the real Pi captures.

    python3 package.py --stationary <copied stationary_<time> folder> [--walk <export_walk.py output folder>]

Layout: lidar/ camera/ mic/ walk/ + manifest.json (the 12 recordings, relative paths) + README.md. Verification after zipping: extract to a
temporary folder, parse every JSON, check every referenced file exists with its sha256, open every image (PIL) and WAV (wave), parse CSVs.
Without --walk the package holds the 10 stationary recordings and the manifest marks the 2 walk recordings as pending.
"""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import time
import wave
import zipfile
from pathlib import Path

NAME = 'agent_test_1_using_real_data'


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


README = """# Blue Bot agent test 1 - real sensor data

Real captures from Blue Bot (Raspberry Pi 4), for offline testing of an agent pipeline. Nothing here is simulated.
`manifest.json` indexes every recording (relative paths). Each stationary capture has one JSON record plus its original sensor file.

## Sensor functions (as registered in the robot's `~/bluebot-peripherals/sensors.py`)
The robot exposes `Take_Image()`, `Record_Lidar(seconds=10)` and `Record_Task(seconds=10)` (plus `Get_Direction_from_IMU`,
`Get_Image_Detail`). Each JSON's `function_called` is the name actually called, and `returned` is exactly what it returned.
There is no `record_imu()` / `record_joints()`: the walk data come from the walking controller's own per-tick log.

## camera/ (5 images)
`Take_Image()`: IMX519, `rpicam-still --timeout 2000`, camera rotated 180 deg in software (`camera.rotation_setting_deg`), full-resolution JPEG.
Pixel axes: origin top-left, x right, y down. `call_started` / `call_returned` / `device_commands` give the capture timing (the JPEG has no EXIF time).

## lidar/ (3 recordings, 10 s each)
`Record_Lidar(10)`: D300 / LD19 at 230400 baud, CRC-checked packets. CSV columns: `host_elapsed_s` (s since the recorder started reading),
`sensor_time_ms` (LD19 packet stamp, wraps), `angle_deg` (bearing in the LiDAR's OWN frame as reported by the sensor; the mounting direction
relative to the robot's forward axis is NOT calibrated), `distance_mm` (0 = no return), `intensity` (0-255).

## Camera-LiDAR pairs
scene_01, scene_02, scene_03: one image and one 10 s LiDAR recording from the same stationary viewpoint (same `scene_id`, image first, then LiDAR).
scene_04, scene_05: image only.

## mic/ (2 recordings, 10 s each)
`Record_Task(10)`: USB microphone, 16 kHz mono 16-bit WAV, transcribed offline by Vosk (small English model). `transcript_actual` is exactly
what the recognizer returned (mistakes kept); `intended_utterance_operator` is what the operator planned to say. `device_commands[].audio_flowing`
= when the WAV started receiving audio ("Speak now" was printed then).

## walk/ (powered floor trial)
One trial of the physically tested walker `v19_sess_t17p50` (V13 clearance walk, V17 hybrid stop, V17 turn), keyboard commands s (stop), w (walk),
r / l (turn right / left 90 deg). Two JSONs share `trial_id` and `time_origin` (t = 0 s at the first walking tick, Pi monotonic clock):
- `*_imu.json`: per controller tick (50 Hz) the IMU sample the controller used (gravity unit vector and gyro in the robot frame x forward / y left /
  z up, yaw rad CCW+), its own sample time, age and a `reused_from_previous_tick` flag; plus every IMU read attempt (~100 Hz, sensor frame).
- `*_joints.json`: servo IDs, joint names, calibration; per tick the target (`q_cmd_rad`), reference, measured angle (`q_meas_rad`, MJCF sign
  convention), each servo reading's own time, age and `reused_from_previous_tick` flags, temperatures and voltages.
- Both: command receipt / acceptance / acted times, segments, standing transitions, any protective stop, and which planned keys actually occurred.
- `ppo_floor_*.json`: the original controller log the two JSONs were exported from.
"""


def collect_stationary(src, dst, manifest):
    idx = json.loads((src / 'session_index.json').read_text())
    for it in idx['captures']:
        for rel in (it['json'], it['payload']):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dst / rel)
        rec = json.loads((src / it['json']).read_text())
        manifest['recordings'].append({'id': it['capture'], 'kind': rec['kind'], 'json': it['json'], 'payload': it['payload'], 'scene_id': rec.get('scene_id'),
                                       'paired_with': rec.get('paired_with'), 'function_called': rec['function_called'],
                                       'captured_unix': rec['call_started']['unix'], 'captured_iso': rec['call_started']['iso'],
                                       'payload_sha256': rec['payload']['sha256'], 'transcript_actual': rec.get('transcript_actual')})
    for f in src.rglob('*.FAILED.json'):
        rel = f.relative_to(src)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / rel)
        manifest['failed_attempts'].append(str(rel))


def collect_walk(src, dst, manifest):
    (dst / 'walk').mkdir(parents=True, exist_ok=True)
    imu = sorted(src.glob('*_imu.json'))
    jnt = sorted(src.glob('*_joints.json'))
    flog = sorted(src.glob('ppo_floor_*.json'))
    if len(imu) != 1 or len(jnt) != 1 or len(flog) != 1:
        raise SystemExit(f'{src}: expected one *_imu.json, one *_joints.json and one ppo_floor_*.json')
    for f in (imu[0], jnt[0], flog[0]):
        shutil.copy2(f, dst / 'walk' / f.name)
    I, J = json.loads(imu[0].read_text()), json.loads(jnt[0].read_text())
    assert I['trial_id'] == J['trial_id'] and I['time_origin'] == J['time_origin']
    for kind, f, D in (('walk_imu', imu[0], I), ('walk_joints', jnt[0], J)):
        manifest['recordings'].append({'id': f.stem, 'kind': kind, 'json': f'walk/{f.name}', 'payload': f'walk/{flog[0].name}', 'trial_id': D['trial_id'],
                                       'time_origin': D['time_origin'], 'function_called': 'ppo_suspended_test.py per-tick floor log (export_walk.py)',
                                       'captured_unix': D['time_origin']['wall_time_unix_s'], 'sequence': D['sequence'],
                                       'payload_sha256': sha256(flog[0])})


def trial_readme(out, manifest):
    L = ['', '## This package', '']
    mics = [r for r in manifest['recordings'] if r['kind'] == 'microphone_task']
    for r in mics:
        rec = json.loads((out / r['json']).read_text())
        L.append(f"- `{r['payload']}`: intended \"{rec.get('intended_utterance_operator')}\"; recognizer returned \"{rec.get('transcript_actual')}\" (kept as returned)")
    jr = next((r for r in manifest['recordings'] if r['kind'] == 'walk_joints'), None)
    if jr is None:
        L.append('- walk: pending')
        return '\n'.join(L) + '\n'
    J = json.loads((out / jr['json']).read_text())
    q = J['sequence']
    L += ['', f"### Walk trial `{J['trial_id']}` (t = 0 s = first walking tick, {J['time_origin']['iso_local']} local)", '',
          f"Actual keyboard sequence: {' -> '.join(q['occurred_accepted_keys'])} (all accepted). Trial ended: {q['trial_ended']} at {J['protective_stop']['fault_tick']['rel_s'] if J['protective_stop']['fault_tick'] else q['last_tick_rel_s']} s.", '',
          '| key | command | received (s) | acted (s) | state at receipt |', '|---|---|---|---|---|']
    for c in J['commands']:
        L.append(f"| {c['key']} | {c['command']} | {c['received_rel_s']:.3f} | {c['acted_rel_s']:.3f} | {c['state_at_receipt']} |")
    L += ['', '| segment | kind | start (s) | end (s) | stop request (s) | standing (s) | note |', '|---|---|---|---|---|---|---|']
    f = lambda x: '-' if x is None else f'{x:.3f}'   # noqa: E731
    for g in J['segments']:
        L.append(f"| {g['i']} | {g['kind']} | {f(g['start_rel_s'])} | {f(g['end_rel_s'])} | {f(g['stop_request_rel_s'])} | {f(g['standing_rel_s'])} | {g.get('operator_annotation') or ''} |")
    ps = J['protective_stop']
    L += ['', f"Protective stop (launcher log): {ps['stop_reason']} at {ps['fault_tick']['rel_s'] if ps['fault_tick'] else '-'} s, then torque off on all 8 servos."]
    if J.get('operator_note'):
        L.append(f"Operator note: {J['operator_note']}")
    return '\n'.join(L) + '\n'


def verify(zip_path):
    rep = {'json_parsed': 0, 'files_checked': 0, 'images_opened': 0, 'wavs_opened': 0, 'csvs_parsed': 0, 'errors': []}
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(td)
        root = Path(td) / NAME
        for j in root.rglob('*.json'):
            try:
                json.loads(j.read_text())
                rep['json_parsed'] += 1
            except Exception as e:                              # noqa: BLE001
                rep['errors'].append(f'{j.name}: JSON {e}')
        M = json.loads((root / 'manifest.json').read_text())
        for r in M['recordings']:
            for key in ('json', 'payload'):
                p = root / r[key]
                if not p.is_file():
                    rep['errors'].append(f"missing {r[key]}")
                    continue
                rep['files_checked'] += 1
            p = root / r['payload']
            if p.is_file() and r.get('payload_sha256') and sha256(p) != r['payload_sha256']:
                rep['errors'].append(f"sha256 mismatch {r['payload']}")
            if p.suffix.lower() in ('.jpg', '.jpeg'):
                from PIL import Image
                with Image.open(p) as im:
                    im.load()
                    rep['images_opened'] += 1
            elif p.suffix.lower() == '.wav':
                with wave.open(str(p), 'rb') as w:
                    if w.getnframes() <= 0:
                        rep['errors'].append(f'empty wav {p.name}')
                    w.readframes(w.getnframes())
                    rep['wavs_opened'] += 1
            elif p.suffix.lower() == '.csv':
                with open(p, newline='') as f:
                    n = sum(1 for _ in csv.DictReader(f))
                if n == 0:
                    rep['errors'].append(f'empty csv {p.name}')
                rep['csvs_parsed'] += 1
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stationary', required=True)
    ap.add_argument('--walk', default=None)
    ap.add_argument('--dest', default=str(Path.home() / 'Desktop'))
    a = ap.parse_args()
    dest = Path(a.dest)
    out = dest / NAME
    if out.exists():
        shutil.rmtree(out)
    for sub in ('lidar', 'camera', 'mic', 'walk'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    manifest = {'package': NAME, 'built': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'source': 'Blue Bot (Raspberry Pi 4) real sensor captures; nothing simulated',
                'recordings': [], 'failed_attempts': [], 'expected': {'camera_image': 5, 'lidar_scan': 3, 'microphone_task': 2, 'walk_imu': 1, 'walk_joints': 1}}
    collect_stationary(Path(a.stationary), out, manifest)
    if a.walk:
        collect_walk(Path(a.walk), out, manifest)
    else:
        manifest['walk_status'] = 'pending: the powered walking trial has not been recorded yet'
    cnt = {}
    for r in manifest['recordings']:
        cnt[r['kind']] = cnt.get(r['kind'], 0) + 1
    manifest['counts'] = cnt
    manifest['complete'] = cnt == manifest['expected']
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    (out / 'README.md').write_text(README + trial_readme(out, manifest))
    zp = dest / f'{NAME}.zip'
    if zp.exists():
        zp.unlink()
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(dest))
    rep = verify(zp)
    print(json.dumps({'folder': str(out), 'zip': str(zp), 'zip_bytes': zp.stat().st_size, 'counts': cnt, 'complete': manifest['complete'],
                      'verification': rep}, indent=1))
    if rep['errors']:
        raise SystemExit('VERIFICATION FAILED')


if __name__ == '__main__':
    main()
