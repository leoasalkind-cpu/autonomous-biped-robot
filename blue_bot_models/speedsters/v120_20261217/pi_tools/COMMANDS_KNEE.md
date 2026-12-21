# Knee limit recorder: commands

This is a read-only tool. It cannot move a servo: the only commands it can send on the bus are position reads and torque-state reads. You bend each knee by hand while the servo torque is off, and the tool records how far each knee goes. It does not change anything on the Pi.

## 1. Mac: copy the tool to the Pi
```
scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/BlueBot_knee_limits_20261217/BlueBot_knee_tool_20261217.zip ~/Desktop/BlueBot_knee_limits_20261217/BlueBot_knee_tool_20261217.zip.sha256 leo@192.168.1.21:~/
```

## 2. Pi: check the file, unpack it, add the tool, then run its self-test
The self-test uses a simulated servo bus, so nothing moves. Expect `15/15 PASS`.

`cp -n` copies a file only if it is not already there, so no existing file is replaced.
```
cd ~ && sha256sum -c BlueBot_knee_tool_20261217.zip.sha256
python3 -m zipfile -e BlueBot_knee_tool_20261217.zip ~/knee_tool_20261217
cp -n ~/knee_tool_20261217/knee_tool/knee_limit_recorder.py ~/bluebot_walk_v13_ism330/
cp -n ~/knee_tool_20261217/knee_tool/tests/test_knee_recorder.py ~/bluebot_walk_v13_ism330/tests/
cd ~/bluebot_walk_v13_ism330 && python3 tests/test_knee_recorder.py
```

## 3. Pi: record the knees
Before you start:
- Support the robot by lying it on its back or hanging it on the wire. With the torque off it cannot stand.
- Keep the servo power on, so the servos can report their positions.
- Turn the servo torque off. The tool checks this, and refuses to start if any servo's torque is on.
```
cd ~/bluebot_walk_v13_ism330 && python3 knee_limit_recorder.py
```
The screen shows each knee's angle live, using the same angle numbers as the Pi's limits (the knee limit today is 67.7°). To record:
1. Bend the **left** knee slowly by hand until it stops, either because parts touch or a cable tightens. Don't force it.
2. Hold the knee still at that point and press **L**.
3. Do the same for the **right** knee, and press **R**.
4. Press **S** to save and quit.

If you record a knee again, the new recording replaces the old one; every recording is still kept in the file. **C** clears the "most bent / straightest seen" values. **Q** quits without saving.

The tool proposes a usable limit for each knee: the recorded bend minus a 3° margin. It never goes past the end of the servo's own position range: 112.6° for the left knee and 136.8° for the right knee. This is only a proposal; the Pi's limits are not changed.

## 4. Mac: fetch the result
```
scp -i ~/.ssh/id_ed25519_bluebot 'leo@192.168.1.21:~/bluebot_walk_v13_ism330/logs/knee_limits/*.json' ~/Desktop/BlueBot_knee_limits_20261217/
```
