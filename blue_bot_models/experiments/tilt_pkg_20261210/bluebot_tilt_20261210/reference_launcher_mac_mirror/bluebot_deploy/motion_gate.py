"""Hardware-motion enable, watchdog and safe stop: DESIGN FOR LATER. HARD-DISABLED IN THIS MILESTONE.

Nothing in this package sends position, movement, torque or configuration commands. `MOTION_SUPPORTED` is a
code constant (not a flag or env var); while it is False, MotionGate.arm() always raises, and the dry-run
never constructs a servo writer at all.

Planned procedure (to be implemented and reviewed in a separate milestone, together with the servo driver):
  Enabling motion requires ALL of:
    1. MOTION_SUPPORTED = True in a reviewed code change (deliberate, visible in the diff);
    2. the CLI flag --enable-motion AND env var BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK;
    3. a passing dry-run in the same session (startup mapping check, no faults for >= 10 s live);
    4. the robot supported (gantry / harness) and the operator typing the session code printed on screen;
    5. a physical e-stop that cuts servo power, independent of software.
  Watchdog (separate thread, 100 ms timeout): the control loop must feed it every tick with a fault-free
  status; a missed deadline, any safety fault, an exception, SIGINT/SIGTERM, or loss of the operator
  heartbeat (key held / heartbeat file) triggers safe_stop().
  safe_stop(): stop issuing new targets; send the servo bus's "load/unload" command with UNLOAD (torque off,
  Hiwonder LX/HTD protocol cmd 31 SERVO_LOAD_OR_UNLOAD_WRITE, param 0) to every ID, twice; verify by reading
  back the load state; log. This is a TORQUE RELEASE: the robot will go limp, so it must be supported first.
  A zero-speed walking command is NOT a stop: at 0 m/s the controller keeps stepping in place.
"""

MOTION_SUPPORTED = False


class MotionDisabledError(RuntimeError):
    pass


class MotionGate:
    def arm(self, *args, **kwargs):
        raise MotionDisabledError('hardware motion is disabled in this deployment milestone (dry-run only)')

    @staticmethod
    def safe_stop(*args, **kwargs):
        raise MotionDisabledError('safe_stop is not implemented yet: no servo writer exists in dry-run')


class TransmitGuard:
    """Wraps a serial-like object for the live dry-run. Every write() is checked against `allow(frame)`; the
    default allows NOTHING. When the Pi's servo-reading code is wired in, `allow` is set to accept only the
    exact read-request frames of its protocol (position / temperature / voltage reads). Any other frame
    raises and is logged - so even a mistake in the adapter cannot move a servo."""

    def __init__(self, port, allow=lambda frame: False, log=None):
        self._port, self._allow, self._log = port, allow, log if log is not None else []
        self.blocked = 0

    def write(self, data):
        frame = bytes(data)
        if not self._allow(frame):
            self.blocked += 1
            self._log.append(frame.hex())
            raise PermissionError(f'TransmitGuard blocked a non-read frame: {frame.hex()}')
        return self._port.write(frame)

    def __getattr__(self, name):
        if name in ('send', 'sendall', 'writelines'):
            raise PermissionError(f'TransmitGuard: {name} is not allowed')
        return getattr(self._port, name)
