"""Live command handler for the Pi launcher (NumPy / stdlib only). ONE handler, several sources:

  keyboard  the 's' key in the launcher's terminal, read WITHOUT Enter (cbreak mode: Ctrl+C still raises SIGINT exactly as before; the terminal
            settings are restored when the trial ends, on any exit path)
  agent     Stop_and_Stand() from another process: one line 'Stop_and_Stand' written to the command FIFO (bluebot_command.py does that), or
            CommandHandler.Stop_and_Stand(source='agent') in-process
  timer     --stop-at (automated comparisons), handled inside the controller

Every request goes through CommandHandler.Stop_and_Stand(source) -> controller.request_stop(source); the controller latches it at the next
observation and records the source. A normal STOP brakes to the standing hold, from which the next command can start.
V19 SESSION bundles (bluebot_deploy/session.py) also accept, from the standing hold: Walk_Forward() ('w'), Turn_Left(90) ('l'),
Turn_Right(90) ('r') -> controller.request_command(name, source). Other controllers refuse them (logged).
Ctrl+C, protective stops, the power cutoff and the trial timeout are NOT routed here and keep their existing behaviour.
"""
import os
import select
import sys
import threading
import time
from pathlib import Path

FIFO = Path(os.environ.get('BLUEBOT_CMD_FIFO', str(Path.home() / 'bluebot_commands.fifo')))
COMMANDS = ('Stop_and_Stand', 'Walk_Forward', 'Turn_Left', 'Turn_Right')
KEYS = {'s': 'Stop_and_Stand', 'w': 'Walk_Forward', 'l': 'Turn_Left', 'r': 'Turn_Right'}


class CommandHandler:
    def __init__(self, controller, echo=print):
        self.ctl, self.echo = controller, echo
        self.events = []
        self._lock = threading.Lock()

    def Stop_and_Stand(self, source='agent'):                      # noqa: N802 - the command's name
        with self._lock:
            ok = self.ctl.request_stop(source)
            self.events.append({'command': 'Stop_and_Stand', 'source': source, 'mono': round(time.monotonic(), 4), 't_ctl': round(float(self.ctl.t), 4),
                                'accepted': bool(ok)})
        t = float(getattr(self.ctl, 'session_t', self.ctl.t))
        self.echo(f"STOP received ({source}) at t = {t:.2f} s" + ('' if ok else ' - ignored (already stopping / standing / turning)'), flush=True)
        return ok

    def _session(self, name, source):
        if not hasattr(self.ctl, 'request_command'):
            self.events.append({'command': name, 'source': source, 'mono': round(time.monotonic(), 4), 'accepted': False,
                                'why': 'not a session walker'})
            self.echo(f'{name} ({source}) ignored: this walker only accepts Stop_and_Stand()', flush=True)
            return False
        with self._lock:
            ok = self.ctl.request_command(name, source)
            why = '' if ok else (self.ctl.commands[-1]['why'] if getattr(self.ctl, 'commands', None) else '')
            self.events.append({'command': name, 'source': source, 'mono': round(time.monotonic(), 4), 't_session': round(float(self.ctl.session_t), 4),
                                'accepted': bool(ok), 'why': why})
        self.echo(f"{name} received ({source}) at t = {self.ctl.session_t:.2f} s" + ('' if ok else f' - ignored ({why})'), flush=True)
        return ok

    def Walk_Forward(self, source='agent'):                       # noqa: N802
        return self._session('Walk_Forward', source)

    def Turn_Left(self, source='agent'):                          # noqa: N802
        return self._session('Turn_Left', source)

    def Turn_Right(self, source='agent'):                         # noqa: N802
        return self._session('Turn_Right', source)

    def dispatch(self, line, source):
        cmd, _, tag = line.strip().partition(' #')              # agent state bridge: 'Walk_Forward #<id>' -> source 'agent#<id>'
        cmd = cmd.split('(')[0]
        tag = ''.join(ch for ch in tag if ch.isalnum() or ch in '-_')[:48]
        if tag:
            source = f'{source}#{tag}'
        if cmd in COMMANDS:
            return getattr(self, cmd)(source=source)
        if cmd:
            self.events.append({'command': cmd, 'source': source, 'mono': round(time.monotonic(), 4), 'accepted': False, 'why': 'unknown command'})
            self.echo(f'command {cmd!r} from {source} ignored (known: {", ".join(COMMANDS)})', flush=True)
        return False


class KeyboardListener:
    """single keys without Enter: s Stop_and_Stand, w Walk_Forward, l Turn_Left, r Turn_Right (source 'keyboard'). No-op when stdin is not a terminal."""
    def __init__(self, handler):
        self.h = handler
        self._stop = threading.Event()
        self._old = None
        self.active = False

    def __enter__(self):
        if not sys.stdin.isatty():
            return self
        import termios
        import tty
        fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(fd)
        tty.setcbreak(fd)                                   # keys arrive one at a time; ISIG stays on (Ctrl+C unchanged)
        self.active = True
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        fd = sys.stdin.fileno()
        while not self._stop.is_set():
            r, _, _ = select.select([fd], [], [], 0.05)
            if r:
                ch = os.read(fd, 1).decode(errors='ignore')
                cmd = KEYS.get(ch.lower())
                if cmd:
                    self.h.dispatch(cmd, source='keyboard')

    def __exit__(self, *exc):
        self._stop.set()
        if self._old is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old)
        return False


class FifoListener:
    """lines from the command FIFO -> handler (source 'agent')."""
    def __init__(self, handler, path=FIFO):
        self.h, self.path = handler, Path(path)
        self._stop = threading.Event()
        self._fd_lock = threading.Lock()
        self._fd = None
        self.active = False

    def __enter__(self):
        if self.path.exists() and not self.path.is_fifo():
            raise RuntimeError(f'{self.path} exists and is not a FIFO')
        if not self.path.exists():
            os.mkfifo(self.path, 0o600)
        self._fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        self.active = True
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    # 2026-12-08: __exit__ used to os.close() the descriptor while this thread could still be between select() and os.read():
    # 'OSError: [Errno 9] Bad file descriptor' at shutdown, and the freed descriptor NUMBER could be reused by the next open()
    # (the log file) and then be polled / read by this thread. Now __exit__ swaps /dev/null in under the same number (the
    # FIFO's read end closes at once, so a late client still gets ENXIO) and this thread closes the number itself on the way
    # out. __exit__ never waits for the thread, so it adds nothing to the time before TORQUE OFF.
    def _run(self):
        buf = b''
        try:
            while not self._stop.is_set():
                r, _, _ = select.select([self._fd], [], [], 0.05)
                if not r:
                    continue
                try:
                    chunk = os.read(self._fd, 256)
                except BlockingIOError:
                    continue
                if not chunk:                                   # writer closed: keep listening
                    time.sleep(0.02)
                    continue
                buf += chunk
                while b'\n' in buf and not self._stop.is_set():  # nothing is dispatched once the run has ended
                    line, buf = buf.split(b'\n', 1)
                    self.h.dispatch(line.decode(errors='ignore'), source='agent')
        finally:
            self.active = False
            with self._fd_lock:
                fd, self._fd = self._fd, None
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def __exit__(self, *exc):
        self._stop.set()                                    # the reader leaves select() within 0.05 s, then closes the number
        with self._fd_lock:
            if self._fd is not None:                        # FIFO -> /dev/null under the same number: no EBADF, no reuse
                try:
                    nul = os.open(os.devnull, os.O_RDONLY)
                    try:
                        os.dup2(nul, self._fd)
                    finally:
                        os.close(nul)
                except OSError:
                    pass
        return False


def send(command='Stop_and_Stand', path=FIFO):
    """client side (agent): write one command line to a running launcher's FIFO; raises if no launcher is listening."""
    fd = os.open(str(path), os.O_WRONLY | os.O_NONBLOCK)     # ENXIO when no reader = no live trial listening
    try:
        os.write(fd, (command + '\n').encode())
    finally:
        os.close(fd)
