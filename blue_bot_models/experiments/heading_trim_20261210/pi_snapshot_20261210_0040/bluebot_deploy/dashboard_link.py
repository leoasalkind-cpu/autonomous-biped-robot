"""Dashboard-controlled floor session (2026-12-09, operator request): the Blue-Bot hub launches this walker with
--dashboard-session <id> and owns its stdin (a pipe). The operator's dashboard clicks replace the two terminal Enters:

    HOME <id>     replaces Enter 1 (robot suspended, feet clear): the existing pre-arm checks, then the existing homing
    STAND <id>    replaces Enter 2 (robot lowered onto the floor): the existing static check, then the standing hold
    END <id>      End Session: a normal shutdown (from the standing hold: home, TORQUE OFF with read-back)

A line counts only if it is exactly one of these words followed by THIS session's id; anything else is logged and
ignored, so a stray newline, a repeated click or a line meant for another session can never confirm a pose. Each
confirmation is consumed once: the walker homes at most once and starts the static check at most once per process.
EOF on stdin (the hub stopped or crashed) is never a confirmation: during a pause it aborts the session (TORQUE OFF if
it was on); during the walking loop it ends the session normally from the next standing hold (the agent's heartbeat
lease stops an agent walk on its own within 3 s). Abort is a signal (SIGINT / SIGTERM), handled exactly like Ctrl+C.
"""
import queue
import sys
import threading
import time

WORDS = ('HOME', 'STAND', 'END')


class LinkClosed(RuntimeError):
    pass


class EndRequested(RuntimeError):
    pass


class OperatorLink:
    def __init__(self, session_id, stream=None):
        self.sid = str(session_id)
        self.stream = sys.stdin if stream is None else stream
        self.q = queue.Queue()
        self.received = []                       # every line: {'mono', 'line', 'accepted', 'why'}
        self.closed = False
        self.end = None                          # {'mono', 'source'} once END arrived (or the link closed in the loop)
        self._on_end = None
        self._lock = threading.Lock()
        self._t = threading.Thread(target=self._run, daemon=True, name='dashboard-link')
        self._t.start()

    def _run(self):
        try:
            for raw in self.stream:
                line = raw.strip()
                if not line:
                    self._log(line, False, 'empty line (not a confirmation)')
                    continue
                word, _, sid = line.partition(' ')
                if word not in WORDS:
                    self._log(line, False, 'unknown word')
                elif sid.strip() != self.sid:
                    self._log(line, False, f'session id {sid.strip()!r} is not this session ({self.sid})')
                elif word == 'END':
                    self._log(line, True, '')
                    self._request_end('End Session (dashboard)')
                else:
                    self._log(line, True, 'queued')
                    self.q.put(word)
        except Exception:                        # noqa: BLE001 - a broken pipe is a closed link
            pass
        with self._lock:
            self.closed = True
            self.received.append({'mono': round(time.monotonic(), 4), 'line': '<EOF>', 'accepted': False,
                                  'why': 'stdin closed (hub stopped or link lost)'})
            cb = self._on_end
        if cb is not None:
            cb('dashboard link lost (stdin closed)')

    def _log(self, line, ok, why):
        with self._lock:
            self.received.append({'mono': round(time.monotonic(), 4), 'line': line[:80], 'accepted': ok, 'why': why})
        print(f"dashboard: {line[:80]!r} " + ('accepted' if ok else f'ignored ({why})'), flush=True)

    def _request_end(self, source):
        with self._lock:
            if self.end is None:
                self.end = {'mono': round(time.monotonic(), 4), 'source': source}
            cb = self._on_end
        if cb is not None:
            cb(source)

    def on_end(self, callback):
        """callback(source) for END / link loss from now on (the walking loop: request the session end)."""
        with self._lock:
            self._on_end = callback
            pending = self.end['source'] if self.end else ('dashboard link lost (stdin closed)' if self.closed else None)
        if pending:
            callback(pending)

    def _raise_if_over(self, what):
        if self.end is not None:
            raise EndRequested(f'{self.end["source"]} while {what}: session ended before it started walking')
        if self.closed:
            raise LinkClosed(f'dashboard link closed while {what} (stdin EOF): not confirmed')

    def poll(self, word, what):
        """non-blocking: True if `word` arrived (consumed). Other confirmations are discarded and logged. Raises on
        END / EOF."""
        while True:
            try:
                got = self.q.get_nowait()
            except queue.Empty:
                self._raise_if_over(what)
                return False
            if got == word:
                return True
            self._log(f'{got} {self.sid}', False, f'not expected now (waiting for {word} while {what})')

    def wait(self, word, prompt, max_s, monitor=None, poll_s=0.1, status=None):
        """print `prompt`, then wait for `word`. monitor() runs every poll (raises to abort); END, EOF and the
        timeout abort. Confirmations sent before the prompt are discarded (as the terminal flush did)."""
        while True:                              # drop anything queued before this prompt
            try:
                stale = self.q.get_nowait()
                self._log(f'{stale} {self.sid}', False, 'arrived before this step was offered (discarded)')
            except queue.Empty:
                break
        print(prompt, flush=True)
        if status is not None:
            status()
        start = time.monotonic()
        while True:
            if monitor is not None:
                monitor()
            if self.poll(word, prompt.split('.')[0].lower()):
                if monitor is not None:
                    monitor()
                return time.monotonic() - start
            if time.monotonic() - start > max_s:
                raise RuntimeError(f'not confirmed within {max_s:.0f} s ({word} from the dashboard)')
            time.sleep(poll_s)

    def record(self):
        with self._lock:
            return {'session_id': self.sid, 'received': list(self.received), 'end': self.end, 'closed': self.closed}
