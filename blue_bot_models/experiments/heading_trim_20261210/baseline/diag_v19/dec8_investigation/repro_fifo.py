import sys, os, threading, time, tempfile
sys.path.insert(0, sys.argv[1])
from bluebot_deploy.commands import FifoListener, send
errs = []
threading.excepthook = lambda a: errs.append(repr(a.exc_value))
class H:
    def __init__(s): s.got = []
    def dispatch(s, line, source): s.got.append(line); return True
d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR'))
N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
for mode in ('idle', 'after-writer'):
    errs.clear(); leaks = 0
    for i in range(N):
        p = os.path.join(d, f'f{mode}{i}')
        h = H(); L = FifoListener(h, p); L.__enter__()
        if mode == 'after-writer':
            send('Stop_and_Stand', p); time.sleep(0.003)
        else:
            time.sleep(0.003)
        L.__exit__(None, None, None)
        # abort path: something immediately opens a new file (as the log writer does) and may reuse the fd number
        with open(os.path.join(d, 'x'), 'w') as f: f.write('x')
        time.sleep(0.001)
        if L._t.is_alive(): leaks += 1
    time.sleep(0.2)
    print(f'{mode}: {N} cycles, thread exceptions {len(errs)} {sorted(set(errs))[:2]}, listener threads alive right after exit {leaks}')
