"""Persistent GUI worker; JSON lines carry requests, stderr carries diagnostics."""
import argparse
import contextlib
import json
from pathlib import Path
import subprocess
import sys
import threading
from collections import deque
ROOT = Path(__file__).resolve().parents[1]

def request_arguments(command):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('action', choices=['search'])
    parser.add_argument('--image')
    parser.add_argument('--mask')
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepared')
    parser.add_argument('--mask-choice', choices=['keep', 'fill'])
    parser.add_argument('--cascade', action='store_true')
    parser.add_argument('--mongodb', action='store_true')
    parser.add_argument('--segmentation', choices=['tu_viet', 'birefnet'], default='birefnet')
    return vars(parser.parse_args(command))

class Client:

    def __init__(self):
        self.process = None
        self.lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.logs = deque(maxlen=100)
        self.counter = 0
        self.closed = False

    def start(self):
        with self.state_lock:
            if self.closed:
                raise RuntimeError('Session closed')
            if self.process is None or self.process.poll() is not None:
                self.process = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__)),
                    'serve'], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, encoding='utf-8', errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW',
                    0))
                process = self.process

                def drain():
                    try:
                        for line in process.stderr:
                            self.logs.append(line.rstrip())
                    except (OSError, ValueError):
                        pass
                threading.Thread(target=drain, daemon=True).start()

    def request(self, args):
        with self.lock:
            self.start()
            self.counter += 1
            key = self.counter
            self.process.stdin.write(json.dumps(dict(id=key, args=args)) + '\n')
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError('Worker stopped. ' + '\n'.join(self.logs)[-3000:])
            reply = json.loads(line)
            if reply.get('id') != key:
                raise RuntimeError('Worker reply identity differs')
            if not reply.get('ok'):
                raise RuntimeError(reply.get('error', 'Worker error'))
            return reply

    def close(self):
        with self.state_lock:
            self.closed = True
            process = self.process
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        self.process = None

def serve():
    from search import SearchEngine
    engines = {}
    try:
        for line in sys.stdin:
            request = {}
            try:
                request = json.loads(line)
                args = dict(request['args'])
                if args.pop('action') != 'search':
                    raise ValueError('Unsupported worker action')
                mongodb = bool(args.pop('mongodb', False))
                with contextlib.redirect_stdout(sys.stderr):
                    if mongodb not in engines:
                        engines[mongodb] = SearchEngine(mongodb=mongodb)
                    result = engines[mongodb].search(**args)
                reply = dict(id=request['id'], ok=True, state=result['state'], acceleration=result['acceleration'])
            except Exception as error:
                reply = dict(id=request.get('id'), ok=False, error=f'{type(error).__name__}: {error}')
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + '\n')
            sys.stdout.flush()
    finally:
        for engine in engines.values():
            engine.close()
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['serve'])
    parser.parse_args()
    serve()
