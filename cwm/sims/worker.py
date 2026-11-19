"""A simulator in its own Python environment, driven from another process (closed-loop planning).

``Remote(spec, command)`` starts ``command -m cwm.sims.worker`` in the repository root (``command`` is e.g. the
PassWater Python 3.7 interpreter) and forwards calls to its simulator. Messages carry plain Python values only,
since the two runtimes may have different numpy versions.
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np


def serve(address, key):
    from multiprocessing.connection import Client
    from cwm.sims import make
    conn = Client(tuple(address), authkey=bytes.fromhex(key))
    env = rng = None
    while True:
        op, *args = conn.recv()
        if op == "init":
            env = make(args[0])
            conn.send(dict(action_dim=int(env.action_dim), action_limit=float(env.action_limit), names=list(env.names)))
        elif op == "reset":
            conn.send(env.target(env.reset(int(args[0]))))
        elif op == "step":
            conn.send(env.target(env.step(np.asarray(args[0]), float(env.epsilon(args[1])))))
        elif op == "render":
            conn.send(env.render())
        elif op == "behavior_rng":
            rng = np.random.default_rng(np.random.SeedSequence(list(args[0])))
            conn.send(None)
        elif op == "behavior":
            conn.send(np.asarray(env.behavior_action(int(args[0]), rng)))
        elif op == "fix":
            conn.send(env.fix_actions(np.asarray(args[0]).copy()))
        elif op == "outcomes":
            # Replay the event (reset, prefix commands and drivers), then one transition per (command, driver).
            seed, warm, prefix, pairs = args
            out = []
            for command, driver in pairs:
                env.reset(int(seed))
                for t in range(len(warm)):
                    env.step(np.asarray(warm[t]), float(env.epsilon(prefix[t])))
                out.append(np.asarray(env.target(env.step(np.asarray(command), float(env.epsilon(driver))))).tolist())
            conn.send(out)
        else:
            env.close()
            conn.send(None)
            return


class Remote:
    def __init__(self, spec, command=None):
        from multiprocessing.connection import Listener
        key = os.urandom(16)
        self.listener = Listener(("localhost", 0), authkey=key)
        self.proc = subprocess.Popen(shlex.split(command or sys.executable) + [
            "-m", "cwm.sims.worker", json.dumps(list(self.listener.address)), key.hex()],
            cwd=Path(__file__).resolve().parents[2])
        self.conn = self.listener.accept()
        self.info = self("init", spec)

    def __call__(self, *message):
        self.conn.send(tuple(m.tolist() if isinstance(m, (np.ndarray, np.generic)) else m for m in message))
        return self.conn.recv()

    def close(self):
        self("close")
        self.proc.wait(timeout=120)


if __name__ == "__main__":
    serve(json.loads(sys.argv[1]), sys.argv[2])
