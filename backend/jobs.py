import threading
import time

from backend.learning import optimize, validate
from backend.schema import Sim
from backend.service import config, generate
from backend.store import log, tx


class Worker:
    def __init__(self):
        self.event = threading.Event()
        self.thread = None

    def start(self):
        self.event.clear()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.event.set()
        if self.thread:
            self.thread.join()

    def loop(self):
        next_sim = 0
        last_session = None
        seq = 0
        last = {}
        while not self.event.wait(0.25):
            try:
                with tx() as c:
                    run = c.execute(
                        "select * from simulation_sessions where status='running'"
                    ).fetchone()
                    cfgs = [
                        (src, config(c, src))
                        for src in ("simulation", "dataset", "live_rover")
                    ]
                clock = time.monotonic()
                if run and (last_session != run["session_id"] or clock >= next_sim):
                    cfg = Sim.model_validate_json(run["configuration"])
                    if last_session != run["session_id"]:
                        seq = 0
                    with tx(True) as c:
                        if (
                            c.execute(
                                "select status from simulation_sessions where session_id=?",
                                (run["session_id"],),
                            ).fetchone()[0]
                            == "running"
                        ):
                            generate(c, cfg, cfg.seed + seq)
                    last_session = run["session_id"]
                    seq += 1
                    next_sim = clock + cfg.interval
                for src, cfg in cfgs:
                    if cfg.automatic and clock - last.get(src, -1e12) >= cfg.interval:
                        last[src] = clock
                        with tx(True) as c:
                            result = optimize(c, src)
                            if result["status"] == "proposed":
                                validate(c, src, result["threshold_id"], True)
            except Exception as e:
                with tx(True) as c:
                    log(c, "scheduler", type(e).__name__, "ERROR")


worker = Worker()
