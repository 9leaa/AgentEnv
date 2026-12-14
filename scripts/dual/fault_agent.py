"""Loopback HTTP agent that lets the 406 driver trigger Mac-side faults at an exact moment.

POST /fault/<kind>  runs mac_fault.sh <kind> and returns its output (kinds: kill_server, stop_docker, restore).
POST /fault/cut_tunnel/<seconds>  replies first, then cuts the tunnel 0.5 s later (the reply travels over it);
                    mac_fault.sh output goes to the agent log.
GET  /ping          liveness. Listens on 127.0.0.1 only; 406 reaches it through the reverse tunnel.
"""

import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FAULT = Path(__file__).with_name("mac_fault.sh")
KINDS = {"kill_server", "stop_docker", "restore", "e4_up", "e4_down"}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, text):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, "ok\n") if self.path == "/ping" else self.reply(404, "not found\n")

    def do_POST(self):
        kind = self.path.removeprefix("/fault/")
        if kind.startswith("cut_tunnel/") and kind.split("/", 1)[1].isdigit():
            seconds = kind.split("/", 1)[1]
            self.reply(200, f"fault=cut_tunnel scheduled seconds={seconds} agent_epoch_ms={int(time.time() * 1000)}\n")
            subprocess.Popen(["bash", "-c", 'sleep 0.5; exec bash "$0" cut_tunnel "$1"', str(FAULT), seconds],
                             stdout=sys.stdout, stderr=sys.stderr, start_new_session=True)
            return
        if kind not in KINDS:
            return self.reply(404, f"unknown fault {kind}\n")
        done = subprocess.run(["bash", str(FAULT), kind], capture_output=True, text=True, timeout=120)
        self.reply(200 if done.returncode == 0 else 500, done.stdout + done.stderr)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
