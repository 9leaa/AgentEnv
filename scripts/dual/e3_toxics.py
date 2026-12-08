"""E3 weak network on 406: put Toxiproxy between the 406 workers and the Mac backend.

The Mac tunnel runs with offset 10000 (scripts/dual/tunnel.offset), so 406:28195 and 406:34000-34100
reach the Mac server and sandbox ports. This script makes Toxiproxy listen on the original ports
(18195, 24000-24100) with those as upstreams, so the server API, the health probes and every execd
endpoint the Mac server hands out go through the same toxics.

  python e3_toxics.py setup | clear | teardown | set <level>
Levels: lat50, lat200 (downstream latency with 10% jitter), reset1/reset5 (reset_peer, toxicity 0.01/0.05),
timeout1/timeout5 (timeout 3000 ms, toxicity 0.01/0.05). Toxics apply in both directions except latency.
"""

import json
import sys
import urllib.error
import urllib.request

API = "http://127.0.0.1:18474"
OFFSET = 10000
PORTS = [18195, *range(24000, 24101)]
LEVELS = {
    "lat50": [{"type": "latency", "stream": "downstream", "attributes": {"latency": 50, "jitter": 5}}],
    "lat200": [{"type": "latency", "stream": "downstream", "attributes": {"latency": 200, "jitter": 20}}],
    **{f"reset{p}": [{"type": "reset_peer", "stream": s, "toxicity": p / 100, "attributes": {"timeout": 0}}
                      for s in ("upstream", "downstream")] for p in (1, 5)},
    **{f"timeout{p}": [{"type": "timeout", "stream": s, "toxicity": p / 100, "attributes": {"timeout": 3000}}
                        for s in ("upstream", "downstream")] for p in (1, 5)},
}


def call(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(API + path, data=data, method=method, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as answer:
        text = answer.read()
        return json.loads(text) if text else None


def name(port):
    return f"dual-mac-{port}"


def clear():
    for port in PORTS:
        for toxic in call("GET", f"/proxies/{name(port)}/toxics"):
            call("DELETE", f"/proxies/{name(port)}/toxics/{toxic['name']}")


def main(action, level=None):
    if action == "setup":
        for port in PORTS:
            call("POST", "/proxies", {"name": name(port), "listen": f"127.0.0.1:{port}",
                                      "upstream": f"127.0.0.1:{port + OFFSET}"})
    elif action == "teardown":
        for port in PORTS:
            try:
                call("DELETE", f"/proxies/{name(port)}")
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
    elif action == "clear":
        clear()
    elif action == "set":
        clear()
        for port in PORTS:
            for index, toxic in enumerate(LEVELS[level]):
                call("POST", f"/proxies/{name(port)}/toxics", {"name": f"{level}-{index}", **toxic})
    else:
        raise SystemExit(__doc__)
    print(f"e3 {action} {level or ''} done on {len(PORTS)} proxies", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
