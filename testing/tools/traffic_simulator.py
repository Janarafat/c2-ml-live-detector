"""
traffic_simulator.py
====================
C2 traffic for Zeek demo and SIEM testing.
generates traffic patterns for detection evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import ssl
import string
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import cycle
from urllib import request


COMMANDS = [
    "whoami", "hostname", "ipconfig", "list_files",
    "collect_status", "screenshot", "list_processes",
]

C2_PROFILES: dict[str, dict[str, str]] = {
    "default": {
        "beacon": "/beacon",
        "command": "/command",
        "upload": "/upload",
        "download": "/download",
    },
    "api": {
        "beacon": "/api/checkin",
        "command": "/api/tasks",
        "upload": "/api/results",
        "download": "/api/package",
    },
    "cdn": {
        "beacon": "/cdn/pixel",
        "command": "/cdn/config",
        "upload": "/cdn/telemetry",
        "download": "/cdn/update.bin",
    },
    "tls": {
        "beacon": "/api/ping",
        "command": "/api/directive",
        "upload": "/api/telemetry",
        "download": "/api/payload",
    },
}


REALISTIC3_CAMPAIGNS = [
    {
        "name": "fast-http-default-c2",
        "profile": "default",
        "base_urls": ["http://0.0.0.0:8080"],
        "victims": ["workstation-01", "workstation-02"],
        "count": 28,
        "delay": 1.3,
        "jitter": 0.15,
    },
    {
        "name": "api-checkin-c2",
        "profile": "api",
        "base_urls": ["http://0.0.0.0:8080"],
        "victims": ["finance-laptop-07", "hr-desktop-03"],
        "count": 26,
        "delay": 2.2,
        "jitter": 0.25,
    },
    {
        "name": "encrypted-tls-c2",
        "profile": "tls",
        "base_urls": ["https://0.0.0.0:8443"],
        "victims": ["exec-laptop-01"],
        "count": 24,
        "delay": 3.0,
        "jitter": 0.3,
    },
]



def _generate_self_signed_cert() -> tuple[str, str]:
    tmp_dir = tempfile.mkdtemp()
    cert_pem = os.path.join(tmp_dir, "cert.pem")
    key_pem = os.path.join(tmp_dir, "key.pem")

    try:
        subprocess.run(
            [
                "openssl", "req", "-x509",
                "-newkey", "rsa:2048",
                "-keyout", key_pem,
                "-out", cert_pem,
                "-days", "1",
                "-nodes",
                "-subj", "/CN=c2-sim",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return cert_pem, key_pem
    except Exception:
        return "", ""


class SimulationHandler(BaseHTTPRequestHandler):
    server_version = "C2Simulation/2.0"

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if "/beacon" in self.path or "/api/checkin" in self.path or "/cdn/pixel" in self.path:
            self._send_json({"type": "beacon_ack", "command": random.choice(COMMANDS)})

        elif "/command" in self.path or "/api/tasks" in self.path:
            self._send_json({"type": "command", "command": random.choice(COMMANDS)})

        elif "/download" in self.path:
            payload = os.urandom(2048)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        else:
            self._send_json({"type": "normal", "path": self.path})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)

        self._send_json({
            "type": "ack",
            "received_bytes": len(body),
        })

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.client_address[0]} - {fmt % args}")


def run_server(host: str, port: int, tls: bool = False):
    server = ThreadingHTTPServer((host, port), SimulationHandler)

    if tls:
        cert, key = _generate_self_signed_cert()
        if cert:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            server.socket = ctx.wrap_socket(server.socket, server_side=True)

    print(f"Server running on {host}:{port}")
    server.serve_forever()



def _jitter(base: float, pct: float) -> float:
    return max(0.1, base * (1 + random.uniform(-pct, pct)))


def generate_attack(base_urls, iterations, delay, victims, profile, jitter_pct):

    paths = C2_PROFILES[profile]
    targets = cycle(base_urls)
    vids = cycle(victims)

    for i in range(iterations):
        base = next(targets)
        vid = next(vids)

        requests = [
            f"{base}{paths['beacon']}?id={vid}&seq={i}",
        ]

        if i % 4 == 0:
            requests.append(f"{base}{paths['command']}?id={vid}")

        if i % 6 == 0:
            requests.append(f"{base}{paths['upload']}?id={vid}")

        if i % 8 == 0:
            requests.append(f"{base}{paths['download']}?id={vid}")

        for r in requests:
            try:
                request.urlopen(r, timeout=3)
            except:
                pass

        print(f"[{profile}] {i+1}/{iterations} -> {vid}")
        time.sleep(_jitter(delay, jitter_pct))



def run_campaign(campaign, scale=1.0):
    count = max(1, int(campaign["count"] * scale))

    generate_attack(
        base_urls=campaign["base_urls"],
        iterations=count,
        delay=campaign["delay"],
        victims=campaign["victims"],
        profile=campaign["profile"],
        jitter_pct=campaign["jitter"],
    )



def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    srv = sub.add_parser("server")
    srv.add_argument("--host", default="0.0.0.0")
    srv.add_argument("--port", type=int, default=8080)
    srv.add_argument("--tls", action="store_true")

    gen = sub.add_parser("generate")
    gen.add_argument("--base-url", default="http://localhost:8080")
    gen.add_argument("--iterations", type=int, default=100)
    gen.add_argument("--delay", type=float, default=2.0)
    gen.add_argument("--victims", default="demo")
    gen.add_argument("--profile", choices=C2_PROFILES.keys(), default="default")
    gen.add_argument("--jitter", type=float, default=0.2)

    real = sub.add_parser("realistic3")
    real.add_argument("--scale", type=float, default=1.0)

    args = p.parse_args()

    if args.cmd == "server":
        run_server(args.host, args.port, args.tls)

    elif args.cmd == "realistic3":
        for c in REALISTIC3_CAMPAIGNS:
            run_campaign(c, args.scale)

    elif args.cmd == "generate":
        generate_attack(
            base_urls=[args.base_url],
            iterations=args.iterations,
            delay=args.delay,
            victims=args.victims.split(","),
            profile=args.profile,
            jitter_pct=args.jitter,
        )


if __name__ == "__main__":
    main()
