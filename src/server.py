"""Prediction server for the Unity simulation (ShooterPredictor.cs). Start it, then press Play.

    python src/server.py                        # Ctrl+C to stop
    python src/server.py --log results/session1 # also save every message received

This is a rewrite: the server used in the study was not recovered (see README.md).
"""
import sys

sys.dont_write_bytecode = True      # keep src/ free of __pycache__
import argparse
import socket
from pathlib import Path

import logs
from predictor import Predictor
from settings import CFG


def respond(predictor, text):
    """Message from Unity -> reply to Unity."""
    message = logs.parse(text)
    path = predictor.handle(message)
    return logs.reply(float(message["t_total"]), path, float(message["pos"][2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="folder for the received messages")
    folder = parser.parse_args().log
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    cfg = CFG["server"]
    predictor = Predictor()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((cfg["ip"], cfg["port_receive"]))
        sock.settimeout(1.0)                                  # so that Ctrl+C is noticed
        print(f"listening on {cfg['ip']}:{cfg['port_receive']}", flush=True)
        count = 0
        while True:
            try:
                data, _ = sock.recvfrom(65535)                # a message is several kilobytes
            except (TimeoutError, ConnectionResetError):      # reset: Unity is not listening yet
                continue
            text = data.decode("utf-8")
            if folder:
                (folder / f"{count}.txt").write_text(text)
            count += 1
            try:
                sock.sendto(respond(predictor, text).encode(), (cfg["ip"], cfg["port_send"]))
            except ValueError as error:
                print("skipped a message that could not be read:", error, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped")
