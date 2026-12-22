#!/usr/bin/env python3
"""SSL termination proxy: HTTPS:8443 → HTTP:8080 (loopback).

Lets a single HTTP app process serve both:
  - LAN users via HTTPS (this proxy terminates TLS, forwards plaintext to app)
  - Tunnel users via plain HTTP (connect to port 8080 directly)

All connections reach the same app process → shared broadcast queues work.

Usage: python3 ssl_proxy.py [listen_port [backend_port [cert [key]]]]
"""
import logging
import socket
import ssl
import sys
import threading

logging.basicConfig(level=logging.INFO, format="%(asctime)s ssl_proxy %(levelname)s %(message)s")
log = logging.getLogger("ssl_proxy")

LISTEN_PORT  = int(sys.argv[1]) if len(sys.argv) > 1 else 8443
BACKEND_PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
CERT_FILE    = sys.argv[3] if len(sys.argv) > 3 else "cert.pem"
KEY_FILE     = sys.argv[4] if len(sys.argv) > 4 else "key.pem"
BUFSIZE      = 65536


def _relay(src: socket.socket, dst: socket.socket) -> None:
    try:
        while chunk := src.recv(BUFSIZE):
            dst.sendall(chunk)
    except Exception:
        pass
    finally:
        for s in (src, dst):
            try: s.shutdown(socket.SHUT_RDWR)
            except Exception: pass
            try: s.close()
            except Exception: pass


def _handle(client: ssl.SSLSocket) -> None:
    try:
        backend = socket.create_connection(("127.0.0.1", BACKEND_PORT))
    except Exception as exc:
        log.warning("backend connect failed: %s", exc)
        try: client.close()
        except Exception: pass
        return
    t = threading.Thread(target=_relay, args=(backend, client), daemon=True)
    t.start()
    _relay(client, backend)
    t.join()


ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(CERT_FILE, KEY_FILE)

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("0.0.0.0", LISTEN_PORT))
srv.listen(256)
log.info("Listening on HTTPS:%d → HTTP:%d", LISTEN_PORT, BACKEND_PORT)

while True:
    try:
        conn, addr = srv.accept()
        try:
            ssl_conn = ctx.wrap_socket(conn, server_side=True)
        except ssl.SSLError as exc:
            log.debug("SSL handshake failed from %s: %s", addr, exc)
            try: conn.close()
            except Exception: pass
            continue
        threading.Thread(target=_handle, args=(ssl_conn,), daemon=True).start()
    except Exception as exc:
        log.warning("accept error: %s", exc)
