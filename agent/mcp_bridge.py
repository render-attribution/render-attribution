#!/usr/bin/env python3
"""Bridge stdio from inside the sandbox to the MCP server outside over one local TCP connection.

  mcp_bridge.py serve PORTFILE -- CMD ARGS...   (outside) accept one connection and run CMD on it
  mcp_bridge.py connect PORT                    (inside) pipe stdin / stdout to 127.0.0.1:PORT"""
import os
import sys
import socket
import threading
import subprocess


def serve(pf, cmd):
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    s.listen(1)
    open(pf + '.tmp', 'w').write(str(s.getsockname()[1]))
    os.rename(pf + '.tmp', pf)
    c, _ = s.accept()
    s.close()
    p = subprocess.Popen(cmd, stdin=c.fileno(), stdout=c.fileno(), stderr=open(pf + '.stderr', 'w'))
    c.close()
    return p.wait()


def connect(port):
    s = socket.create_connection(('127.0.0.1', port))

    def up():
        for b in iter(lambda: os.read(0, 65536), b''):
            s.sendall(b)
        s.shutdown(socket.SHUT_WR)
    threading.Thread(target=up, daemon=True).start()
    for b in iter(lambda: s.recv(65536), b''):
        os.write(1, b)


if __name__ == '__main__':
    if sys.argv[1] == 'serve':
        assert sys.argv[3] == '--'
        sys.exit(serve(sys.argv[2], sys.argv[4:]))
    connect(int(sys.argv[2]))
