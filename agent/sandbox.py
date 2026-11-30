#!/usr/bin/env python3
"""Landlock jail (Linux >= 6.7, no root). Runs CMD with file access limited to the given paths
and outbound TCP limited to the given ports. Everything else is invisible to CMD and its children.
Usage: sandbox.py --ro P [--ro P ...] --rw P [...] --port N [...] -- CMD ARGS..."""
import ctypes, os, sys, argparse

libc = ctypes.CDLL(None, use_errno=True)
SYS_CREATE, SYS_ADD, SYS_RESTRICT = 444, 445, 446
EXEC, WFILE, RFILE, RDIR = 1, 2, 4, 8
MK_ALL = 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096   # remove and make all file types
REFER, TRUNC = 8192, 16384
FS_ALL = EXEC | WFILE | RFILE | RDIR | MK_ALL | REFER | TRUNC
FILE_ONLY = EXEC | WFILE | RFILE | TRUNC
NET_CONNECT = 2


class Ruleset(ctypes.Structure):
    _fields_ = [('fs', ctypes.c_uint64), ('net', ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('access', ctypes.c_uint64), ('fd', ctypes.c_int32)]


class PortRule(ctypes.Structure):
    _fields_ = [('access', ctypes.c_uint64), ('port', ctypes.c_uint64)]


def die(msg):
    sys.exit('sandbox: %s: %s' % (msg, os.strerror(ctypes.get_errno())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ro', action='append', default=[]); ap.add_argument('--rw', action='append', default=[])
    ap.add_argument('--port', action='append', type=int, default=[]); ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
    if libc.syscall(SYS_CREATE, None, 0, 1) < 4:
        sys.exit('sandbox: landlock ABI >= 4 required')
    rs = Ruleset(FS_ALL, NET_CONNECT)
    fd = libc.syscall(SYS_CREATE, ctypes.byref(rs), ctypes.sizeof(rs), 0)
    if fd < 0: die('create_ruleset')
    for paths, acc in ((a.ro, EXEC | RFILE | RDIR), (a.rw, FS_ALL)):
        for p in paths:
            if not os.path.exists(p):
                continue
            pfd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            r = PathRule(acc if os.path.isdir(p) else acc & FILE_ONLY, pfd)
            if libc.syscall(SYS_ADD, fd, 1, ctypes.byref(r), 0) != 0: die('add_rule ' + p)
            os.close(pfd)
    for port in a.port:
        r = PortRule(NET_CONNECT, port)
        if libc.syscall(SYS_ADD, fd, 2, ctypes.byref(r), 0) != 0: die('add_rule port %d' % port)
    if libc.prctl(38, 1, 0, 0, 0) != 0: die('no_new_privs')
    if libc.syscall(SYS_RESTRICT, fd, 0) != 0: die('restrict_self')
    os.close(fd)
    os.execvp(cmd[0], cmd)


if __name__ == '__main__':
    main()
