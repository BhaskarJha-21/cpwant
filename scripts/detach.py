"""Run a command fully detached from the calling terminal/IDE (double fork + setsid, reparented to launchd).
Survives VS Code / Claude Code restarts.   python3 scripts/detach.py <logfile> <cmd...>"""
import os, sys
log, cmd = sys.argv[1], sys.argv[2:]
if os.fork(): sys.exit(0)
os.setsid()
if os.fork(): os._exit(0)
fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
os.dup2(fd, 1); os.dup2(fd, 2)
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
os.execvp(cmd[0], cmd)
