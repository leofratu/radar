import os
import pty
import sys
import time


def run():
    """Optional PTY smoke of the TUI — not part of the unit suite."""
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        os.environ["LINES"] = "40"
        os.environ["COLUMNS"] = "130"
        import fcntl
        import struct
        import termios

        winsize = struct.pack("HHHH", 40, 130, 0, 0)
        fcntl.ioctl(sys.stdout.fileno(), termios.TIOCSWINSZ, winsize)
        # Prefer project venv python if present
        py = os.path.join(os.path.dirname(__file__), ".venv", "bin", "python")
        if not os.path.isfile(py):
            py = "python3"
        os.execvp(py, [py, "main.py"])
    else:
        time.sleep(1.5)
        try:
            output = os.read(fd, 20480)
            print("OUTPUT:", repr(output[-200:]))
        except OSError:
            print("Process finished early")

        ret = os.waitpid(pid, os.WNOHANG)
        if ret == (0, 0):
            print("Still running!")
            os.kill(pid, 9)
        else:
            print(f"Process exited with {ret}")


if __name__ == "__main__":
    run()
