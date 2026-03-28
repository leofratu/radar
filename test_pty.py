import pty
import os
import time


def run():
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        os.environ["LINES"] = "40"
        os.environ["COLUMNS"] = "130"
        import termios, struct, fcntl

        winsize = struct.pack("HHHH", 40, 130, 0, 0)
        fcntl.ioctl(sys.stdout.fileno(), termios.TIOCSWINSZ, winsize)
        os.execvp("python3", ["python3", "main.py"])
    else:
        time.sleep(1.5)
        # Read whatever was outputted
        try:
            output = os.read(fd, 20480)
            print("OUTPUT:", repr(output[-200:]))
        except OSError:
            print("Process finished early")

        # Check if process is still running
        ret = os.waitpid(pid, os.WNOHANG)
        if ret == (0, 0):
            print("Still running!")
            os.kill(pid, 9)
        else:
            print(f"Process exited with {ret}")


if __name__ == "__main__":
    import sys

    run()
