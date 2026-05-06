import pytest

pexpect = pytest.importorskip("pexpect")
import sys


def run():
    try:
        child = pexpect.spawn("python3 main.py", dimensions=(24, 80))
        child.logfile = open("pexpect.log", "wb")
        child.expect(pexpect.EOF, timeout=2)
    except pexpect.TIMEOUT:
        print("Timeout reached, simulator is still running.")
        child.close()
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    run()
