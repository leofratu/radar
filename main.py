#!/usr/bin/env python3
import curses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.simulation import RadarSimulation


def main() -> None:
    sim = RadarSimulation()
    curses.wrapper(sim.run_curses)


if __name__ == "__main__":
    main()
