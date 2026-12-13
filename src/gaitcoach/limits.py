"""Accepted ranges for the numbers a runner types in. Shared by the CLI and the web app."""

SPEED_MS = (1.0, 8.0)          # treadmill speed, m/s
HEIGHT_CM = (120.0, 220.0)     # runner height, cm
CAPTURE_FPS = (24.0, 1000.0)   # real capture rate of a slow-motion file, frames per second
