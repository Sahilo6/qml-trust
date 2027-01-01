"""Host side of the physical bench: talks to firmware/bench/bench.ino over USB serial.

SerialBench.measure_p0 has the same signature as bench_model.SimBench.measure_p0, so every script runs
unchanged on the simulator (--sim) or on the real bench (--port /dev/tty.usbmodemXXXX).
UNTESTED ON HARDWARE until the parts arrive; the simulator path is tested.
"""
import time

import numpy as np


class SerialBench:
    def __init__(self, port, n_plates=6, settle_s=0.35, reads=2, baud=115200):
        import serial  # pip install pyserial
        self.s = serial.Serial(port, baud, timeout=5)
        time.sleep(2.0)  # the Uno resets when the port opens
        self.P, self.settle, self.reads = n_plates, settle_s, reads
        assert self._cmd("P").startswith("BENCH"), "no bench firmware on this port"
        self.dark = self._dark()

    def _cmd(self, line):
        self.s.write((line + "\n").encode())
        return self.s.readline().decode().strip()

    def _set(self, plate_deg, analyzer_deg):
        deg = list(np.clip(plate_deg, 0, 180)) + [float(np.clip(analyzer_deg, 0, 180))]
        assert self._cmd("S " + " ".join(f"{d:.2f}" for d in deg)) == "OK"
        time.sleep(self.settle)

    def _read(self):
        mean, _ = map(float, self._cmd(f"M {self.reads}").split())
        return mean

    def _dark(self):
        self._cmd("L 0"); time.sleep(0.3)
        d = self._read()
        self._cmd("L 1"); time.sleep(0.3)
        return d

    def measure_p0(self, angles):
        """angles: (n, P) commanded plate angles in radians (any real value; mapped into the servo's 0..180
        deg because a waveplate is 180-deg periodic). Analyzer at 0 deg reads I_H, at 90 deg reads I_V."""
        out = []
        for a in np.atleast_2d(angles):
            deg = np.rad2deg(np.mod(a, np.pi))
            self._set(deg, 0.0); iH = max(self._read() - self.dark, 0.0)
            self._set(deg, 90.0); iV = max(self._read() - self.dark, 0.0)
            out.append(iH / (iH + iV) if iH + iV > 0 else 0.5)
        return np.array(out)

    def recheck_dark(self):
        self.dark = self._dark()
        return self.dark
