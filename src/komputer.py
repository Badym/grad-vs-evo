"""Długie liczenie na zwykłym komputerze: bez zasypiania i bez przeszkadzania innym programom."""

import ctypes
import sys
from contextlib import contextmanager

NIE_ZASYPIAJ, DO_ODWOLANIA = 0x00000001, 0x80000000
NISKI_PRIORYTET = 0x00004000


@contextmanager
def bez_zasypiania():
    """Komputer nie zaśnie sam, dopóki trwa liczenie. Ustawień Windowsa to nie zmienia."""
    if sys.platform != "win32":
        yield
        return
    ustaw = ctypes.windll.kernel32.SetThreadExecutionState
    ustaw.argtypes, ustaw.restype = [ctypes.c_uint], ctypes.c_uint
    ustaw(DO_ODWOLANIA | NIE_ZASYPIAJ)
    try:
        yield
    finally:
        ustaw(DO_ODWOLANIA)


def ustap_innym():
    """Inne programy mają pierwszeństwo do procesora."""
    if sys.platform == "win32":
        jadro = ctypes.windll.kernel32
        jadro.GetCurrentProcess.restype = ctypes.c_void_p
        jadro.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        jadro.SetPriorityClass(jadro.GetCurrentProcess(), NISKI_PRIORYTET)
