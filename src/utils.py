"""Utilidades comunes."""

import os
import sys


def hard_exit(code: int = 0) -> None:
    """Termina el proceso inmediatamente, sin teardown de DLLs.

    Workaround para Windows: la combinación torch(CUDA)+sklearn+matplotlib
    aborta con 0xC0000409 durante el detach de DLLs al cerrar el intérprete,
    DESPUÉS de que todo el trabajo haya terminado. os._exit() no basta
    (también pasa por el detach); TerminateProcess sí lo evita.

    Llamar solo al final del programa, con todos los archivos ya cerrados.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32")
        # argtypes explícitos: el pseudo-handle -1 debe ir como puntero de
        # 64 bits con signo extendido, no como c_int truncado
        kernel32.TerminateProcess.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        kernel32.TerminateProcess(ctypes.c_void_p(-1), code)
    os._exit(code)
