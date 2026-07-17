"""Arranque de la app: la ventana principal se abre MAXIMIZADA (ocupa la pantalla).

Verifica que `app.main()` llama a `showMaximized()` y no a `show()`, sin abrir de
verdad el bucle de eventos (se sustituye `QApplication.exec` y la ventana por un
doble que solo anota qué método de mostrado se usó). Offscreen.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from PyQt6.QtWidgets import QApplication  # noqa: E402

from eeg_studio import app as app_mod  # noqa: E402


def main() -> int:
    calls = {"show": 0, "showMaximized": 0, "showFullScreen": 0}

    class _StubWin:
        def show(self):
            calls["show"] += 1

        def showMaximized(self):
            calls["showMaximized"] += 1

        def showFullScreen(self):
            calls["showFullScreen"] += 1

    orig_win, orig_exec = app_mod.MainWindow, QApplication.exec
    app_mod.MainWindow = lambda: _StubWin()          # sin ventana real
    QApplication.exec = lambda self: 0               # no bloquear en el bucle
    try:
        rc = app_mod.main()
    finally:
        app_mod.MainWindow = orig_win
        QApplication.exec = orig_exec

    print(f"[1] mostrado: {calls}")
    assert rc == 0, rc
    assert calls["showMaximized"] == 1, "la app debe abrirse maximizada"
    assert calls["show"] == 0, "no debe usarse show() (ventana no maximizada)"
    print("    la ventana principal se abre maximizada ✓")

    print("\nARRANQUE OK ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
