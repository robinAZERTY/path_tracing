"""Alimentation : les mesures de vitesse se font sur secteur seulement.

Sur batterie, le portable bride GPU et CPU (mesuré en phase 3 : suite de tests à 115 s au
lieu de 21 s). Win32_Battery.BatteryStatus (documentation WMI de Microsoft,
learn.microsoft.com/windows/win32/cimwin32prov/win32-battery) : 1 = la batterie se décharge ;
2 = « Unknown », décrit comme « The system has access to AC so no battery is being
discharged » (ce qui ne veut pas dire qu'elle charge). Règle du projet : mesurer à 2.
"""
from __future__ import annotations

import subprocess
import sys


def battery_status() -> int | None:
    """BatteryStatus de WMI (2 = secteur) ; None si aucune batterie ou lecture impossible."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Battery).BatteryStatus"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.splitlines()[0]) if out else None
    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
        return None


def require_mains(force: bool = False):
    """Arrête le programme si la machine n'est pas sur secteur (sauf `force`)."""
    st = battery_status()
    if st in (None, 2):
        return
    msg = f"BatteryStatus = {st} (2 = secteur) : mesures de vitesse faussées sur batterie"
    if force:
        print(f"ATTENTION : {msg} (--force)", flush=True)
        return
    sys.exit(f"{msg} ; brancher le secteur ou passer --force")
