"""Temps GPU par passe (phase 4, étape 4 : visualiseur, un temps par outil).

    t = GpuTimer(device)
    t.begin_frame()
    t.mark(enc, "début") ; …passe… ; t.mark(enc, "rendu") ; …passe… ; t.mark(enc, "cache")
    t.end_frame()
    t.last_ms        # {"rendu": ms, "cache": ms} : durées entre marques successives

Requêtes d'horodatage de SlangPy (QueryType.timestamp, résultats en secondes). Un anneau de
`ring` pools : les résultats d'une image sont lus quand sa case revient, `ring` images plus
tard (le GPU a fini), sans attendre la fin de l'image courante.
"""
from __future__ import annotations

import slangpy as spy


class GpuTimer:
    def __init__(self, device: spy.Device, max_marks: int = 16, ring: int = 3):
        self.max_marks = int(max_marks)
        self.pools = [device.create_query_pool(type=spy.QueryType.timestamp, count=self.max_marks)
                      for _ in range(ring)]
        self.names: list[list[str]] = [[] for _ in range(ring)]
        self.frame = 0
        self.last_ms: dict[str, float] = {}

    def _slot(self) -> int:
        return self.frame % len(self.pools)

    def begin_frame(self):
        i = self._slot()
        names = self.names[i]
        if len(names) > 1:                      # image écrite il y a `ring` images : lecture
            ts = self.pools[i].get_timestamp_results(0, len(names))
            self.last_ms = {names[k]: (ts[k] - ts[k - 1]) * 1e3 for k in range(1, len(names))}
        self.pools[i].reset()
        self.names[i] = []

    def mark(self, encoder: spy.CommandEncoder, name: str):
        i = self._slot()
        if len(self.names[i]) >= self.max_marks:
            raise RuntimeError("GpuTimer : trop de marques dans l'image")
        encoder.write_timestamp(self.pools[i], len(self.names[i]))
        self.names[i].append(name)

    def end_frame(self):
        self.frame += 1

    def text(self) -> str:
        return "  ".join(f"{k} {v:.2f}" for k, v in self.last_ms.items())
