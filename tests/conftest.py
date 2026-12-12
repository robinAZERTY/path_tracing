"""Appareil partagé pour toute la session (programmes compilés une fois, cache disque)."""
import numpy as np
import pytest

from pathtracer import device as dev


@pytest.fixture(scope="session")
def device():
    return dev.get_device()


@pytest.fixture(scope="session")
def kmod(device):
    """Module de test du noyau (shaders/testing.slang), appels vectorisés."""
    return dev.module(device, "testing.slang")


def assert_close(mean, se, exact, tol=1e-6, k=4.0):
    """|estimation − exact| ≤ k erreurs-types + tol."""
    assert abs(mean - exact) <= k * se + tol, f"{mean} ± {se} ≠ {exact}"


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def chi2_z(obs, exp):
    """χ² (cases d'effectif attendu < 5 regroupées) ramené à une loi normale
    (Wilson-Hilferty) ; repris de l'ancien test_rough.py."""
    order = np.argsort(exp)
    o, e = obs[order], exp[order]
    small = e < 5
    o = np.append(o[~small], o[small].sum())
    e = np.append(e[~small], e[small].sum())
    chi2 = np.sum((o - e) ** 2 / np.where(e > 0, e, 1))
    k = len(e) - 1
    return ((chi2 / k) ** (1 / 3) - (1 - 2 / (9 * k))) / np.sqrt(2 / (9 * k))
