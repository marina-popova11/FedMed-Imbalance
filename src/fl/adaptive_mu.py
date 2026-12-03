import numpy as np

class FixedMu:
    """Один и тот же μ для всех клиентов. μ = 0 даёт FedAvg."""
    def __init__(self, mu):
        self.mu = mu

    def __call__(self, client, round, prev_drift=None):
        return self.mu

class SizeMu:
    """μ_i = mu0 * n_i / mean(n): чем больше клиент, тем сильнее его удерживаем."""
    def __init__(self, sizes, mu0):
        s = np.asarray(sizes, dtype=float)
        self.mu = mu0 * s / s.mean()

    def __call__(self, client, round, prev_drift=None):
        return float(self.mu[client])

class DriftMu:
    """μ_i(t) = mu0 * clip(d_i(t-1) / mean(d(t-1)), lo, hi). В 1-м раунде у всех mu0."""
    def __init__(self, mu0, lo=0.25, hi=4.0):
        self.mu0, self.lo, self.hi = mu0, lo, hi

    def __call__(self, client, round, prev_drift=None):
        if prev_drift is None:
            return self.mu0
        r = prev_drift[client] / np.mean(prev_drift)
        return float(self.mu0 * np.clip(r, self.lo, self.hi))


class LabelMu:
    """μ_i = mu0 * max(0.1, 1 + beta * (J_i / mean(J) - 1)).
    beta > 0: непохожих клиентов удерживаем сильнее; beta < 0: даём им больше свободы."""
    def __init__(self, jsd_values, mu0, beta):
        j = np.asarray(jsd_values, dtype=float)
        self.mu = mu0 * np.maximum(0.1, 1 + beta * (j / j.mean() - 1))

    def __call__(self, client, round, prev_drift=None):
        return float(self.mu[client])

class MatchedMu:
    """Контроль: одинаковый μ у всех, равный средневзвешенному (по числу снимков) μ стратегии size."""
    def __init__(self, sizes, mu0):
        s = np.asarray(sizes, dtype=float)
        m = mu0 * s / s.mean()
        self.mu = float(np.sum(s / s.sum() * m))

    def __call__(self, client, round, prev_drift=None):
        return self.mu


class AntiSizeMu:
    """Контроль: те же значения μ, что у size, но в обратном порядке (большой μ у малого клиента)."""
    def __init__(self, sizes, mu0):
        s = np.asarray(sizes, dtype=float)
        m = mu0 * s / s.mean()
        order = np.argsort(s)
        anti = np.empty_like(m)
        anti[order] = np.sort(m)[::-1]
        self.mu = anti

    def __call__(self, client, round, prev_drift=None):
        return float(self.mu[client])

class ExcessMu:
    """μ_i = mu_max * max(0, w_i - 1/k) / max_j(w_j - 1/k): штрафуем только клиентов
    с долей данных выше средней, самый крупный получает mu_max."""
    def __init__(self, sizes, mu_max):
        s = np.asarray(sizes, dtype=float)
        w = s / s.sum()
        ex = np.maximum(0.0, w - 1.0 / len(s))
        self.mu = mu_max * ex / ex.max() if ex.max() > 0 else np.zeros_like(w)

    def __call__(self, client, round, prev_drift=None):
        return float(self.mu[client])