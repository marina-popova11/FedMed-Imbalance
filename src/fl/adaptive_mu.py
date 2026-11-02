class FixedMu:
    """Один и тот же μ для всех клиентов и всех раундов. μ = 0 даёт FedAvg."""
    def __init__(self, mu):
        self.mu = mu

    def __call__(self, client, round):
        return self.mu