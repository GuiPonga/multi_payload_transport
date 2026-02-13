import torch

class SuccessMeter:
    """
    Tracks last-K episode outcomes (1=success, 0=failure) per environment.
    Efficient for vectorized training using PyTorch tensors.
    """
    def __init__(self, n_envs: int, window: int = 100, device=None):
        self.n_envs = n_envs
        self.window = window
        self.device = device if device is not None else torch.device('cpu')
        # Store outcomes as uint8: shape [n_envs, window]
        self.buf = torch.zeros(n_envs, window, dtype=torch.uint8, device=self.device)
        # Per-env write pointer (0..window-1)
        self.ptr = torch.zeros(n_envs, dtype=torch.int64, device=self.device)
        # How many episodes we have recorded per env (cap at window)
        self.count = torch.zeros(n_envs, dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def update(self, term_mask: torch.Tensor, success_mask: torch.Tensor):
        """
        term_mask: Bool tensor [n_envs], True where an env terminated this step (any reason).
        success_mask: Bool tensor [n_envs], True where an env terminated due to success.
                      Must be a subset of term_mask (i.e., success implies termination).
        """
        # Indices of envs that terminated this step
        idx = torch.nonzero(term_mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return

        # Positions in circular buffer for these envs
        pos = self.ptr[idx] % self.window

        # Outcomes to write: 1 for success, 0 for non-success terminations
        outcomes = success_mask[idx].to(torch.uint8)

        # Write outcomes at current positions
        self.buf[idx, pos] = outcomes

        # Advance pointers and counts
        self.ptr[idx] = (self.ptr[idx] + 1) % self.window
        self.count[idx] = torch.clamp(self.count[idx] + 1, max=self.window)

    @torch.no_grad()
    def per_env_rate(self) -> torch.Tensor:
        """
        Returns per-env success rate over last up-to-window episodes as float tensor [n_envs].
        Envs with zero recorded episodes get NaN.
        """
        successes = self.buf.sum(dim=1, dtype=torch.int64)
        denom = self.count.clamp(min=1)
        rates = successes.to(torch.float32) / denom.to(torch.float32)
        # Mark envs with no data as NaN
        rates = torch.where(self.count > 0, rates, torch.full_like(rates, float('nan')))
        return rates

    @torch.no_grad()
    def macro_avg(self) -> float:
        r = self.per_env_rate()
        mask = ~torch.isnan(r)
        if mask.any():
            return float(r[mask].mean().item())
        return float('nan')

    @torch.no_grad()
    def micro_avg(self) -> float:
        """
        Pooled rate over all buffers (weighted by how many episodes each env has in its window).
        """
        successes = self.buf.sum().item()
        total = int(self.count.sum().item())
        if total == 0:
            return float('nan')
        return float(successes / total)