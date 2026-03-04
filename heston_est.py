"""
Heston Latent Variance Estimation via Particle Filtering
Author: Production-quality implementation
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm
from dataclasses import dataclass
from typing import Tuple


# ============================================================
# Configuration Dataclass
# ============================================================

@dataclass
class HestonParams:
    kappa: float   # Mean reversion speed
    theta: float   # Long-run variance
    xi: float      # Vol-of-vol
    rho: float     # Correlation (not used in returns-only filter)
    r: float       # Risk-free rate


# ============================================================
# Data Loader (Robust Version)
# ============================================================

def load_market_data(
    ticker: str,
    start: str,
    end: str
) -> Tuple[pd.Series, np.ndarray]:
    """
    Download adjusted price data and compute log returns.
    """

    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No data returned from yfinance.")

    # Flatten MultiIndex if necessary
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if "Close" not in data.columns:
        raise ValueError(f"'Close' column missing. Columns found: {data.columns}")

    prices = data["Close"].dropna()

    log_returns = np.log(prices).diff().dropna()

    return prices.loc[log_returns.index], log_returns.values


# ============================================================
# Particle Filter Implementation
# ============================================================

class HestonParticleFilter:

    def __init__(
        self,
        params: HestonParams,
        n_particles: int = 5000,
        dt: float = 1 / 252,
        resample_threshold: float = 0.5
    ):
        self.params = params
        self.n_particles = n_particles
        self.dt = dt
        self.resample_threshold = resample_threshold

        self.particles: np.ndarray = None
        self.log_weights: np.ndarray = None

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    def initialize(self, initial_variance: float):
        self.particles = np.full(self.n_particles, initial_variance)
        self.log_weights = np.zeros(self.n_particles) - np.log(self.n_particles)

    # --------------------------------------------------------
    # Propagation Step (Full Truncation Euler)
    # --------------------------------------------------------

    def propagate(self):

        kappa = self.params.kappa
        theta = self.params.theta
        xi = self.params.xi

        v = self.particles

        eps = np.random.randn(self.n_particles)

        v_next = (
            v
            + kappa * (theta - v) * self.dt
            + xi * np.sqrt(np.maximum(v, 0.0)) * np.sqrt(self.dt) * eps
        )

        self.particles = np.maximum(v_next, 1e-10)

    # --------------------------------------------------------
    # Weight Update
    # --------------------------------------------------------

    def update_weights(self, r_t: float):

        dt = self.dt
        r = self.params.r

        v = self.particles

        mean = (r - 0.5 * v) * dt
        var = np.maximum(v * dt, 1e-12)

        log_likelihood = norm.logpdf(r_t, loc=mean, scale=np.sqrt(var))

        self.log_weights += log_likelihood

        # Normalize in log-space
        max_log_weight = np.max(self.log_weights)
        weights = np.exp(self.log_weights - max_log_weight)
        weights /= np.sum(weights)

        self.log_weights = np.log(weights + 1e-300)

    # --------------------------------------------------------
    # Effective Sample Size
    # --------------------------------------------------------

    def effective_sample_size(self) -> float:
        weights = np.exp(self.log_weights)
        return 1.0 / np.sum(weights ** 2)

    # --------------------------------------------------------
    # Systematic Resampling
    # --------------------------------------------------------

    def resample(self):

        weights = np.exp(self.log_weights)

        positions = (
            np.random.rand() + np.arange(self.n_particles)
        ) / self.n_particles

        cumulative_sum = np.cumsum(weights)
        indexes = np.searchsorted(cumulative_sum, positions)

        self.particles = self.particles[indexes]
        self.log_weights = np.zeros(self.n_particles) - np.log(self.n_particles)

    # --------------------------------------------------------
    # Full Filtering Loop
    # --------------------------------------------------------

    def filter(self, returns: np.ndarray) -> np.ndarray:

        T = len(returns)
        filtered_variance = np.zeros(T)

        for t in range(T):

            self.propagate()
            self.update_weights(returns[t])

            if self.effective_sample_size() < self.resample_threshold * self.n_particles:
                self.resample()

            weights = np.exp(self.log_weights)
            filtered_variance[t] = np.sum(weights * self.particles)

        return filtered_variance


# ============================================================
# Main Execution
# ============================================================

def main():

    ticker = "SPY"
    start_date = "2018-01-01"
    end_date = "2024-01-01"

    print("Downloading market data...")
    prices, returns = load_market_data(ticker, start_date, end_date)

    print("Initializing model...")

    # Initial variance estimate (daily variance)
    v0 = np.var(returns[:30])

    params = HestonParams(
        kappa=3.0,
        theta=0.04,
        xi=0.5,
        rho=-0.7,
        r=0.03
    )

    pf = HestonParticleFilter(
        params=params,
        n_particles=5000
    )

    pf.initialize(v0)

    print("Running particle filter...")
    filtered_variance = pf.filter(returns)

    filtered_vol_annual = np.sqrt(filtered_variance * 252)

    print("Plotting results...")

    plt.figure(figsize=(10, 6))
    plt.plot(prices.index, filtered_vol_annual)
    plt.title("Heston Particle Filter - Estimated Annualized Volatility")
    plt.xlabel("Date")
    plt.ylabel("Volatility")
    plt.grid(True)
    plt.show()

    print("Done.")


if __name__ == "__main__":
    main()
