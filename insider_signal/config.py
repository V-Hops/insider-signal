"""Central settings. Every threshold that shapes a result lives here so a backtest
is reproducible from (config, data). Change a value -> re-run -> compare."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    data_dir: Path = Path("data")
    # SEC requires a descriptive User-Agent with contact details.
    sec_user_agent: str = "Victor Hopper victor.hopper.forex@gmail.com"

    benchmark: str = "SPY"
    # Holding periods in TRADING days.
    horizons: dict = field(default_factory=lambda: {"1m": 21, "3m": 63, "6m": 126, "12m": 252})
    cost_bps: float = 20.0          # round-trip cost, deducted from every trade
    cooldown_days: int = 365        # one event per ticker per signal per N calendar days

    # --- insider signals ---
    min_buy_value: float = 100_000  # USD, single filing, open-market purchase
    cluster_n: int = 3              # distinct insiders...
    cluster_window_days: int = 30   # ...within this many days
    no_sell_lookback_days: int = 90
    baseline_min_value: float = 10_000

    # --- congress signals ---
    congress_min_amount: float = 50_000   # lower bound of disclosed range
    congress_leaders: tuple = ()          # names exactly as in your data file
    exec_congress_window_days: int = 60

    # --- validation ---
    oos_start: str = "2023-01-01"   # decide this BEFORE looking at results
    n_boot: int = 2000
    seed: int = 7

    @property
    def raw(self) -> Path:
        return self.data_dir / "raw"

    prices_dir: str = "prices"      # sub-folder of data_dir; EODHD downloads use "prices_eodhd"

    @property
    def prices(self) -> Path:
        return self.data_dir / self.prices_dir
