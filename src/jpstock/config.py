"""設定ファイル (config.toml) の読み込み。"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    provider: str = "jquants"
    db_path: str = "data/jpstock.db"
    start_date: str = "2021-01-01"
    end_date: str = ""                 # 空なら今日
    requests_per_minute: float = 5     # J-Quants の契約プランの上限（Free 5 / Light 60 / Standard 120 / Premium 500）
    fetch_extras: bool = True          # 信用残・空売りなどの追加データも取得するか
    codes: list[str] = field(default_factory=list)
    universe_market: str = "0111"


@dataclass
class ModelConfig:
    horizon: int = 20
    train_window: int = 500
    retrain_every: int = 20
    min_train_dates: int = 120


@dataclass
class FeatureConfig:
    # base（テクニカル+財務）に追加するグループ。`jpstock compare` で効果を確かめてから有効化する
    groups: list[str] = field(default_factory=list)


@dataclass
class BacktestConfig:
    top_n: int = 5
    rebalance_every: int = 20
    cost_bps: float = 10.0


@dataclass
class PaperConfig:
    initial_cash: float = 10_000_000
    top_n: int = 5
    lot_size: int = 100


@dataclass
class LLMConfig:
    enabled: bool = True
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    analyze_top_k: int = 5
    sentiment_weight: float = 0.1


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    base_dir: Path = field(default_factory=Path.cwd)

    @property
    def db_file(self) -> Path:
        p = Path(self.data.db_path)
        if self.data.provider == "sample":
            # 合成データは実データと混ざらないよう別ファイルに保存する
            p = p.with_name(p.stem + "_sample" + p.suffix)
        return p if p.is_absolute() else self.base_dir / p

    @property
    def reports_dir(self) -> Path:
        d = self.base_dir / "reports"
        return d / "sample" if self.data.provider == "sample" else d


def load_config(path: str | Path = "config.toml") -> Config:
    path = Path(path)
    if not path.exists():
        return Config(base_dir=path.resolve().parent)
    raw = tomllib.loads(path.read_text(encoding="utf-8-sig"))  # BOM 付きでも読めるように
    return Config(
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        features=FeatureConfig(**raw.get("features", {})),
        backtest=BacktestConfig(**raw.get("backtest", {})),
        paper=PaperConfig(**raw.get("paper", {})),
        llm=LLMConfig(**raw.get("llm", {})),
        base_dir=path.resolve().parent,
    )
