from .adaptive import AdaptiveConfig, AdaptiveMarketMaker
from .baselines import AvellanedaStoikovAgent, NaiveAgent

__all__ = ["AdaptiveConfig", "AdaptiveMarketMaker", "AvellanedaStoikovAgent", "NaiveAgent", "make_agent", "AGENTS"]

AGENTS = ("naive", "avellaneda_stoikov", "adaptive")


def make_agent(name: str):
    if name == "naive":
        return NaiveAgent()
    if name == "avellaneda_stoikov":
        return AvellanedaStoikovAgent()
    if name == "adaptive":
        return AdaptiveMarketMaker()
    raise ValueError(f"unknown agent {name!r}; choose from {AGENTS}")
