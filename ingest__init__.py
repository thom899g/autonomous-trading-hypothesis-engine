"""
Data ingestion module for the Autonomous Trading Hypothesis Engine.
Provides real-time market data collection and preprocessing from multiple sources.
"""

from .data_ingest import DataIngestEngine
from .preprocessor import DataPreprocessor

__all__ = ['DataIngestEngine', 'DataPreprocessor']