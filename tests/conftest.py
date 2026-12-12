from __future__ import annotations

import pandas as pd
import pytest

from src.services.sample_data import generate_sample_dataset_and_config


@pytest.fixture
def sample_bundle() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    return generate_sample_dataset_and_config()