"""Thoru shares PD's native storage schema, not its model implementation."""
from ..pd.dataset import PDDataset


class ThoruDataset(PDDataset):
    dataset_name = "thoru"
