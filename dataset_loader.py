import os
import logging
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any

import torch
from torch.utils.data import Dataset, TensorDataset, random_split
from torchvision import datasets, transforms

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    def __init__(self, windows: torch.Tensor, labels: torch.Tensor = None) -> None:
        self.windows = windows
        self.labels = labels

    def __len__(self) -> int:
        return self.windows.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        window = self.windows[idx]
        if self.labels is not None:
            label = self.labels[idx]
        else:
            label = torch.tensor(0, dtype=torch.long)
        return window, label


class DatasetLoader:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.anomaly_datasets = config.dataset.anomaly_detection  # List[str]
        self.forecasting_datasets = config.dataset.forecasting      # List[str]
        self.clustering_datasets = config.dataset.constrained_clustering  # List[str]
        self.input_seq_length = config.training.anomaly_detection.input_sequence_length
        self.train_ratio = 0.8

    def load_data(self) -> Dict[str, Dict[str, Tuple[Dataset, Dataset]]]:
        data_splits: Dict[str, Dict[str, Tuple[Dataset, Dataset]]] = {
            "anomaly_detection": {},
            "forecasting": {},
            "constrained_clustering": {}
        }

        # Load time series datasets for anomaly detection
        for ds_name in self.anomaly_datasets:
            try:
                logger.info(f"Loading anomaly detection dataset: {ds_name}")
                train_ds, test_ds = self._load_time_series_dataset(dataset_name=ds_name, task="anomaly_detection")
                data_splits["anomaly_detection"][ds_name] = (train_ds, test_ds)
            except Exception as e:
                logger.error(f"Failed to load anomaly detection dataset '{ds_name}': {e}")
                raise

        # Load time series datasets for forecasting
        for ds_name in self.forecasting_datasets:
            try:
                logger.info(f"Loading forecasting dataset: {ds_name}")
                train_ds, test_ds = self._load_time_series_dataset(dataset_name=ds_name, task="forecasting")
                data_splits["forecasting"][ds_name] = (train_ds, test_ds)
            except Exception as e:
                logger.error(f"Failed to load forecasting dataset '{ds_name}': {e}")
                raise

        # Load clustering datasets for constrained clustering
        for ds_name in self.clustering_datasets:
            try:
                logger.info(f"Loading constrained clustering dataset: {ds_name}")
                train_ds, test_ds = self._load_clustering_dataset(dataset_name=ds_name)
                data_splits["constrained_clustering"][ds_name] = (train_ds, test_ds)
            except Exception as e:
                logger.error(f"Failed to load clustering dataset '{ds_name}': {e}")
                raise

        return data_splits

    def _load_time_series_dataset(self, dataset_name: str, task: str = "anomaly_detection") -> Tuple[Dataset, Dataset]:
        data_file = os.path.join("data", "timeseries", f"{dataset_name}.csv")
        if os.path.exists(data_file):
            logger.info(f"Found CSV file for {dataset_name}: {data_file}")
            df = pd.read_csv(data_file)
            data_np = df.select_dtypes(include=[np.number]).values
        else:
            logger.warning(f"CSV file for {dataset_name} not found. Generating synthetic data.")
            num_steps = 1000
            num_features = 10
            data_np = np.random.randn(num_steps, num_features).astype(np.float32)

        data_tensor = torch.from_numpy(data_np)

        mean = torch.mean(data_tensor, dim=0, keepdim=True)
        std = torch.std(data_tensor, dim=0, keepdim=True) + 1e-6  # avoid division by zero
        data_tensor = (data_tensor - mean) / std

        window_length = self.input_seq_length

        windows = self._create_windows(data_tensor, window_length)
        num_windows = windows.shape[0]

        labels = torch.zeros(num_windows, dtype=torch.long)

        train_size = int(self.train_ratio * num_windows)
        test_size = num_windows - train_size
        dataset = TimeSeriesDataset(windows, labels)
        train_dataset, test_dataset = random_split(dataset, [train_size, test_size],
                                                    generator=torch.Generator().manual_seed(42))
        return train_dataset, test_dataset

    def _create_windows(self, data: torch.Tensor, window_size: int) -> torch.Tensor:
        num_steps, num_features = data.shape
        if num_steps < window_size:
            raise ValueError("Time series length is less than the window size.")

        windows = []
        for start in range(num_steps - window_size + 1):
            window = data[start:start + window_size, :]
            windows.append(window.unsqueeze(0))  # add batch dimension
        windows_tensor = torch.cat(windows, dim=0)
        return windows_tensor

    def _load_clustering_dataset(self, dataset_name: str) -> Tuple[Dataset, Dataset]:
        dataset_name_lower = dataset_name.lower()
        if dataset_name_lower == "mnist":
            transform = transforms.Compose([transforms.ToTensor(),
                                            transforms.Lambda(lambda x: x.view(-1))])
            train_dataset = datasets.MNIST(root="data/clustering", train=True, download=True, transform=transform)
            test_dataset = datasets.MNIST(root="data/clustering", train=False, download=True, transform=transform)
        elif dataset_name_lower == "fashionmnist":
            transform = transforms.Compose([transforms.ToTensor(),
                                            transforms.Lambda(lambda x: x.view(-1))])
            train_dataset = datasets.FashionMNIST(root="data/clustering", train=True, download=True, transform=transform)
            test_dataset = datasets.FashionMNIST(root="data/clustering", train=False, download=True, transform=transform)
        elif dataset_name_lower == "stl10" or dataset_name_lower == "stl-10":
            transform = transforms.Compose([transforms.ToTensor(),
                                            transforms.Lambda(lambda x: x.view(-1))])
            train_dataset = datasets.STL10(root="data/clustering", split="train", download=True, transform=transform)
            test_dataset = datasets.STL10(root="data/clustering", split="test", download=True, transform=transform)
        elif dataset_name_lower == "reuters":
            data_file = os.path.join("data", "clustering", "Reuters.csv")
            if os.path.exists(data_file):
                logger.info(f"Found Reuters CSV file: {data_file}")
                df = pd.read_csv(data_file)
                feature_cols = df.columns[:2000]
                data_np = df[feature_cols].values.astype(np.float32)
                labels_np = df['label'].values if 'label' in df.columns else np.zeros(data_np.shape[0], dtype=np.int64)
            else:
                logger.warning("Reuters dataset CSV not found. Generating synthetic Reuters-like data.")
                num_samples = 10000
                num_features = 2000
                data_np = np.random.rand(num_samples, num_features).astype(np.float32)
                labels_np = np.random.randint(0, 10, size=(num_samples,))  # Assume 10 clusters
            data_tensor = torch.from_numpy(data_np)
            labels_tensor = torch.from_numpy(labels_np).long()
            full_dataset = TensorDataset(data_tensor, labels_tensor)
            train_size = int(self.train_ratio * len(full_dataset))
            test_size = len(full_dataset) - train_size
            train_dataset, test_dataset = random_split(full_dataset,
                                                       [train_size, test_size],
                                                       generator=torch.Generator().manual_seed(42))
        else:
            raise ValueError(f"Unsupported clustering dataset: {dataset_name}")

        return train_dataset, test_dataset
