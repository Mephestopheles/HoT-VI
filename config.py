from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class AnomalyDetectionConfig:
    """Configuration parameters for anomaly detection experiments."""
    input_sequence_length: int = 100
    gru_hidden_units: int = 500
    latent_dimension: int = 3
    batch_size: int = 50
    epochs: int = 20
    optimizer: str = "Adam"
    learning_rate: float = 0.001
    l2_regularization: float = 0.0001


@dataclass(frozen=True)
class ForecastingConfig:
    """Configuration parameters for time series forecasting experiments."""
    latent_dimension: int = 128
    batch_size: int = 50
    epochs: int = 10
    optimizer: str = "Adam"
    learning_rate: float = 0.001
    lr_decay: float = 0.95
    early_stopping_epochs: int = 10


@dataclass(frozen=True)
class ConstrainedClusteringConfig:
    """Configuration parameters for constrained clustering experiments."""
    encoder_dims: List[int] = field(default_factory=lambda: [500, 500, 2000, 10])
    batch_size: int = 256
    epochs_mnist: int = 1000
    epochs_other: int = 500
    optimizer: str = "Adam"
    learning_rate: float = 0.001
    lr_decay: float = 0.9
    epochs_decay: int = 20


@dataclass(frozen=True)
class TrainingConfig:
    anomaly_detection: AnomalyDetectionConfig = AnomalyDetectionConfig()
    forecasting: ForecastingConfig = ForecastingConfig()
    constrained_clustering: ConstrainedClusteringConfig = ConstrainedClusteringConfig()


@dataclass(frozen=True)
class ModelConfig:
    k_order: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    tree_structure: bool = False


@dataclass(frozen=True)
class DatasetConfig:
    anomaly_detection: List[str] = field(default_factory=lambda: ["SMAP", "MSL", "SMD"])
    forecasting: List[str] = field(default_factory=lambda: ["ETTh1", "ETTm1", "Electricity", "Exchange", "Weather"])
    constrained_clustering: List[str] = field(default_factory=lambda: ["MNIST", "FashionMNIST", "Reuters", "STL10"])


@dataclass(frozen=True)
class LoggingConfig:
    log_interval: int = 10
    save_model: bool = True
    model_save_path: str = "saved_models/model.pt"


@dataclass(frozen=True)
class Config:
    training: TrainingConfig = TrainingConfig()
    model: ModelConfig = ModelConfig()
    dataset: DatasetConfig = DatasetConfig()
    logging: LoggingConfig = LoggingConfig()


CONFIG = Config()


def get_config() -> Config:
    return CONFIG


if __name__ == "__main__":
    config = get_config()
    print("Training Configuration for Anomaly Detection:")
    print(config.training.anomaly_detection)
    print("\nTraining Configuration for Forecasting:")
    print(config.training.forecasting)
    print("\nTraining Configuration for Constrained Clustering:")
    print(config.training.constrained_clustering)
    print("\nModel Configuration:")
    print(config.model)
    print("\nDataset Configuration:")
    print(config.dataset)
    print("\nLogging Configuration:")
    print(config.logging)
