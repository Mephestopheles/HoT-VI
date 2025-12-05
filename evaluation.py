import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import numpy as np
import logging
from typing import Tuple, Dict, Any

from config import CONFIG  # Import global configuration

# For clustering evaluation metrics
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score, mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _calculate_clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(-w)
    return sum([w[i, j] for i, j in zip(row_ind, col_ind)]) / y_pred.size


class Evaluation:
    def __init__(self, model: torch.nn.Module, test_data, experiment_type: str = "anomaly_detection") -> None:
        self.model = model
        self.test_data = test_data
        self.experiment_type = experiment_type.lower()
        # Set batch size from configuration based on task type
        if self.experiment_type in ["anomaly_detection", "forecasting"]:
            self.batch_size = CONFIG.training.anomaly_detection.batch_size
        elif self.experiment_type == "constrained_clustering":
            self.batch_size = CONFIG.training.constrained_clustering.batch_size
        else:
            self.batch_size = 50  # default value
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()  # Set the model to eval mode

    def evaluate(self) -> Dict[str, Any]:
        if self.experiment_type in ["anomaly_detection", "forecasting"]:
            return self._evaluate_time_series()
        elif self.experiment_type == "constrained_clustering":
            return self._evaluate_clustering()
        else:
            logger.error(f"Unsupported experiment type: {self.experiment_type}")
            raise ValueError(f"Unsupported experiment type: {self.experiment_type}")

    def _evaluate_time_series(self) -> Dict[str, float]:
        test_loader = DataLoader(self.test_data, batch_size=self.batch_size, shuffle=False)
        all_errors = []
        all_targets = []
        all_preds = []
        all_ground_truths = []
        
        with torch.no_grad():
            for batch_idx, (data, labels) in enumerate(test_loader):
                data = data.to(self.device)  # Expected shape (B, seq_length, input_dim)
                x_recon, (mu, std), z = self.model(data)
                batch_error = ((x_recon - data) ** 2).view(data.size(0), -1).mean(dim=1)  # (B,)
                all_errors.append(batch_error.cpu().numpy())

                all_preds.append(x_recon.cpu().numpy())
                all_ground_truths.append(data.cpu().numpy())
                all_targets.append(labels.cpu().numpy())
                
        errors = np.concatenate(all_errors, axis=0)  # shape (n_samples,)
        targets = np.concatenate(all_targets, axis=0)  # shape (n_samples,)
        
        if self.experiment_type == "anomaly_detection":
            threshold = errors.mean() + errors.std()
            preds = (errors > threshold).astype(int)
            if np.any(targets != 0):
                f1 = f1_score(targets, preds, zero_division=0)
            else:
                f1 = float('nan')
            result = {"F1": f1, "ELBO": float(errors.mean())}
            logger.info(f"Time Series Anomaly Detection Evaluation - Threshold: {threshold:.4f}, F1 Score: {f1:.4f}, ELBO (avg recon error): {errors.mean():.4f}")
            return result
        elif self.experiment_type == "forecasting":
            preds_np = np.concatenate(all_preds, axis=0)
            gt_np = np.concatenate(all_ground_truths, axis=0)
            mse = mean_squared_error(gt_np.flatten(), preds_np.flatten())
            mae = mean_absolute_error(gt_np.flatten(), preds_np.flatten())
            result = {"MSE": mse, "MAE": mae}
            logger.info(f"Time Series Forecasting Evaluation - MSE: {mse:.4f}, MAE: {mae:.4f}")
            return result
        else:
            logger.error("Unsupported time series evaluation mode.")
            raise ValueError("Unsupported time series evaluation mode.")

    def _evaluate_clustering(self) -> Dict[str, float]:
        test_loader = DataLoader(self.test_data, batch_size=self.batch_size, shuffle=False)
        latent_codes = []
        true_labels = []
        self.model.eval()
        with torch.no_grad():
            for data, labels in test_loader:
                data = data.to(self.device)
                mu, _ = self.model.encode(data)  # mu shape: (B, seq_len, latent_dim)
                mu_avg = mu.mean(dim=1)  # shape: (B, latent_dim)
                latent_codes.append(mu_avg.cpu().numpy())
                true_labels.append(labels.cpu().numpy())
        latent_codes_np = np.concatenate(latent_codes, axis=0)
        true_labels_np = np.concatenate(true_labels, axis=0)

        num_clusters = len(np.unique(true_labels_np))
        kmeans = KMeans(n_clusters=num_clusters, random_state=42)
        pred_labels = kmeans.fit_predict(latent_codes_np)

        acc = _calculate_clustering_accuracy(true_labels_np, pred_labels)
        nmi = normalized_mutual_info_score(true_labels_np, pred_labels)
        ari = adjusted_rand_score(true_labels_np, pred_labels)
        
        result = {"ACC": acc, "NMI": nmi, "ARI": ari}
        logger.info(f"Constrained Clustering Evaluation - ACC: {acc:.4f}, NMI: {nmi:.4f}, ARI: {ari:.4f}")
        return result


if __name__ == "__main__":
    dummy_data = torch.randn(100, CONFIG.training.anomaly_detection.input_sequence_length, 10)
    dummy_labels = (torch.rand(100) > 0.8).long()
    
    from torch.utils.data import TensorDataset
    test_dataset = TensorDataset(dummy_data, dummy_labels)
    
    from model import VAEModel
    dummy_params = {"input_dim": 10, "task": "time_series"}
    model = VAEModel(dummy_params)
    model.eval()
    
    eval_anomaly = Evaluation(model, test_dataset, experiment_type="anomaly_detection")
    results_anomaly = eval_anomaly.evaluate()
    print("Anomaly Detection Evaluation Metrics:", results_anomaly)
    
    eval_forecasting = Evaluation(model, test_dataset, experiment_type="forecasting")
    results_forecasting = eval_forecasting.evaluate()
    print("Forecasting Evaluation Metrics:", results_forecasting)
    
    dummy_features = torch.randn(500, 100)  # e.g., 500 samples, 100-dimensional features
    dummy_cluster_labels = torch.randint(0, 10, (500,))
    clustering_dataset = TensorDataset(dummy_features, dummy_cluster_labels)

    dummy_params_cluster = {"input_dim": 100, "task": "constrained_clustering"}
    model_cluster = VAEModel(dummy_params_cluster)
    model_cluster.eval()
    
    eval_cluster = Evaluation(model_cluster, clustering_dataset, experiment_type="constrained_clustering")
    results_cluster = eval_cluster.evaluate()
    print("Constrained Clustering Evaluation Metrics:", results_cluster)
