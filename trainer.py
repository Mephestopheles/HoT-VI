import time
import logging
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import CONFIG  # Import the global configuration

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Trainer:
    def __init__(self, model: torch.nn.Module, train_data, eval_data, config: CONFIG.__class__) -> None:
        self.model = model
        self.train_data = train_data
        self.eval_data = eval_data

        if hasattr(model, "task"):
            if model.task == "time_series":
                self.task_config = config.training.anomaly_detection
            elif model.task == "forecasting":
                self.task_config = config.training.forecasting
            elif model.task == "constrained_clustering":
                self.task_config = config.training.constrained_clustering
            else:
                self.task_config = config.training.anomaly_detection
        else:
            self.task_config = config.training.anomaly_detection

        self.batch_size = self.task_config.batch_size
        self.epochs = self.task_config.epochs
        self.learning_rate = self.task_config.learning_rate

        self.lr_decay = getattr(self.task_config, "lr_decay", 1.0)
        self.early_stopping_epochs = getattr(self.task_config, "early_stopping_epochs", None)
        self.l2_reg = getattr(self.task_config, "l2_regularization", 0.0)

        self.log_interval = config.logging.log_interval

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), 
                                          lr=self.learning_rate, 
                                          weight_decay=self.l2_reg)

        if self.lr_decay < 1.0:
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=self.lr_decay)
        else:
            self.scheduler = None

        logger.info(f"Trainer initialized on device {self.device} with {self.epochs} epochs, batch size {self.batch_size}.")

    def train(self) -> None:
        train_loader = DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True)
        best_eval_loss = float("inf")
        epochs_no_improve = 0
        
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            start_time = time.time()
            for batch_idx, (data, _) in enumerate(train_loader, start=1):
                data = data.to(self.device)
                self.optimizer.zero_grad()

                x_recon, (mu, std), z = self.model(data)
                recon_loss = F.mse_loss(x_recon, data, reduction="sum") / data.size(0)
                kl_loss = -0.5 * torch.sum(1 + 2 * torch.log(std + 1e-8) - mu.pow(2) - std.pow(2)) / data.size(0)

                loss = recon_loss + kl_loss
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()

                if batch_idx % self.log_interval == 0:
                    logger.info(f"Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] "
                                f"Loss: {loss.item():.6f} | Recon Loss: {recon_loss.item():.6f} | KL Loss: {kl_loss.item():.6f}")
            avg_epoch_loss = epoch_loss / len(train_loader)
            elapsed_time = time.time() - start_time
            logger.info(f"Epoch {epoch} completed in {elapsed_time:.2f}s with average loss {avg_epoch_loss:.6f}")

            eval_loss = self.evaluate_loss()
            logger.info(f"Epoch {epoch} Evaluation Loss: {eval_loss:.6f}")

            if self.early_stopping_epochs is not None:
                if eval_loss < best_eval_loss:
                    best_eval_loss = eval_loss
                    epochs_no_improve = 0
                    if CONFIG.logging.save_model:
                        torch.save(self.model.state_dict(), CONFIG.logging.model_save_path)
                        logger.info(f"Model improved and saved to {CONFIG.logging.model_save_path}")
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.early_stopping_epochs:
                        logger.info("Early stopping triggered.")
                        break

            if self.scheduler is not None:
                self.scheduler.step()

    def evaluate_loss(self) -> float:
        self.model.eval()
        eval_loader = DataLoader(self.eval_data, batch_size=self.batch_size, shuffle=False)
        total_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for data, _ in eval_loader:
                data = data.to(self.device)
                x_recon, (mu, std), z = self.model(data)
                
                recon_loss = F.mse_loss(x_recon, data, reduction="sum")
                kl_loss = -0.5 * torch.sum(1 + 2 * torch.log(std + 1e-8) - mu.pow(2) - std.pow(2))
                loss = recon_loss + kl_loss
                total_loss += loss.item()
                total_samples += data.size(0)
        
        avg_loss = total_loss / total_samples
        self.model.train()
        return avg_loss
