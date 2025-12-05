import argparse
import logging
import time
import os

import torch

# Import our custom modules from the project
from config import get_config, CONFIG
from dataset_loader import DatasetLoader
from model import VAEModel
from trainer import Trainer
from evaluation import Evaluation

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run higher-order variational inference experiments.")
    parser.add_argument("--task", type=str, default="anomaly_detection",
                        choices=["anomaly_detection", "forecasting", "constrained_clustering"],
                        help="Experiment task type: anomaly_detection, forecasting, or constrained_clustering. Default: anomaly_detection")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset name to use. If not specified, the first dataset from configuration is chosen.")
    parser.add_argument("--run_all_k", action="store_true",
                        help="If set, iterate over all k_order values from the config.model.k_order list. Otherwise, use the first value.")
    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_arguments()
    task_type: str = args.task.lower()
    logger.info(f"Selected experiment task: {task_type}")

    config = get_config()

    dataset_loader = DatasetLoader(config)
    data_splits = dataset_loader.load_data()
    task_data = data_splits.get(task_type)
    if task_data is None or len(task_data) == 0:
        logger.error(f"No datasets found for task: {task_type}")
        return

    if args.dataset is not None:
        if args.dataset in task_data:
            selected_dataset_name = args.dataset
        else:
            logger.warning(f"Dataset '{args.dataset}' not found for task '{task_type}'. Using default dataset.")
            selected_dataset_name = list(task_data.keys())[0]
    else:
        selected_dataset_name = list(task_data.keys())[0]

    logger.info(f"Selected dataset: {selected_dataset_name} for task: {task_type}")
    train_dataset, test_dataset = task_data[selected_dataset_name]

    sample, _ = train_dataset[0]
    if isinstance(sample, torch.Tensor):
        if sample.ndim == 2:
            input_dim = sample.size(1)
        else:
            input_dim = sample.numel()
    else:
        logger.error("Dataset sample is not a torch.Tensor. Exiting.")
        return

    if args.run_all_k:
        k_order_list = config.model.k_order  # from config.yaml, e.g., [1, 3, 5, 10]
    else:
        k_order_list = [config.model.k_order[0]]

    results_over_k = {}  # dictionary mapping k_order to evaluation metrics.
    for k_order_val in k_order_list:
        logger.info(f"Starting experiment with k_order = {k_order_val
        model_params = {"input_dim": input_dim, "task": task_type}
        model = VAEModel(model_params)
        model.k_order_val = k_order_val

        if task_type in ["anomaly_detection", "forecasting"]:
            trainer_config = config.training.anomaly_detection
        elif task_type == "constrained_clustering":
            trainer_config = config.training.constrained_clustering
        else:
            trainer_config = config.training.anomaly_detection

        trainer = Trainer(model, train_dataset, test_dataset, config)
        start_train_time = time.time()
        logger.info("Training started...")
        trainer.train()
        elapsed_train_time = time.time() - start_train_time
        logger.info(f"Training completed in {elapsed_train_time:.2f} seconds for k_order = {k_order_val}")

        evaluation = Evaluation(model, test_dataset, experiment_type=task_type)
        eval_metrics = evaluation.evaluate()
        logger.info(f"Evaluation metrics for k_order = {k_order_val}: {eval_metrics}")

        results_over_k[k_order_val] = eval_metrics

    print("\nExperiment Summary:")
    for k_val, metrics in results_over_k.items():
        print(f"k_order = {k_val}:")
        for metric_name, value in metrics.items():
            print(f"    {metric_name}: {value:.4f}")
    print("Experiment completed.")


if __name__ == "__main__":
    main()
