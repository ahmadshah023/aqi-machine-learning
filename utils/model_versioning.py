"""
Model Versioning and Experiment Tracking
Simple file-based experiment tracking compatible with MLflow concepts
"""

import json
import os
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional, List
import shutil


class ExperimentTracker:
    """
    Simple experiment tracker for model versioning.
    Stores experiment results in JSON files for easy inspection and deployment.
    """
    
    def __init__(self, experiments_dir: str = "experiments"):
        self.experiments_dir = experiments_dir
        os.makedirs(experiments_dir, exist_ok=True)
        self._load_registry()
    
    def _load_registry(self):
        """Load model registry."""
        registry_path = os.path.join(self.experiments_dir, "registry.json")
        if os.path.exists(registry_path):
            with open(registry_path, 'r') as f:
                self.registry = json.load(f)
        else:
            self.registry = {
                "experiments": [],
                "production_models": {},
                "created_at": datetime.now().isoformat()
            }
    
    def _save_registry(self):
        """Save model registry."""
        registry_path = os.path.join(self.experiments_dir, "registry.json")
        self.registry["updated_at"] = datetime.now().isoformat()
        with open(registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2)
    
    def log_experiment(
        self,
        experiment_name: str,
        model_name: str,
        metrics: Dict[str, float],
        params: Dict[str, Any] = None,
        tags: Dict[str, str] = None,
        artifacts: List[str] = None
    ) -> str:
        """
        Log a training experiment.
        
        Args:
            experiment_name: Name of the experiment (e.g., 'aqi_training')
            model_name: Name of the model (e.g., 'random_forest')
            metrics: Training metrics (rmse, mae, r2, etc.)
            params: Model hyperparameters
            tags: Optional tags for filtering
            artifacts: List of artifact file paths
        
        Returns:
            Run ID for this experiment
        """
        run_id = self._generate_run_id(experiment_name, model_name)
        
        run_data = {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "model_name": model_name,
            "metrics": metrics,
            "params": params or {},
            "tags": tags or {},
            "artifacts": artifacts or [],
            "timestamp": datetime.now().isoformat(),
            "status": "completed"
        }
        
        run_dir = os.path.join(self.experiments_dir, experiment_name)
        os.makedirs(run_dir, exist_ok=True)
        
        run_path = os.path.join(run_dir, f"{run_id}.json")
        with open(run_path, 'w') as f:
            json.dump(run_data, f, indent=2)
        
        self.registry["experiments"].append({
            "run_id": run_id,
            "experiment_name": experiment_name,
            "model_name": model_name,
            "timestamp": run_data["timestamp"],
            "primary_metric": metrics.get("rmse") or metrics.get("loss")
        })
        self._save_registry()
        
        return run_id
    
    def _generate_run_id(self, experiment_name: str, model_name: str) -> str:
        """Generate unique run ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        content = f"{experiment_name}_{model_name}_{timestamp}"
        short_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"{model_name}_{timestamp}_{short_hash}"
    
    def get_experiment_runs(self, experiment_name: str) -> List[Dict]:
        """Get all runs for an experiment."""
        run_dir = os.path.join(self.experiments_dir, experiment_name)
        runs = []
        
        if not os.path.exists(run_dir):
            return runs
        
        for filename in os.listdir(run_dir):
            if filename.endswith('.json'):
                with open(os.path.join(run_dir, filename), 'r') as f:
                    runs.append(json.load(f))
        
        runs.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
        return runs
    
    def get_best_run(
        self,
        experiment_name: str,
        metric: str = "rmse",
        minimize: bool = True
    ) -> Optional[Dict]:
        """Get the best run for an experiment based on a metric."""
        runs = self.get_experiment_runs(experiment_name)
        
        if not runs:
            return None
        
        valid_runs = [r for r in runs if metric in r.get('metrics', {})]
        
        if not valid_runs:
            return None
        
        if minimize:
            return min(valid_runs, key=lambda x: x['metrics'][metric])
        else:
            return max(valid_runs, key=lambda x: x['metrics'][metric])
    
    def promote_to_production(
        self,
        run_id: str,
        experiment_name: str,
        model_name: str,
        model_path: str
    ) -> bool:
        """Promote a model run to production."""
        run_path = os.path.join(self.experiments_dir, experiment_name, f"{run_id}.json")
        
        if not os.path.exists(run_path):
            return False
        
        with open(run_path, 'r') as f:
            run_data = json.load(f)
        
        prod_dir = os.path.join(self.experiments_dir, "production")
        os.makedirs(prod_dir, exist_ok=True)
        
        if os.path.exists(model_path):
            prod_model_path = os.path.join(prod_dir, f"{model_name}_model.joblib")
            shutil.copy2(model_path, prod_model_path)
        
        self.registry["production_models"][model_name] = {
            "run_id": run_id,
            "promoted_at": datetime.now().isoformat(),
            "metrics": run_data.get("metrics", {}),
            "model_path": model_path
        }
        self._save_registry()
        
        return True
    
    def get_production_models(self) -> Dict:
        """Get all production models."""
        return self.registry.get("production_models", {})
    
    def compare_runs(
        self,
        run_ids: List[str],
        experiment_name: str
    ) -> Dict:
        """Compare multiple runs."""
        runs = []
        for run_id in run_ids:
            run_path = os.path.join(self.experiments_dir, experiment_name, f"{run_id}.json")
            if os.path.exists(run_path):
                with open(run_path, 'r') as f:
                    runs.append(json.load(f))
        
        if not runs:
            return {"error": "No runs found"}
        
        comparison = {
            "runs": len(runs),
            "metrics_comparison": {}
        }
        
        all_metrics = set()
        for run in runs:
            all_metrics.update(run.get("metrics", {}).keys())
        
        for metric in all_metrics:
            values = []
            for run in runs:
                val = run.get("metrics", {}).get(metric)
                if val is not None:
                    values.append({
                        "run_id": run["run_id"],
                        "value": val
                    })
            comparison["metrics_comparison"][metric] = values
        
        return comparison
    
    def export_to_mlflow_format(self, experiment_name: str, output_dir: str = "mlruns"):
        """
        Export experiments to MLflow-compatible format.
        This allows easy migration to MLflow if needed.
        """
        runs = self.get_experiment_runs(experiment_name)
        
        exp_dir = os.path.join(output_dir, "0")
        os.makedirs(exp_dir, exist_ok=True)
        
        meta = {
            "artifact_location": f"file://{os.path.abspath(exp_dir)}",
            "experiment_id": "0",
            "lifecycle_stage": "active",
            "name": experiment_name
        }
        
        with open(os.path.join(exp_dir, "meta.yaml"), 'w') as f:
            for key, value in meta.items():
                f.write(f"{key}: {value}\n")
        
        for run in runs:
            run_dir = os.path.join(exp_dir, run["run_id"])
            os.makedirs(run_dir, exist_ok=True)
            
            metrics_dir = os.path.join(run_dir, "metrics")
            os.makedirs(metrics_dir, exist_ok=True)
            
            for metric_name, value in run.get("metrics", {}).items():
                with open(os.path.join(metrics_dir, metric_name), 'w') as f:
                    f.write(f"{value}")
            
            params_dir = os.path.join(run_dir, "params")
            os.makedirs(params_dir, exist_ok=True)
            
            for param_name, value in run.get("params", {}).items():
                with open(os.path.join(params_dir, param_name), 'w') as f:
                    f.write(f"{value}")
        
        return output_dir


def log_training_run(
    model_name: str,
    metrics: Dict[str, float],
    params: Dict[str, Any] = None,
    experiment_name: str = "aqi_training"
) -> str:
    """
    Convenience function to log a training run.
    
    Example:
        run_id = log_training_run(
            model_name="random_forest",
            metrics={"rmse": 0.39, "mae": 0.25, "r2": 0.92},
            params={"n_estimators": 100, "max_depth": 10}
        )
    """
    tracker = ExperimentTracker()
    return tracker.log_experiment(
        experiment_name=experiment_name,
        model_name=model_name,
        metrics=metrics,
        params=params
    )


def get_best_model(
    experiment_name: str = "aqi_training",
    metric: str = "rmse"
) -> Optional[Dict]:
    """Get the best model from experiments."""
    tracker = ExperimentTracker()
    return tracker.get_best_run(experiment_name, metric)
