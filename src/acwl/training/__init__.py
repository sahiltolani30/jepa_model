"""M2 training, loss, EMA, diagnostics, sequence dataset, and checkpoint utilities."""

from acwl.training.checkpoint import load_checkpoint, save_checkpoint
from acwl.training.dataset import M2SequenceBatch, ReplaySequenceSampler
from acwl.training.m3_dataset import M3ReplaySampler, M3SequenceBatch
from acwl.training.m3_experiment import M3_ABLATION_CONDITIONS, run_m3_experiment
from acwl.training.m3_trainer import (
    CalibrationResult,
    M3Trainer,
    calibrate_memory_on_val,
    populate_episodic_store,
)
from acwl.training.ema import ema_parameter_distance, sync_target_network, update_ema
from acwl.training.losses import (
    PredictionLossResult,
    RegLossResult,
    WorldModelLossResult,
    compute_horizon_weights,
    compute_world_model_loss,
    masked_huber_prediction_loss,
    vicreg_collapse_regularizer,
)
from acwl.training.metrics import (
    CollapseAlert,
    InvalidBatchError,
    NonFiniteTrainingError,
    check_finite_loss_and_grads,
    compute_latent_diagnostics,
    detect_collapse,
)
from acwl.training.trainer import (
    M2Trainer,
    TrainerConfig,
    WorldModelOutputProtocol,
    WorldModelProtocol,
)

__all__ = [
    "CalibrationResult",
    "CollapseAlert",
    "InvalidBatchError",
    "M2SequenceBatch",
    "M2Trainer",
    "M3_ABLATION_CONDITIONS",
    "M3ReplaySampler",
    "M3SequenceBatch",
    "M3Trainer",
    "NonFiniteTrainingError",
    "PredictionLossResult",
    "RegLossResult",
    "ReplaySequenceSampler",
    "TrainerConfig",
    "WorldModelLossResult",
    "WorldModelOutputProtocol",
    "WorldModelProtocol",
    "calibrate_memory_on_val",
    "check_finite_loss_and_grads",
    "compute_horizon_weights",
    "compute_latent_diagnostics",
    "compute_world_model_loss",
    "detect_collapse",
    "ema_parameter_distance",
    "load_checkpoint",
    "masked_huber_prediction_loss",
    "populate_episodic_store",
    "run_m3_experiment",
    "save_checkpoint",
    "sync_target_network",
    "update_ema",
    "vicreg_collapse_regularizer",
]
