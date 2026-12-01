"""CLI entry point for fitting preprocessing scalers — usable as `heptokens-fit-preprocessors`."""

import json
import logging
from itertools import islice
from pathlib import Path

import hydra
import joblib
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict

from heptokens.cli_utils import with_help
from heptokens.data.transforms import create_preprocessing_transformer

log = logging.getLogger(__name__)


def _resolve_indices(indices, feature_names: list[str] | None, label: str) -> list[int] | None:
    if not indices:
        return None
    resolved = []
    for idx in indices:
        if isinstance(idx, str):
            if feature_names is None:
                raise ValueError(
                    f"{label}: got feature name '{idx}' but datamodule has no "
                    "set_features/obj_features to resolve it"
                )
            resolved.append(list(feature_names).index(idx))
        else:
            resolved.append(int(idx))
    return resolved


def fit_preprocessors(cfg: DictConfig, preprocessing: DictConfig) -> None:
    output_dir = Path(cfg.output_dir)

    p = preprocessing
    cst_modes = OmegaConf.select(p, "cst_modes", default=["quantile", "standard"])
    jet_modes = OmegaConf.select(p, "jet_modes", default=["quantile", "standard"])
    fit_jets = OmegaConf.select(p, "fit_jets", default=False)
    n_quantiles = OmegaConf.select(p, "n_quantiles", default=500)
    log_offset = OmegaConf.select(p, "log_offset", default=1.0)
    cst_log_feature_indices = OmegaConf.select(p, "cst_log_feature_indices", default=None)
    jet_log_feature_indices = OmegaConf.select(p, "jet_log_feature_indices", default=None)

    collection = OmegaConf.select(p, "collection", default=None)
    if collection is not None:
        if Path(collection).name != collection or collection in ("", ".", ".."):
            raise ValueError(f"collection must be a single directory name, got {collection!r}")
        output_dir = output_dir / collection

    log.info("Instantiating the data module")
    # Fit on raw inputs: the training transforms may load the very scalers being fitted.
    datamodule = hydra.utils.instantiate(cfg.datamodule, transforms=None)
    datamodule.setup("fit")
    layout = datamodule.batch_layout()

    log.info("Collecting training data")
    cst_batches, jet_batches = [], []
    for batch in islice(datamodule.preprocessing_dataloader(), cfg.max_batches or None):
        mask = batch[layout.mask_key].bool()
        cst_batches.append(batch[layout.cst_key][mask].numpy())
        if fit_jets and layout.obj_key in batch:
            jet_batches.append(batch[layout.obj_key].numpy())

    if not any(len(batch) for batch in cst_batches):
        raise ValueError("No valid objects in the training batches used for fitting")

    output_dir.mkdir(parents=True, exist_ok=True)
    fit = dict(
        output_dir=output_dir,
        collection=collection,
        n_quantiles=n_quantiles,
        log_offset=log_offset,
    )
    saved_files = _fit_and_save(
        "cst",
        np.concatenate(cst_batches),
        modes=cst_modes,
        log_feature_indices=cst_log_feature_indices,
        feature_names=layout.cst_features,
        **fit,
    )
    if jet_batches:
        saved_files |= _fit_and_save(
            "jet",
            np.concatenate(jet_batches),
            modes=jet_modes,
            log_feature_indices=jet_log_feature_indices,
            feature_names=layout.obj_features,
            **fit,
        )

    _write_config_snippet(output_dir, saved_files)


def _fit_and_save(
    prefix: str,
    array: np.ndarray,
    modes: list[str],
    log_feature_indices: list | None,
    feature_names: list[str] | None,
    *,
    output_dir: Path,
    collection: str | None,
    n_quantiles: int,
    log_offset: float,
) -> dict[str, str]:
    """Fit one scaler per mode on ``array`` and save it with a JSON record of its columns.

    Returns ``{"<prefix>_<mode>": resolved path}`` for each saved scaler.
    """
    log.info(f"Collected {len(array)} {prefix} samples, {array.shape[1]} features")
    if feature_names is not None and len(feature_names) != array.shape[1]:
        raise ValueError(
            f"{prefix}: {len(feature_names)} feature names for {array.shape[1]} input columns"
        )
    log_indices = _resolve_indices(log_feature_indices, feature_names, prefix)

    saved: dict[str, str] = {}
    for mode in modes:
        is_log = mode.startswith("log_")
        if is_log and not log_indices:
            log.warning(f"Skipping {prefix} mode '{mode}': {prefix}_log_feature_indices not set")
            continue
        transformer = create_preprocessing_transformer(
            mode=mode,
            log_feature_indices=log_indices,
            n_quantiles=n_quantiles,
            log_offset=log_offset,
            n_features=array.shape[1],
        )
        transformer.fit(array)
        path = output_dir / f"{prefix}_{mode}.joblib"
        joblib.dump(transformer, path)
        metadata = {
            "collection": collection,
            "mode": mode,
            "feature_names": feature_names,
            "log_feature_indices": log_indices if is_log else [],
            "fit_split": "train",
            "n_fit": len(array),
        }
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        saved[f"{prefix}_{mode}"] = str(path.resolve())
        log.info(f"Saved {path}")
    return saved


def _write_config_snippet(output_dir: Path, saved_files: dict[str, str]) -> None:
    lines = [
        "# Copy the paths below into your datamodule config.",
        "# Load with: joblib.load('<path>') and pass as cst_fn / jet_fn to preprocess_batch.",
        "#",
    ]
    for key, path in saved_files.items():
        lines.append(f"# {key}: {path}")

    snippet_path = output_dir / "preprocessor_config.yaml"
    snippet_path.write_text("\n".join(lines) + "\n")
    log.info(f"Saved config snippet to {snippet_path}")


_HELP = """\
heptokens-fit-preprocessors  — fit and save preprocessing scalers from training data

Usage:
  heptokens-fit-preprocessors datamodule=<NAME> [overrides...]

Required:
  datamodule=<NAME>           Hydra config group for the data module

Common overrides:
  output_dir=resources        Directory to write .joblib scaler files (default: resources)
  max_batches=<N>             Limit the number of batches used for fitting (default: all)

Preprocessing options (set inside your datamodule config under a 'preprocessing:' block,
or override on the CLI with datamodule.preprocessing.<key>=<value>):
  cst_modes=[quantile,standard]   Scaler modes for constituents
  jet_modes=[quantile,standard]   Scaler modes for jets
  fit_jets=false                  Whether to also fit jet-level scalers
  n_quantiles=500                 Number of quantiles for QuantileTransformer
  log_offset=1.0                  Offset applied before log transform
  cst_log_feature_indices=[]      Constituent feature indices to log-transform
  jet_log_feature_indices=[]      Jet feature indices to log-transform
  collection=electrons            Write outputs to output_dir/<collection>/ (default: unset)

Scalers are fitted on raw (untransformed), valid objects from the whole training split,
including its last partial batch. The datamodule reports which batch keys and feature
names to use (BaseMapModule.batch_layout).

Outputs (written to output_dir/, or output_dir/<collection>/):
  cst_<mode>.joblib           Fitted constituent scaler
  cst_<mode>.json             Record of the fitted columns, log features and sample count
  jet_<mode>.joblib/.json     Fitted jet scaler and record (if fit_jets=true)
  preprocessor_config.yaml    Config snippet with resolved paths

Hydra options:
  --cfg job                   Print the composed config without running
  --info                      Print Hydra search-path and config sources
  --hydra-help                Hydra's own help
"""


@with_help(_HELP)
@hydra.main(
    version_base=None,
    config_path="pkg://heptokens.conf",
    config_name="fit_preprocessors.yaml",
)
def main(cfg: DictConfig) -> None:
    with open_dict(cfg):
        preprocessing = cfg.datamodule.pop("preprocessing", OmegaConf.create({}))
    fit_preprocessors(cfg, preprocessing)


if __name__ == "__main__":
    main()
