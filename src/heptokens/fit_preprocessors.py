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

    dm_cfg = cfg.datamodule
    dataset = dm_cfg.get("dataset", {})
    cst_features = dataset.get("set_features", dm_cfg.get("set_features"))
    jet_features = dataset.get("obj_features", dm_cfg.get("obj_features"))
    collection = p.get("collection")
    cst_key, mask_key = "csts", "mask"
    feature_paths = None
    if collection is not None:
        if not isinstance(collection, str) or not collection or collection in (".", ".."):
            raise ValueError("collection must be a nonempty directory name")
        if Path(collection).name != collection:
            raise ValueError("collection must be a single directory name")
        if fit_jets:
            raise ValueError("Set fit_jets=false to fit one collection")
        if not cst_features and dm_cfg.get("feature_paths"):
            feature_paths = list(dm_cfg.feature_paths)
            cst_features = [Path(path).name for path in feature_paths]
            if len(set(cst_features)) != len(cst_features):
                cst_features = feature_paths
        if not cst_features:
            raise ValueError("Collection fitting requires ordered set_features or feature_paths")
        cst_key = dataset.get("output_cst_key", dm_cfg.get("input_key", "csts"))
        mask_key = dataset.get("output_mask_key", dm_cfg.get("mask_key", "mask"))
        output_dir = output_dir / collection

    log.info("Instantiating the data module")
    # A training transform can load the very scaler we are about to fit.
    overrides = {"transforms": None} if collection and "transforms" in dm_cfg else {}
    datamodule = hydra.utils.instantiate(dm_cfg, **overrides)
    datamodule.setup("fit")

    log.info("Collecting training data")
    cst_batches, jet_batches = [], []
    loader = datamodule.preprocessing_dataloader() if collection else datamodule.train_dataloader()
    for batch in islice(loader, cfg.max_batches or None):
        csts = batch[cst_key]
        mask = batch[mask_key].bool()
        cst_batches.append(csts[mask].numpy())
        if fit_jets and "jets" in batch:
            jet_batches.append(batch["jets"].numpy())

    if not any(len(batch) for batch in cst_batches):
        raise ValueError("No valid objects in the training batches used for fitting")
    cst_array = np.concatenate(cst_batches, axis=0)
    if collection and len(cst_features) != cst_array.shape[1]:
        raise ValueError("The number of feature names does not match the number of input columns")
    log.info(f"Collected {len(cst_array)} constituent samples, {cst_array.shape[1]} features")

    saved_files: dict[str, str] = {}

    cst_log_indices = _resolve_indices(cst_log_feature_indices, cst_features, "cst")

    output_dir.mkdir(parents=True, exist_ok=True)
    for mode in cst_modes:
        if mode in ("log_quantile", "log_standard") and not cst_log_indices:
            log.warning(f"Skipping cst mode '{mode}': cst_log_feature_indices not set")
            continue
        transformer = create_preprocessing_transformer(
            mode=mode,
            log_feature_indices=cst_log_indices,
            n_quantiles=n_quantiles,
            log_offset=log_offset,
            n_features=cst_array.shape[1],
        )
        transformer.fit(cst_array)
        path = output_dir / (f"{mode}.joblib" if collection else f"cst_{mode}.joblib")
        joblib.dump(transformer, path)
        if collection:
            metadata = {
                "collection": collection,
                "mode": mode,
                "feature_names": list(cst_features),
                "log_features": (
                    [cst_features[i] for i in cst_log_indices] if mode.startswith("log_") else []
                ),
                "fit_split": "train",
                "n_objects_fit": len(cst_array),
            }
            if feature_paths is not None:
                metadata["feature_paths"] = feature_paths
            path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        saved_files[f"cst_{mode}"] = str(path.resolve())
        log.info(f"Saved {path}")

    if jet_batches:
        jet_array = np.concatenate(jet_batches, axis=0)
        log.info(f"Collected {len(jet_array)} jet samples, {jet_array.shape[1]} features")
        jet_log_indices = _resolve_indices(jet_log_feature_indices, jet_features, "jet")

        for mode in jet_modes:
            if mode in ("log_quantile", "log_standard") and not jet_log_indices:
                log.warning(f"Skipping jet mode '{mode}': jet_log_feature_indices not set")
                continue
            transformer = create_preprocessing_transformer(
                mode=mode,
                log_feature_indices=jet_log_indices,
                n_quantiles=n_quantiles,
                log_offset=log_offset,
                n_features=jet_array.shape[1],
            )
            transformer.fit(jet_array)
            path = output_dir / f"jet_{mode}.joblib"
            joblib.dump(transformer, path)
            saved_files[f"jet_{mode}"] = str(path.resolve())
            log.info(f"Saved {path}")

    _write_config_snippet(output_dir, saved_files)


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
  collection=electrons            Label the output for one collection selected by the datamodule

Outputs (written to output_dir/):
  cst_<mode>.joblib           Fitted constituent scaler
  jet_<mode>.joblib           Fitted jet scaler (if fit_jets=true)
  preprocessor_config.yaml    Config snippet with resolved paths

With collection set, fit on raw, valid objects from the training split. The datamodule
selects the input fields and their order. Files go under output_dir/<collection>/,
with a <mode>.joblib scaler and a <mode>.json record of the fitted columns.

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
