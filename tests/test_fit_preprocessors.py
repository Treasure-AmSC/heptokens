import json

import h5py
import joblib
import numpy as np
import pytest
from omegaconf import OmegaConf

from heptokens.fit_preprocessors import fit_preprocessors


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "events.h5"
    with h5py.File(path, "w") as f:
        event = np.arange(6)
        f["events/id"] = event
        for collection, offset in [("electrons", 0), ("muons", 100)]:
            f[f"{collection}/eta"] = np.column_stack([event + offset, event + 999])
            f[f"{collection}/pt"] = np.column_stack([10 * (event + 1), event + 999])
            f[f"{collection}/valid"] = np.tile([1, 0], (len(event), 1))
    return OmegaConf.create(
        {
            "output_dir": str(tmp_path / "fits"),
            "max_batches": None,
            "datamodule": {
                "_target_": "heptokens.data.structured_array.StructuredArrayModule",
                "batch_size": 2,
                "num_workers": 0,
                "pin_memory": False,
                "train_frac": 0.5,
                "dataset": {
                    "_target_": "heptokens.data.structured_array.StructuredArrayHDF5Dataset",
                    "_partial_": True,
                    "file_path": str(path),
                    "obj_group": "events",
                    "obj_features": ["id"],
                    "set_group": "electrons",
                    "set_features": ["eta", "pt"],
                },
            },
        }
    )


@pytest.mark.parametrize("streaming", [False, True])
def test_fit_collection(config, tmp_path, streaming):
    dm = config.datamodule
    if streaming:
        dm._target_ = "heptokens.data.structured_array.StructuredArrayIterableModule"
        dm.dataset._target_ = "heptokens.data.structured_array.StructuredArrayIterableDataset"
    dm.dataset.output_cst_key = "objects"
    dm.dataset.output_mask_key = "valid"
    # Training can refer to a fitted scaler that does not exist yet.
    dm.transforms = {"scale": {"_target_": "joblib.load", "filename": str(tmp_path / "absent")}}
    opts = OmegaConf.create({"cst_modes": ["log_standard"], "cst_log_feature_indices": ["pt"]})
    for collection in ("electrons", "muons"):
        dm.dataset.set_group = opts.collection = collection
        fit_preprocessors(config, opts)

    train = np.random.default_rng(42).permutation(6)[:3]
    for collection, offset in [("electrons", 0), ("muons", 100)]:
        out = tmp_path / "fits" / collection
        metadata = json.loads((out / "log_standard.json").read_text())
        assert metadata == {
            "collection": collection,
            "mode": "log_standard",
            "feature_names": ["eta", "pt"],
            "log_features": ["pt"],
            "fit_split": "train",
            "n_objects_fit": 3,
        }
        scaler = joblib.load(out / "log_standard.joblib")
        expected = np.column_stack([train + offset, np.log1p(10 * (train + 1))])
        np.testing.assert_allclose(scaler.final_transformer.mean_, expected.mean(axis=0))


def test_default_outputs(config, tmp_path):
    fit_preprocessors(config, OmegaConf.create({"cst_modes": ["standard"]}))
    assert {p.name for p in (tmp_path / "fits").iterdir()} == {
        "cst_standard.joblib",
        "preprocessor_config.yaml",
    }


def test_no_valid_training_objects(config):
    with h5py.File(config.datamodule.dataset.file_path, "r+") as f:
        f["electrons/valid"][:] = 0
    with pytest.raises(ValueError, match="No valid objects"):
        fit_preprocessors(config, OmegaConf.create({"collection": "electrons"}))
