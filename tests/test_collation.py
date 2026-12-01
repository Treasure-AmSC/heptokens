import torch
from sklearn.preprocessing import StandardScaler

from heptokens.data.collation import preprocess_batch


def test_preprocess_batch_with_no_valid_constituents():
    scaler = StandardScaler().fit([[1.0], [3.0]])
    padded = torch.full((2, 3, 1), 5.0)
    mask = torch.zeros((2, 3), dtype=torch.bool)
    batch = {"csts": padded.clone(), "mask": mask, "jets": torch.tensor([[1.0], [3.0]])}

    result = preprocess_batch(batch, cst_fn=scaler, jet_fn=scaler)

    torch.testing.assert_close(result["csts"], padded)
    torch.testing.assert_close(result["jets"], torch.tensor([[-1.0], [1.0]]))
