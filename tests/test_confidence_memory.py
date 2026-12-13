import types

import pytest
import torch

from boltz.model.models.boltz2 import Boltz2
from boltz.model.modules.confidence import ConfidenceHeads as ConfidenceHeadsV1
from boltz.model.modules.confidence import ConfidenceModule as ConfidenceModuleV1
from boltz.model.modules.confidencev2 import ConfidenceHeads as ConfidenceHeadsV2
from boltz.model.modules.confidencev2 import ConfidenceModule as ConfidenceModuleV2

LOGIT_KEYS = ("pae_logits", "pde_logits", "plddt_logits", "resolved_logits")
METRIC_KEYS = (
    "pae",
    "pde",
    "plddt",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
    "ptm",
    "iptm",
)


def _make_dummy_feats(n_tokens: int = 4, n_atoms: int = 4) -> dict[str, torch.Tensor]:
    atom_to_token = torch.eye(n_atoms, n_tokens).unsqueeze(0)
    return {
        "mol_type": torch.zeros(1, n_tokens, dtype=torch.long),
        "token_pad_mask": torch.ones(1, n_tokens),
        "atom_pad_mask": torch.ones(1, n_atoms),
        "asym_id": torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        "atom_to_token": atom_to_token,
        "token_to_rep_atom": atom_to_token.transpose(1, 2),
        "frames_idx": torch.tensor([[[0, 1, 2]] * n_tokens], dtype=torch.long),
        "frame_resolved_mask": torch.ones(1, n_tokens),
    }


@pytest.mark.parametrize("use_separate_heads", [False, True])
@pytest.mark.parametrize("token_level_confidence", [True, False])
def test_confidencev2_heads_drop_logits_at_eval_and_match_metrics(
    use_separate_heads: bool, token_level_confidence: bool
) -> None:
    torch.manual_seed(0)
    n_tokens, n_atoms = 4, 4
    heads = ConfidenceHeadsV2(
        token_s=8,
        token_z=6,
        token_level_confidence=token_level_confidence,
        use_separate_heads=use_separate_heads,
    )
    feats = _make_dummy_feats(n_tokens, n_atoms)
    s = torch.randn(1, n_tokens, 8)
    z = torch.randn(1, n_tokens, n_tokens, 6)
    x_pred = torch.randn(1, n_atoms, 3)
    d = torch.cdist(x_pred, x_pred)
    distogram = torch.randn(1, n_tokens, n_tokens, 64)

    heads.eval()
    with torch.no_grad():
        out_eval = heads(s, z, x_pred, d, feats, distogram, multiplicity=1)
        out_explicit = heads(
            s, z, x_pred, d, feats, distogram, multiplicity=1, return_logits=True
        )

    for k in LOGIT_KEYS:
        assert k not in out_eval
        assert k in out_explicit
    for k in METRIC_KEYS:
        assert torch.allclose(out_eval[k], out_explicit[k], atol=1e-6)

    heads.train()
    out_train = heads(s, z, x_pred, d, feats, distogram, multiplicity=1)
    for k in LOGIT_KEYS:
        assert k in out_train


def test_confidencev1_heads_drop_logits_at_eval_and_match_metrics() -> None:
    torch.manual_seed(0)
    n_tokens, n_atoms = 4, 4
    heads = ConfidenceHeadsV1(token_s=8, token_z=6, compute_pae=True)
    feats = _make_dummy_feats(n_tokens, n_atoms)
    s = torch.randn(1, n_tokens, 8)
    z = torch.randn(1, n_tokens, n_tokens, 6)
    x_pred = torch.randn(1, n_atoms, 3)
    d = torch.cdist(x_pred, x_pred)
    distogram = torch.randn(1, n_tokens, n_tokens, 64)

    heads.eval()
    with torch.no_grad():
        out_eval = heads(s, z, x_pred, d, feats, distogram, multiplicity=1)
        out_explicit = heads(
            s, z, x_pred, d, feats, distogram, multiplicity=1, return_logits=True
        )

    for k in LOGIT_KEYS:
        assert k not in out_eval
        assert k in out_explicit
    for k in METRIC_KEYS:
        assert torch.allclose(out_eval[k], out_explicit[k], atol=1e-6)

    heads.train()
    out_train = heads(s, z, x_pred, d, feats, distogram, multiplicity=1)
    for k in LOGIT_KEYS:
        assert k in out_train


def test_confidencev2_sequential_omits_logits_at_eval() -> None:
    module = object.__new__(ConfidenceModuleV2)
    torch.nn.Module.__init__(module)
    seen_return_logits: list[bool] = []
    orig_forward = ConfidenceModuleV2.forward

    def patched_forward(
        self,
        s_inputs,
        s,
        z,
        x_pred,
        feats,
        pred_distogram_logits,
        multiplicity=1,
        run_sequentially=False,
        use_kernels=False,
        return_logits=None,
    ):
        if run_sequentially and multiplicity > 1:
            return orig_forward(
                self,
                s_inputs,
                s,
                z,
                x_pred,
                feats,
                pred_distogram_logits,
                multiplicity=multiplicity,
                run_sequentially=True,
                use_kernels=use_kernels,
                return_logits=return_logits,
            )
        seen_return_logits.append(bool(return_logits))
        out = {
            "pae": torch.ones(1, 4, 4),
            "pde": torch.ones(1, 4, 4),
            "pair_chains_iptm": {0: {0: torch.tensor([0.5])}},
        }
        if return_logits:
            out["pae_logits"] = torch.ones(1, 4, 4, 64)
            out["pde_logits"] = torch.ones(1, 4, 4, 64)
        return out

    module.forward = types.MethodType(patched_forward, module)
    module.eval()
    z = torch.zeros(1, 4, 4, 6)
    x_pred = torch.zeros(3, 4, 3)
    out_eval = module(None, None, z, x_pred, {}, None, multiplicity=3, run_sequentially=True)
    assert seen_return_logits == [False, False, False]
    assert "pae_logits" not in out_eval
    assert "pde_logits" not in out_eval
    assert out_eval["pae"].shape == (3, 4, 4)
    assert out_eval["pair_chains_iptm"][0][0].shape == (3,)


def test_confidencev1_sequential_omits_logits_at_eval() -> None:
    module = object.__new__(ConfidenceModuleV1)
    torch.nn.Module.__init__(module)
    seen_return_logits: list[bool] = []
    orig_forward = ConfidenceModuleV1.forward

    def patched_forward(
        self,
        s_inputs,
        s,
        z,
        x_pred,
        feats,
        pred_distogram_logits,
        multiplicity=1,
        s_diffusion=None,
        run_sequentially=False,
        use_kernels=False,
        return_logits=None,
    ):
        if run_sequentially and multiplicity > 1:
            return orig_forward(
                self,
                s_inputs,
                s,
                z,
                x_pred,
                feats,
                pred_distogram_logits,
                multiplicity=multiplicity,
                s_diffusion=s_diffusion,
                run_sequentially=True,
                use_kernels=use_kernels,
                return_logits=return_logits,
            )
        seen_return_logits.append(bool(return_logits))
        out = {
            "pae": torch.ones(1, 4, 4),
            "pair_chains_iptm": {0: {0: torch.tensor([0.5])}},
        }
        if return_logits:
            out["pae_logits"] = torch.ones(1, 4, 4, 64)
        return out

    module.forward = types.MethodType(patched_forward, module)
    module.eval()
    z = torch.zeros(1, 4, 4, 6)
    x_pred = torch.zeros(3, 4, 3)
    out_eval = module(None, None, z, x_pred, {}, None, multiplicity=3, run_sequentially=True)
    assert seen_return_logits == [False, False, False]
    assert "pae_logits" not in out_eval
    assert out_eval["pae"].shape == (3, 4, 4)


def test_boltz2_forward_disables_grad_in_confidence_when_eval() -> None:
    model = object.__new__(Boltz2)
    torch.nn.Module.__init__(model)
    model.structure_prediction_training = False
    model.bond_type_feature = False
    model.run_trunk_and_structure = False
    model.skip_run_structure = True
    model.confidence_prediction = True
    model.affinity_prediction = False
    model.use_kernels = False
    model.predict_bfactor = False

    n = 3
    model.input_embedder = lambda feats: torch.zeros(1, n, 4, requires_grad=True)
    model.s_init = lambda x: x
    model.z_init_1 = lambda x: x
    model.z_init_2 = lambda x: x
    model.rel_pos = lambda feats: torch.zeros(1, n, n, 4)
    model.token_bonds = lambda x: torch.zeros(1, n, n, 4)
    model.contact_conditioning = lambda feats: torch.zeros(1, n, n, 4)
    model.distogram_module = lambda z: torch.zeros(1, n, n, 1, 64)

    grad_states: list[bool] = []

    def fake_confidence(**kwargs):
        grad_states.append(torch.is_grad_enabled())
        return {"plddt": torch.ones(1, n)}

    model.confidence_module = fake_confidence

    feats = {
        "token_bonds": torch.zeros(1, n, n, 1),
        "token_pad_mask": torch.ones(1, n),
        "coords": torch.zeros(1, n, 3),
    }
    model.eval()
    with torch.enable_grad():
        out = model(feats, diffusion_samples=1)
    assert grad_states == [False]
    assert "plddt" in out
