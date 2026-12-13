import types

import pytest
import torch

from boltz.model.models.boltz1 import Boltz1
from boltz.model.modules.diffusion import AtomDiffusion as AtomDiffusionV1
from boltz.model.modules.diffusionv2 import AtomDiffusion as AtomDiffusionV2


def _make_v2_sampler(recorded_chunks: list[int]) -> AtomDiffusionV2:
    sampler = object.__new__(AtomDiffusionV2)
    torch.nn.Module.__init__(sampler)
    sampler.sigma_min = 0.0004
    sampler.sigma_max = 160.0
    sampler.sigma_data = 16.0
    sampler.rho = 7
    sampler.num_sampling_steps = 2
    sampler.gamma_0 = 0.0
    sampler.gamma_min = 1.0
    sampler.noise_scale = 1.0
    sampler.step_scale = 1.0
    sampler.step_scale_random = None
    sampler.alignment_reverse_diff = False
    sampler.score_model = torch.nn.Linear(1, 1)

    def fake_forward(self, noised_atom_coords, sigma, network_condition_kwargs):
        recorded_chunks.append(network_condition_kwargs["multiplicity"])
        assert noised_atom_coords.shape[0] == network_condition_kwargs["multiplicity"]
        return noised_atom_coords.clone()

    sampler.preconditioned_network_forward = types.MethodType(fake_forward, sampler)
    return sampler


def _make_v1_sampler(recorded_chunks: list[int]) -> AtomDiffusionV1:
    sampler = object.__new__(AtomDiffusionV1)
    torch.nn.Module.__init__(sampler)
    sampler.sigma_min = 0.0004
    sampler.sigma_max = 160.0
    sampler.sigma_data = 16.0
    sampler.rho = 7
    sampler.num_sampling_steps = 2
    sampler.gamma_0 = 0.0
    sampler.gamma_min = 1.0
    sampler.noise_scale = 1.0
    sampler.step_scale = 1.0
    sampler.alignment_reverse_diff = False
    sampler.use_inference_model_cache = False
    sampler.accumulate_token_repr = False
    sampler.token_s = 4
    sampler.score_model = torch.nn.Linear(1, 1)

    def fake_forward(
        self, noised_atom_coords, sigma, network_condition_kwargs, training=True
    ):
        m = network_condition_kwargs["multiplicity"]
        recorded_chunks.append(m)
        assert noised_atom_coords.shape[0] == m
        token_a = torch.zeros(m, 3, 2 * self.token_s)
        return noised_atom_coords.clone(), token_a

    sampler.preconditioned_network_forward = types.MethodType(fake_forward, sampler)
    return sampler


@pytest.mark.parametrize(
    ("multiplicity", "max_parallel_samples", "expected_chunks"),
    [
        (5, 1, [1, 1, 1, 1, 1]),
        (5, 2, [2, 2, 1]),
        (5, 3, [3, 2]),
        (10, 2, [2, 2, 2, 2, 2]),
        (10, 3, [3, 3, 3, 1]),
        (10, 5, [5, 5]),
        (4, 10, [4]),
        (4, None, [4]),
    ],
)
def test_diffusionv2_sample_respects_max_parallel_samples(
    multiplicity: int, max_parallel_samples: int | None, expected_chunks: list[int]
) -> None:
    recorded: list[int] = []
    sampler = _make_v2_sampler(recorded)
    atom_mask = torch.ones(1, 4)
    steering_args = {
        "fk_steering": False,
        "physical_guidance_update": False,
        "contact_guidance_update": False,
    }
    out = sampler.sample(
        atom_mask=atom_mask,
        num_sampling_steps=2,
        multiplicity=multiplicity,
        max_parallel_samples=max_parallel_samples,
        steering_args=steering_args,
    )
    assert out["sample_atom_coords"].shape == (multiplicity, 4, 3)
    assert recorded == expected_chunks * 2


@pytest.mark.parametrize(
    ("multiplicity", "max_parallel_samples", "expected_chunks"),
    [
        (5, 1, [1, 1, 1, 1, 1]),
        (10, 3, [3, 3, 3, 1]),
        (10, 5, [5, 5]),
        (4, None, [4]),
    ],
)
def test_diffusionv1_sample_respects_max_parallel_samples(
    multiplicity: int, max_parallel_samples: int | None, expected_chunks: list[int]
) -> None:
    recorded: list[int] = []
    sampler = _make_v1_sampler(recorded)
    atom_mask = torch.ones(1, 4)
    feats = {"token_index": torch.arange(3).unsqueeze(0)}
    out = sampler.sample(
        atom_mask=atom_mask,
        num_sampling_steps=2,
        multiplicity=multiplicity,
        max_parallel_samples=max_parallel_samples,
        steering_args=None,
        feats=feats,
    )
    assert out["sample_atom_coords"].shape == (multiplicity, 4, 3)
    assert recorded == expected_chunks * 2


def test_boltz1_predict_step_forwards_max_parallel_samples() -> None:
    model = object.__new__(Boltz1)
    torch.nn.Module.__init__(model)
    model.predict_args = {
        "recycling_steps": 1,
        "sampling_steps": 2,
        "diffusion_samples": 10,
        "max_parallel_samples": 2,
        "write_confidence_summary": False,
        "write_full_pae": False,
        "write_full_pde": False,
    }
    captured: dict = {}

    def fake_forward(self, batch, **kwargs):
        captured.update(kwargs)
        return {
            "sample_atom_coords": torch.zeros(10, 4, 3),
            "s": torch.zeros(1, 3, 8),
            "z": torch.zeros(1, 3, 3, 4),
        }

    model.forward = types.MethodType(fake_forward, model)
    batch = {"atom_pad_mask": torch.ones(1, 4)}
    pred = model.predict_step(batch, 0)
    assert pred["exception"] is False
    assert captured["max_parallel_samples"] == 2
    assert captured["diffusion_samples"] == 10
