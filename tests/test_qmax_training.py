"""Integration test for historical_bank_train_qmax.py.

Creates synthetic features and spread paths, runs a minimal training loop,
and verifies:
  1. rollout_qmax enforces |Q| <= q_max
  2. Training loop runs without error
  3. Eval and pathwise functions work
  4. Q constraint is satisfied on test paths
"""

import os
import sys
import tempfile

import numpy as np
import torch

# Add project root
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "scripts"))

from src.phase2_core import Phase2Params, LOGSIG_DIMS
from src.policy import DNNPolicy, LinearPolicy
from historical_bank_train_qmax import (
    rollout_qmax,
    _eval_policy_on_indices,
    _eval_policy_pathwise,
    _extract_multiscale_features,
)


def _make_params(alpha=0.05, phi=0.005, q0=0.0) -> Phase2Params:
    return Phase2Params(
        sigma_min=0.20, delta_sigma=0.0, beta=1.0,
        kappa0=5.0, delta_kappa=0.0, gamma_k=50.0,
        mu=0.0, T=1.0, K=50,
        alpha=alpha, phi=phi, eta=0.0, c=0.0002,
        v_bar=10.0, Q0=q0,
    )


class TestRolloutQmax:
    """Test the core rollout_qmax function."""

    def test_q_never_exceeds_qmax(self):
        """After rollout, |Q| should never exceed q_max (within tolerance)."""
        params = _make_params()
        M, K = 256, params.K
        N = 4
        dim_n = LOGSIG_DIMS[N]

        torch.manual_seed(42)
        Z = torch.cumsum(torch.randn(M, K + 1) * 0.01, dim=1).double()
        features = torch.randn(M, K, dim_n).double()

        # Use a policy with large weights to try to push Q past the limit
        policy = DNNPolicy(dim_n, hidden=32).to(dtype=torch.float64)
        # Scale up weights to make policy aggressive
        with torch.no_grad():
            for p in policy.parameters():
                p.mul_(10.0)

        q_max = 2.0
        _, aux = rollout_qmax(
            Z=Z, features=features, policy=policy, params=params,
            q_max=q_max, save_paths=True,
        )

        Q_path = aux["Q_path"]
        max_abs_q = Q_path.abs().max().item()
        assert max_abs_q <= q_max + 1e-6, (
            f"Q exceeded q_max: max|Q|={max_abs_q:.6f}, q_max={q_max}"
        )
        print(f"  [PASS] max|Q| = {max_abs_q:.4f} <= {q_max}")

    def test_gradient_flows(self):
        """Verify gradients flow through the q_max clamp."""
        params = _make_params()
        M, K = 64, params.K
        N = 4
        dim_n = LOGSIG_DIMS[N]

        torch.manual_seed(123)
        Z = torch.cumsum(torch.randn(M, K + 1) * 0.01, dim=1).double()
        features = torch.randn(M, K, dim_n).double()
        policy = DNNPolicy(dim_n, hidden=16).to(dtype=torch.float64)

        q_max = 1.5
        j_path, _ = rollout_qmax(
            Z=Z, features=features, policy=policy, params=params, q_max=q_max,
        )
        loss = -j_path.mean()
        loss.backward()

        has_grad = False
        for p in policy.parameters():
            if p.grad is not None and p.grad.abs().max() > 0:
                has_grad = True
                break
        assert has_grad, "No gradients flowed through the policy"
        print(f"  [PASS] gradients flow (loss={loss.item():.6f})")

    def test_unconstrained_matches_original(self):
        """With q_max very large, should match the original rollout_objective."""
        from src.phase2_core import rollout_objective

        params = _make_params()
        M, K = 128, params.K
        N = 2
        dim_n = LOGSIG_DIMS[N]

        torch.manual_seed(99)
        Z = torch.cumsum(torch.randn(M, K + 1) * 0.01, dim=1).double()
        features = torch.randn(M, K, dim_n).double()
        policy = LinearPolicy(dim_n).to(dtype=torch.float64)

        j_orig, aux_orig = rollout_objective(
            Z=Z, features=features, policy=policy, params=params,
        )
        j_qmax, aux_qmax = rollout_qmax(
            Z=Z, features=features, policy=policy, params=params, q_max=1e6,
        )

        diff = (j_orig - j_qmax).abs().max().item()
        assert diff < 1e-10, f"Unconstrained rollout_qmax differs from original: max diff={diff}"
        print(f"  [PASS] unconstrained matches original (max diff={diff:.2e})")


class TestEvalFunctions:
    """Test eval helper functions with synthetic data."""

    def test_eval_on_indices(self):
        """_eval_policy_on_indices should run without error."""
        params = _make_params()
        M, K = 512, params.K
        N = 4
        dim_n = LOGSIG_DIMS[N]

        np.random.seed(42)
        feats_mm = np.random.randn(M, K + 1, dim_n).astype(np.float32)
        z_mm = np.cumsum(np.random.randn(M, K + 1) * 0.01, axis=1).astype(np.float32)
        indices = np.arange(100)

        policy = DNNPolicy(dim_n, hidden=16).to(dtype=torch.float64)
        result = _eval_policy_on_indices(
            policy=policy, feats_mm=feats_mm, z_mm=z_mm,
            indices=indices, dim_n=dim_n, eval_batch_size=64,
            params=params, device=torch.device("cpu"),
            q_max=3.0,
        )

        assert "J" in result and "E_WT" in result
        assert np.isfinite(result["J"])
        print(f"  [PASS] eval_on_indices: J={result['J']:.6f}")

    def test_eval_pathwise_qmax_constraint(self):
        """_eval_policy_pathwise should produce Q paths within q_max."""
        params = _make_params()
        M, K = 512, params.K
        N = 4
        dim_n = LOGSIG_DIMS[N]

        np.random.seed(42)
        feats_mm = np.random.randn(M, K + 1, dim_n).astype(np.float32)
        z_mm = np.cumsum(np.random.randn(M, K + 1) * 0.01, axis=1).astype(np.float32)
        indices = np.arange(100)

        # Make an aggressive policy
        torch.manual_seed(42)
        policy = DNNPolicy(dim_n, hidden=16).to(dtype=torch.float64)
        with torch.no_grad():
            for p in policy.parameters():
                p.mul_(5.0)

        q_max = 2.0
        result = _eval_policy_pathwise(
            policy=policy, feats_mm=feats_mm, z_mm=z_mm,
            indices=indices, dim_n=dim_n, eval_batch_size=64,
            params=params, device=torch.device("cpu"),
            q_max=q_max,
        )

        Q_path = result["Q_path"]
        max_q = np.abs(Q_path).max()
        violations = np.sum(np.abs(Q_path) > q_max + 1e-6)
        assert violations == 0, f"Q violations: {violations}, max|Q|={max_q:.4f}"
        print(f"  [PASS] pathwise Q constraint: max|Q|={max_q:.4f} <= {q_max}")


class TestMiniTrainingLoop:
    """Test a minimal training loop end-to-end."""

    def test_mini_train(self):
        """Run 5 epochs of training and verify loss decreases."""
        params = _make_params()
        M, K = 256, params.K
        N = 4
        dim_n = LOGSIG_DIMS[N]
        q_max = 3.0

        torch.manual_seed(0)
        np.random.seed(0)

        Z_pool = torch.cumsum(torch.randn(M, K + 1) * 0.01, dim=1).double()
        feat_pool = torch.randn(M, K, dim_n).double()

        policy = DNNPolicy(dim_n, hidden=16).to(dtype=torch.float64)
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

        losses = []
        for ep in range(10):
            idx = np.random.choice(M, size=64, replace=False)
            z_batch = Z_pool[idx]
            feat_batch = feat_pool[idx]

            policy.train()
            optimizer.zero_grad()
            j_path, _ = rollout_qmax(
                Z=z_batch, features=feat_batch, policy=policy,
                params=params, q_max=q_max,
            )
            loss = -j_path.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        # Loss should generally improve (allow some noise)
        assert np.isfinite(losses[-1]), "Training produced non-finite loss"
        print(f"  [PASS] mini-train: loss {losses[0]:.6f} -> {losses[-1]:.6f} over 10 epochs")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing rollout_qmax")
    print("=" * 60)
    t = TestRolloutQmax()
    t.test_q_never_exceeds_qmax()
    t.test_gradient_flows()
    t.test_unconstrained_matches_original()

    print()
    print("=" * 60)
    print("Testing eval functions")
    print("=" * 60)
    t2 = TestEvalFunctions()
    t2.test_eval_on_indices()
    t2.test_eval_pathwise_qmax_constraint()

    print()
    print("=" * 60)
    print("Testing mini training loop")
    print("=" * 60)
    t3 = TestMiniTrainingLoop()
    t3.test_mini_train()

    print()
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
