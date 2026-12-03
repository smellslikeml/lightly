from __future__ import annotations

import pytest
import torch
from pytest_mock import MockerFixture
from torch import Tensor, nn
from torch import distributed as dist
from torch.distributed import nn as dist_nn

from lightly.loss import LeJEPALoss, LocaLeJEPALoss, SIGReg, localejepa_loss
from lightly.loss.lejepa_loss import lejepa_invariance_loss


class SizeSpy(nn.Module):
    """Records the sample count of every regularizer call so the realized
    partition can be asserted, not just the returned scalar. Returns a tensor
    whose value equals the cluster size, which keeps the weight-reduction
    arithmetic observable.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sizes: list[int] = []

    def _spectrum_loss(self, proj: Tensor, **kwargs: object) -> Tensor:
        self.sizes.append(int(proj.shape[1]))
        return torch.tensor(float(proj.shape[1]))


class TestTorchKmeansLabels:
    @pytest.mark.parametrize("shape", [(16,), (4, 16, 8), (2, 3, 4, 5)])
    def test_rejects_anything_but_a_2d_point_cloud(
        self, shape: tuple[int, ...]
    ) -> None:
        with pytest.raises(ValueError, match=r"2D point cloud \(N, D\)"):
            localejepa_loss._validate_kmeans_input(torch.randn(*shape), 4)

    def test_rejects_an_empty_cloud(self) -> None:
        with pytest.raises(ValueError, match="at least one point"):
            localejepa_loss._validate_kmeans_input(torch.randn(0, 8), 4)

    def test_k_is_clipped_to_the_sample_count(self) -> None:
        _, _, k = localejepa_loss._validate_kmeans_input(torch.randn(3, 8), 10)
        assert k == 3

    def test_k_is_clipped_up_to_at_least_one(self) -> None:
        for requested in (0, -5):
            _, _, k = localejepa_loss._validate_kmeans_input(
                torch.randn(16, 8), requested
            )
            assert k == 1

    def test_validation_returns_the_observed_shape(self) -> None:
        n, d, k = localejepa_loss._validate_kmeans_input(torch.randn(32, 7), 4)
        assert (n, d, k) == (32, 7, 4)

    def test_labels_are_in_range_and_cover_every_point(self) -> None:
        x = torch.randn(64, 16)
        labels = localejepa_loss._torch_kmeans_labels(x, num_clusters=4)
        assert labels.shape == (64,)
        assert labels.dtype == torch.long
        assert int(labels.min()) >= 0 and int(labels.max()) < 4

    def test_labels_partition_the_batch(self) -> None:
        labels = localejepa_loss._torch_kmeans_labels(
            torch.randn(64, 16), num_clusters=4
        )
        assert int(torch.bincount(labels, minlength=4).sum()) == 64

    def test_more_clusters_requested_than_points(self) -> None:
        labels = localejepa_loss._torch_kmeans_labels(
            torch.randn(3, 8), num_clusters=10
        )
        assert labels.shape == (3,) and int(labels.max()) < 3

    def test_single_cluster_puts_everything_in_label_zero(self) -> None:
        labels = localejepa_loss._torch_kmeans_labels(
            torch.randn(32, 8), num_clusters=1
        )
        assert int(labels.min()) == 0 and int(labels.max()) == 0

    def test_deterministic_under_a_seed(self) -> None:
        x = torch.randn(64, 16)
        torch.manual_seed(42)
        first = localejepa_loss._torch_kmeans_labels(x, num_clusters=4)
        torch.manual_seed(42)
        second = localejepa_loss._torch_kmeans_labels(x, num_clusters=4)
        assert torch.equal(first, second)

    def test_survives_an_empty_cluster(self) -> None:
        # Duplicated points make it easy for a centroid to own nothing. The
        # update must leave such a centroid where it was rather than dividing
        # by a zero count and producing NaNs.
        x = torch.cat([torch.zeros(8, 4), torch.ones(8, 4)])
        labels = localejepa_loss._torch_kmeans_labels(x, num_clusters=8, iters=5)
        assert int(labels.min()) >= 0 and int(labels.max()) < 8

    def test_iters_is_floored_at_one(self) -> None:
        # Seeded so the two initial centroids land one per block; without a
        # Lloyd step the zero-initialized label buffer would be returned.
        x = torch.cat([torch.zeros(16, 4) - 5.0, torch.zeros(16, 4) + 5.0])
        torch.manual_seed(0)
        labels = localejepa_loss._torch_kmeans_labels(x, num_clusters=2, iters=0)
        assert len(labels.unique()) == 2, "one Lloyd step must still have happened"

    def test_normalize_clusters_by_direction(self) -> None:
        # normalize=True clusters by direction, so two points along the same
        # ray belong together however different their magnitudes.
        x = torch.tensor([[1.0, 0.0], [100.0, 0.0], [0.0, 1.0], [0.0, 100.0]])
        torch.manual_seed(0)
        cosine = localejepa_loss._torch_kmeans_labels(x, num_clusters=2, normalize=True)
        assert cosine[0] == cosine[1] and cosine[2] == cosine[3]
        assert cosine[0] != cosine[2]


class TestLocaLeJEPALoss:
    @pytest.mark.parametrize("mode", ["localejereg", "local_sigreg"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_and_backward(self, mode: str, dtype: torch.dtype) -> None:
        torch.manual_seed(0)
        loss_fn = LocaLeJEPALoss(mode=mode, num_vectors=8)
        local_proj = torch.randn(6, 64, 16, dtype=dtype, requires_grad=True)
        global_proj = torch.randn(2, 64, 16, dtype=dtype, requires_grad=True)
        loss = loss_fn(local_proj=local_proj, global_proj=global_proj)
        assert loss.isfinite()
        loss.backward()
        assert local_proj.grad is not None and local_proj.grad.abs().sum() > 0.0
        assert global_proj.grad is not None and global_proj.grad.abs().sum() > 0.0

    def test_forward_is_deterministic_under_a_seed(self) -> None:
        torch.manual_seed(1)
        local_proj = torch.randn(6, 64, 16)
        global_proj = torch.randn(2, 64, 16)
        results = []
        for _ in range(2):
            loss_fn = LocaLeJEPALoss(num_vectors=8)
            torch.manual_seed(1)
            results.append(loss_fn(local_proj=local_proj, global_proj=global_proj))
        assert torch.equal(results[0], results[1])

    @pytest.mark.parametrize(
        ("local_shape", "global_shape"),
        [
            ((32, 128), (2, 32, 128)),
            ((6, 32, 128), (32, 128)),
            ((6, 16, 128), (2, 32, 128)),
            ((6, 32, 64), (2, 32, 128)),
            ((0, 32, 128), (2, 32, 128)),
        ],
    )
    def test_validates_projection_shapes(
        self, local_shape: tuple[int, ...], global_shape: tuple[int, ...]
    ) -> None:
        loss_fn = LocaLeJEPALoss()
        with pytest.raises(ValueError):
            loss_fn(
                local_proj=torch.randn(*local_shape),
                global_proj=torch.randn(*global_shape),
            )

    @pytest.mark.parametrize("lambda_param", [-0.1, 1.1])
    def test_lambda_must_be_in_unit_interval(self, lambda_param: float) -> None:
        with pytest.raises(ValueError):
            LocaLeJEPALoss(lambda_param=lambda_param)

    def test_mode_must_be_known(self) -> None:
        with pytest.raises(ValueError, match="mode must be"):
            LocaLeJEPALoss(mode="local_susreg")

    @pytest.mark.parametrize("radius", [0.0, -1.0])
    def test_radius_must_be_positive(self, radius: float) -> None:
        with pytest.raises(ValueError, match="radius must be positive"):
            LocaLeJEPALoss(radius=radius)

    def test_n_quad_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            LocaLeJEPALoss(n_quad=0)

    @pytest.mark.parametrize("num_global", [0, 5, -1])
    def test_rejects_num_global_outside_the_view_range(self, num_global: int) -> None:
        loss_fn = LocaLeJEPALoss(num_vectors=8, num_global=num_global)
        with pytest.raises(ValueError, match=r"num_global must be in \[1, 4\]"):
            loss_fn(local_proj=torch.randn(4, 16, 8), global_proj=torch.randn(4, 16, 8))

    def test_accepts_num_global_at_both_ends(self) -> None:
        for num_global in (1, 4):
            torch.manual_seed(0)
            loss_fn = LocaLeJEPALoss(
                num_vectors=8, num_global=num_global, num_clusters=2
            )
            loss = loss_fn(
                local_proj=torch.randn(4, 64, 16), global_proj=torch.randn(4, 64, 16)
            )
            assert loss.isfinite()

    def test_modes_produce_different_statistics(self) -> None:
        losses = []
        for mode in ("localejereg", "local_sigreg"):
            torch.manual_seed(0)
            loss_fn = LocaLeJEPALoss(mode=mode, num_vectors=8, lambda_param=1.0)
            loss = loss_fn(
                local_proj=torch.randn(6, 64, 16), global_proj=torch.randn(2, 64, 16)
            )
            losses.append(loss)
        assert not torch.allclose(losses[0], losses[1])

    # ------------------------------------------------------------------
    # partition invariants and the small-cluster fallback
    # ------------------------------------------------------------------

    @pytest.fixture
    def spy_loss(self, mocker: MockerFixture) -> tuple[LocaLeJEPALoss, SizeSpy]:
        loss_fn = LocaLeJEPALoss(num_clusters=4, min_cluster_size=4, num_vectors=8)
        spy = SizeSpy()
        mocker.patch.object(loss_fn, "reg", spy)
        return loss_fn, spy

    def test_partition_at_the_training_batch_size(
        self, spy_loss: tuple[LocaLeJEPALoss, SizeSpy]
    ) -> None:
        # At the batch size the reference ImageNet-1K configs use (64), k=4
        # with min_cluster_size=4 keeps all four clusters, and the accepted
        # clusters partition the batch.
        loss_fn, spy = spy_loss
        torch.manual_seed(0)
        loss_fn(local_proj=torch.randn(4, 64, 16), global_proj=torch.randn(4, 64, 16))
        assert len(spy.sizes) == 4
        assert sum(spy.sizes) == 64
        assert min(spy.sizes) >= 4

    def test_falls_back_to_the_global_test_when_every_cluster_is_too_small(
        self, spy_loss: tuple[LocaLeJEPALoss, SizeSpy], mocker: MockerFixture
    ) -> None:
        # With N=8 and min_cluster_size=4, fixed labels of sizes [3, 3, 2, 0]
        # put every cluster below the minimum, so the regularizer runs once on
        # all N samples, i.e. the global test. This fallback is the documented
        # reference behavior, not an error.
        loss_fn, spy = spy_loss
        labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])
        mocker.patch(
            "lightly.loss.localejepa_loss._torch_kmeans_labels",
            side_effect=lambda points, **kwargs: labels,
        )
        torch.manual_seed(0)
        loss_fn(local_proj=torch.randn(4, 8, 16), global_proj=torch.randn(4, 8, 16))
        assert spy.sizes == [8]

    def test_effective_partition_with_fixed_labels(self, mocker: MockerFixture) -> None:
        # Hand-crafted labels pin the partition exactly: clusters of 40 and 20
        # survive min_cluster_size=4, the two clusters of 2 are dropped, and
        # 60 of the 64 samples are kept.
        labels = torch.tensor([0] * 40 + [1] * 20 + [2] * 2 + [3] * 2)
        loss_fn = LocaLeJEPALoss(num_clusters=4, min_cluster_size=4, num_vectors=8)
        spy = SizeSpy()
        mocker.patch.object(loss_fn, "reg", spy)
        mocker.patch(
            "lightly.loss.localejepa_loss._torch_kmeans_labels",
            side_effect=lambda points, **kwargs: labels,
        )
        torch.manual_seed(0)
        loss_fn(local_proj=torch.randn(4, 64, 16), global_proj=torch.randn(4, 64, 16))
        assert sorted(spy.sizes) == [20, 40]

    def test_num_clusters_is_clipped_to_the_batch_size(
        self, spy_loss: tuple[LocaLeJEPALoss, SizeSpy]
    ) -> None:
        # Asking for more clusters than samples is not an error: K is clipped
        # to N, which keeps the loss working on a short final batch. Every
        # sample is still assigned to exactly one accepted cluster.
        loss_fn, spy = spy_loss
        loss_fn.min_cluster_size = 1
        loss_fn.num_clusters = 64
        torch.manual_seed(0)
        loss_fn(local_proj=torch.randn(2, 16, 8), global_proj=torch.randn(2, 16, 8))
        assert sum(spy.sizes) == 16
        assert min(spy.sizes) >= 1

    # ------------------------------------------------------------------
    # cluster-loss weighting
    # ------------------------------------------------------------------

    def _fixed_label_loss(
        self, mocker: MockerFixture, *, weighted: bool
    ) -> tuple[LocaLeJEPALoss, SizeSpy]:
        labels = torch.tensor([0] * 40 + [1] * 20 + [2] * 2 + [3] * 2)
        loss_fn = LocaLeJEPALoss(
            num_clusters=4,
            min_cluster_size=4,
            num_vectors=8,
            lambda_param=1.0,
            weighted=weighted,
        )
        spy = SizeSpy()
        mocker.patch.object(loss_fn, "reg", spy)
        mocker.patch(
            "lightly.loss.localejepa_loss._torch_kmeans_labels",
            side_effect=lambda points, **kwargs: labels,
        )
        return loss_fn, spy

    def test_unweighted_gives_every_surviving_cluster_equal_say(
        self, mocker: MockerFixture
    ) -> None:
        # Default weighted=False means a 40-sample cluster counts the same as
        # a 20-sample one: the result is the plain mean of the cluster values.
        loss_fn, spy = self._fixed_label_loss(mocker, weighted=False)
        torch.manual_seed(0)
        loss = loss_fn(
            local_proj=torch.randn(4, 64, 16), global_proj=torch.randn(4, 64, 16)
        )
        assert sorted(spy.sizes) == [20, 40]
        assert float(loss) == pytest.approx((20.0 + 40.0) / 2)

    def test_weighted_averages_by_cluster_size(self, mocker: MockerFixture) -> None:
        # weighted=True weights each cluster by its share of the accepted
        # samples, so with values equal to the cluster sizes the result is
        # sum(n_i^2) / sum(n_i).
        loss_fn, spy = self._fixed_label_loss(mocker, weighted=True)
        torch.manual_seed(0)
        loss = loss_fn(
            local_proj=torch.randn(4, 64, 16), global_proj=torch.randn(4, 64, 16)
        )
        assert sorted(spy.sizes) == [20, 40]
        assert float(loss) == pytest.approx((20.0**2 + 40.0**2) / 60.0)

    # ------------------------------------------------------------------
    # gradient handling
    # ------------------------------------------------------------------

    def test_clustering_input_is_detached(self, mocker: MockerFixture) -> None:
        # No gradient may flow through the k-means assignment. Capture what
        # the backend receives and assert it carries no graph: a dropped
        # .detach() would retain ten Lloyd iterations of activations for a
        # tensor whose gradient is then discarded.
        seen: dict[str, object] = {}
        original = localejepa_loss._torch_kmeans_labels

        def capture(
            points: torch.Tensor,
            *,
            num_clusters: int,
            iters: int,
            normalize: bool,
        ) -> torch.Tensor:
            seen["requires_grad"] = points.requires_grad
            seen["grad_fn"] = points.grad_fn
            return original(
                points, num_clusters=num_clusters, iters=iters, normalize=normalize
            )

        mocker.patch.object(localejepa_loss, "_torch_kmeans_labels", capture)
        torch.manual_seed(0)
        loss_fn = LocaLeJEPALoss(num_vectors=8)
        local_proj = torch.randn(4, 64, 16, requires_grad=True)
        global_proj = torch.randn(2, 64, 16, requires_grad=True)
        loss = loss_fn(local_proj=local_proj, global_proj=global_proj)

        assert seen["requires_grad"] is False
        assert seen["grad_fn"] is None
        assert loss.requires_grad, "the loss itself must remain differentiable"

    def test_detaching_the_clustering_does_not_detach_the_loss(self) -> None:
        # The complement of the detach above: gradients must still reach the
        # projections through the per-cluster statistic.
        torch.manual_seed(0)
        loss_fn = LocaLeJEPALoss(num_vectors=8)
        local_proj = torch.randn(4, 64, 16, requires_grad=True)
        global_proj = torch.randn(2, 64, 16, requires_grad=True)
        loss_fn(local_proj=local_proj, global_proj=global_proj).backward()
        assert local_proj.grad is not None and local_proj.grad.abs().sum() > 0.0
        assert global_proj.grad is not None and global_proj.grad.abs().sum() > 0.0

    # ------------------------------------------------------------------
    # house-idiom reductions
    # ------------------------------------------------------------------

    def test_lambda_zero_equals_pure_invariance(self) -> None:
        # Wiring check: at lambda=0 the local regularizer is zeroed out, so
        # the loss must equal the standalone LeJEPA invariance loss on the
        # same projections.
        torch.manual_seed(0)
        local_proj = torch.randn(8, 32, 128)
        global_proj = torch.randn(2, 32, 128)

        localejepa = LocaLeJEPALoss(lambda_param=0.0, num_vectors=8)(
            local_proj=local_proj, global_proj=global_proj
        )
        all_proj = torch.cat([global_proj, local_proj], dim=0)
        invariance_only = lejepa_invariance_loss(
            all_proj=all_proj, global_proj=global_proj
        )
        assert torch.allclose(localejepa, invariance_only)

    def test_single_cluster_local_sigreg_equals_pure_sigreg(self) -> None:
        # K=1 is the "locality off" control: one cluster holds the whole
        # batch, so the local_sigreg loss must be the plain global SIGReg
        # test, and therefore also the LeJEPALoss regularization at
        # lambda=1. The sketch matrix is drawn before the k-means
        # initialization, so a single shared seed reproduces it exactly.
        local_proj = torch.randn(8, 32, 128)
        global_proj = torch.randn(2, 32, 128)
        all_proj = torch.cat([global_proj, local_proj], dim=0)

        torch.manual_seed(42)
        localejepa = LocaLeJEPALoss(
            lambda_param=1.0, mode="local_sigreg", num_clusters=1
        )(local_proj=local_proj, global_proj=global_proj)

        torch.manual_seed(42)
        sigreg = SIGReg()(all_proj)

        torch.manual_seed(42)
        lejepa = LeJEPALoss(lambda_param=1.0)(
            local_proj=local_proj, global_proj=global_proj
        )

        torch.testing.assert_close(localejepa, sigreg)
        torch.testing.assert_close(localejepa, lejepa)

    def test_loss_is_linear_in_lambda_param(self) -> None:
        # Wiring check: the total is the convex combination of the two terms,
        # so the loss at 0.5 must equal the average of the losses at 0 and 1
        # when each forward is replayed from the same seed.
        local_proj = torch.randn(8, 32, 128)
        global_proj = torch.randn(2, 32, 128)
        loss_fn = LocaLeJEPALoss(num_vectors=8)

        def run(lambda_param: float) -> torch.Tensor:
            torch.manual_seed(42)
            loss_fn.lambda_param = lambda_param
            loss = loss_fn(local_proj=local_proj, global_proj=global_proj)
            assert isinstance(loss, Tensor)
            return loss

        assert torch.allclose(run(0.5), 0.5 * run(1.0) + 0.5 * run(0.0))

    # ------------------------------------------------------------------
    # translation properties of the ball mode (per-cluster centering)
    # ------------------------------------------------------------------

    def _run_ball(
        self, proj: tuple[torch.Tensor, torch.Tensor], *, normalize_for_kmeans: bool
    ) -> torch.Tensor:
        torch.manual_seed(0)
        local_proj, global_proj = proj
        loss_fn = LocaLeJEPALoss(
            lambda_param=1.0,
            num_clusters=2,
            num_vectors=8,
            normalize_for_kmeans=normalize_for_kmeans,
        )
        loss = loss_fn(local_proj=local_proj, global_proj=global_proj)
        assert isinstance(loss, Tensor)
        return loss

    def test_euclidean_clustering_with_centering_is_translation_free(self) -> None:
        # With normalize_for_kmeans=False the k-means is Euclidean and
        # translation-equivariant, so the partition is unchanged by a shift,
        # and the per-cluster centering removes the shift from the statistic
        # itself. The two values agree to float32 rounding of the shift and
        # the per-cluster mean subtraction.
        torch.manual_seed(1)
        proj = (torch.randn(4, 64, 16), torch.randn(2, 64, 16))
        shifted = (proj[0] + 5.0, proj[1] + 5.0)
        plain = self._run_ball(proj, normalize_for_kmeans=False)
        shifted_loss = self._run_ball(shifted, normalize_for_kmeans=False)
        torch.testing.assert_close(plain, shifted_loss, rtol=1e-5, atol=1e-6)

    def test_default_cosine_clustering_is_not_translation_invariant(self) -> None:
        # Pinned deliberately: under the default cosine clustering a global
        # translation changes every point's direction, so the partition moves
        # and the loss changes even though the inner test is centered per
        # cluster. This is a property of the method as configured, and a
        # change here would alter results.
        torch.manual_seed(1)
        proj = (torch.randn(4, 64, 16), torch.randn(2, 64, 16))
        shifted = (proj[0] + 5.0, proj[1] + 5.0)
        plain = float(self._run_ball(proj, normalize_for_kmeans=True))
        shifted_loss = float(self._run_ball(shifted, normalize_for_kmeans=True))
        assert abs(plain - shifted_loss) / plain > 0.01


class TestLocaLeJEPALossDistributed:
    # TODO: the distributed-primitive mocks in the gather_distributed tests
    # below approximate (but don't fully match) the real c10d/torch.distributed.nn
    # APIs. Replace them with real Gloo-backed DDP tests once that infrastructure
    # is available (see PR #1923 review).

    @pytest.fixture
    def projections(self) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        return torch.randn(6, 16, 16), torch.randn(2, 16, 16)

    def test_default_distributed_path_uses_no_collectives(
        self, mocker: MockerFixture, projections: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        mock_gather = mocker.patch("lightly.loss.localejepa_loss.lightly_dist.gather")
        mock_broadcast = mocker.patch.object(dist, "broadcast")
        mock_all_reduce = mocker.patch.object(dist, "all_reduce")

        torch.manual_seed(0)
        loss_fn = LocaLeJEPALoss(num_vectors=8)
        local_proj, global_proj = projections
        loss = loss_fn(local_proj=local_proj, global_proj=global_proj)

        assert loss.isfinite()
        mock_gather.assert_not_called()
        mock_broadcast.assert_not_called()
        mock_all_reduce.assert_not_called()

    def test_gather_distributed_world_size_one_does_not_gather(
        self, mocker: MockerFixture, projections: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        mock_gather = mocker.patch("lightly.loss.localejepa_loss.lightly_dist.gather")

        torch.manual_seed(0)
        loss_fn = LocaLeJEPALoss(num_vectors=8, gather_distributed=True)
        local_proj, global_proj = projections
        loss = loss_fn(local_proj=local_proj, global_proj=global_proj)

        assert loss.isfinite()
        mock_gather.assert_not_called()

    def test_forward_gather_distributed_world_size_gt_one(
        self, mocker: MockerFixture, projections: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        # TODO: replace with Gloo DDP testing (see class-level note).
        mocker.patch(
            "lightly.loss.localejepa_loss.lightly_dist.world_size", return_value=2
        )
        mock_gather = mocker.patch(
            "lightly.loss.localejepa_loss.lightly_dist.gather",
            side_effect=lambda tensor: (tensor, tensor),
        )
        mock_broadcast = mocker.patch.object(dist, "broadcast")
        mock_all_reduce = mocker.patch.object(dist, "all_reduce")
        mock_dist_nn_all_reduce = mocker.patch.object(
            dist_nn,
            "all_reduce",
            side_effect=lambda tensor, *args, **kwargs: tensor,
        )

        torch.manual_seed(0)
        loss_fn = LocaLeJEPALoss(num_vectors=8, gather_distributed=True)
        local_proj, global_proj = projections
        loss = loss_fn(local_proj=local_proj, global_proj=global_proj)

        assert loss.isfinite()
        # Projections are gathered once per tensor; the shared sketch matrix
        # is broadcast once, following the SIGReg convention.
        assert mock_gather.call_count == 2
        mock_broadcast.assert_called_once()
        # The gathered batch is already global, so no further reductions run.
        mock_all_reduce.assert_not_called()
        mock_dist_nn_all_reduce.assert_not_called()

    def test_gather_distributed_matches_non_distributed(
        self, mocker: MockerFixture
    ) -> None:
        """Gathered forward equals non-distributed forward on the global batch.

        Simulates ``world_size=2`` with identical data on both ranks, so the
        global batch is two copies of the local batch. Reseeding before each
        forward reproduces the same sketch matrix and the same k-means
        initialization in both paths.
        """
        torch.manual_seed(0)
        local_proj = torch.randn(6, 32, 16)
        global_proj = torch.randn(2, 32, 16)
        local_global_batch = torch.cat([local_proj, local_proj], dim=-2)
        global_global_batch = torch.cat([global_proj, global_proj], dim=-2)

        # Non-distributed truth: loss on the concatenated global batch.
        loss_fn_truth = LocaLeJEPALoss(num_vectors=8, gather_distributed=False)
        torch.manual_seed(42)
        loss_truth = loss_fn_truth(
            local_proj=local_global_batch, global_proj=global_global_batch
        )

        # Distributed: simulate world_size=2 with identical data per rank.
        mocker.patch(
            "lightly.loss.localejepa_loss.lightly_dist.world_size", return_value=2
        )
        mocker.patch(
            "lightly.loss.localejepa_loss.lightly_dist.gather",
            side_effect=lambda tensor: (tensor, tensor),
        )
        mocker.patch.object(dist, "broadcast")
        loss_fn_dist = LocaLeJEPALoss(num_vectors=8, gather_distributed=True)
        torch.manual_seed(42)
        loss_dist = loss_fn_dist(local_proj=local_proj, global_proj=global_proj)

        assert torch.allclose(loss_dist, loss_truth, atol=1e-6)

    def test_gather_distributed_gradient_matches_non_distributed(
        self, mocker: MockerFixture
    ) -> None:
        """Gathered gradient equals non-distributed gradient on the global batch.

        Simulates ``world_size=2`` with identical data on both ranks.
        Differentiates a scalar parameter ``theta`` and verifies the gradient
        under ``gather_distributed=True`` equals the gradient under
        ``gather_distributed=False`` on the global batch.
        """
        torch.manual_seed(0)
        local_proj = torch.randn(6, 32, 16)
        global_proj = torch.randn(2, 32, 16)
        local_global_batch = torch.cat([local_proj, local_proj], dim=-2)
        global_global_batch = torch.cat([global_proj, global_proj], dim=-2)

        theta_truth = torch.tensor(2.0, requires_grad=True)
        loss_fn_truth = LocaLeJEPALoss(num_vectors=8, gather_distributed=False)
        torch.manual_seed(42)
        loss_fn_truth(
            local_proj=theta_truth * local_global_batch,
            global_proj=theta_truth * global_global_batch,
        ).backward()
        assert theta_truth.grad is not None

        mocker.patch(
            "lightly.loss.localejepa_loss.lightly_dist.world_size", return_value=2
        )
        mocker.patch(
            "lightly.loss.localejepa_loss.lightly_dist.gather",
            side_effect=lambda tensor: (tensor, tensor),
        )
        mocker.patch.object(dist, "broadcast")

        theta_dist = torch.tensor(2.0, requires_grad=True)
        loss_fn_dist = LocaLeJEPALoss(num_vectors=8, gather_distributed=True)
        torch.manual_seed(42)
        loss_fn_dist(
            local_proj=theta_dist * local_proj,
            global_proj=theta_dist * global_proj,
        ).backward()
        assert theta_dist.grad is not None

        assert torch.allclose(theta_dist.grad, theta_truth.grad, atol=1e-6)
