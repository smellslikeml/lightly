"""LocaLeJEPA loss: local maximum-entropy regularization over k-means neighborhoods.

Reference:
    LocaLeJEPA: Maximum Entropy Representations under Geometric Priors,
    2026, https://arxiv.org/abs/2610.28458

    Reference implementation (MIT):
    https://github.com/alessioborgi/LocaLeJEPA (commit 771361c18d37,
    ``src/losses.py``)
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
from numpy.polynomial.legendre import leggauss
from torch import Tensor, nn
from torch import distributed as torch_dist

from lightly.loss import lejepa_loss
from lightly.loss.lejepa_loss import SIGReg
from lightly.utils import dist as lightly_dist


def _validate_kmeans_input(x: Tensor, num_clusters: int) -> tuple[int, int, int]:
    """Validate a point cloud and clip the requested cluster count to ``[1, N]``.

    Clipping instead of raising keeps the loss working on short final batches,
    where the requested ``num_clusters`` may exceed the batch size.
    """
    if x.ndim != 2:
        raise ValueError(
            f"k-means expects a 2D point cloud (N, D), got {tuple(x.shape)}."
        )
    num_points, num_features = x.shape
    if num_points < 1:
        raise ValueError("k-means requires at least one point.")
    num_clusters = min(max(int(num_clusters), 1), int(num_points))
    return int(num_points), int(num_features), num_clusters


@torch.no_grad()
def _torch_kmeans_labels(
    x: Tensor,
    *,
    num_clusters: int,
    iters: int = 10,
    normalize: bool = True,
) -> Tensor:
    """Assign a point cloud to k-means clusters using pure PyTorch.

    Lloyd iterations with centroids initialized from a random subset of the
    points. ``normalize=True`` L2-normalizes points and centroids so that the
    assignment groups points by direction (cosine-like neighborhoods), which is
    the LocaLeJEPA default.

    Args:
        x: Point cloud of shape ``(N, D)``. Used for assignment only.
        num_clusters: Requested number of clusters; clipped to ``[1, N]``.
        iters: Number of Lloyd iterations; floored at one.
        normalize: If True, L2-normalize points and centroids.

    Returns:
        Labels of shape ``(N,)`` and dtype long with values in ``[0, K)``.
    """
    num_points, num_features, num_clusters = _validate_kmeans_input(x, num_clusters)
    x = x.float()
    if normalize:
        x = F.normalize(x, dim=-1)

    centroids = x[torch.randperm(num_points, device=x.device)[:num_clusters]]
    labels = torch.zeros(num_points, dtype=torch.long, device=x.device)

    for _ in range(max(int(iters), 1)):
        labels = torch.cdist(x, centroids).argmin(dim=-1)

        # Centroids of empty clusters keep their previous position instead of
        # dividing by a zero count.
        sums = torch.zeros_like(centroids)
        sums.scatter_add_(0, labels[:, None].expand(-1, num_features), x)
        counts = torch.bincount(labels, minlength=num_clusters)
        nonempty = counts > 0
        new_centroids = centroids.clone()
        new_centroids[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(-1)
        if normalize:
            new_centroids = F.normalize(new_centroids, dim=-1)
        centroids = new_centroids

    return labels


@lru_cache(maxsize=32)
def _ball_quadrature(d: int, n_quad: int, device: str) -> tuple[Tensor, Tensor, Tensor]:
    """Gauss-Legendre nodes and density weights for a d-ball marginal.

    A 1-D projection of a uniform d-ball has density proportional to
    ``(1 - s^2)^((d - 1) / 2)`` on ``[-1, 1]``. The returned weights are the
    Gauss-Legendre weights multiplied by this density at each node; the third
    return value normalizes the density. Neither depends on the ball radius.

    The returned tensors are cached and must be treated as immutable.
    """
    nodes, gauss_weights = leggauss(n_quad)
    nodes_t = torch.tensor(nodes, dtype=torch.float32, device=device)
    gauss_weights_t = torch.tensor(gauss_weights, dtype=torch.float32, device=device)
    density_weights = (1.0 - nodes_t.square()).clamp(min=0.0).pow(
        (d - 1) / 2.0
    ) * gauss_weights_t
    return nodes_t, density_weights, density_weights.sum()


def _resolve_ball_radius(d: int, radius: float | None) -> float:
    """Resolve and validate the radius of a d-dimensional target ball."""
    if d < 1:
        raise ValueError(f"Ball dimension must be at least one, got {d}.")
    resolved = float((d + 2) ** 0.5 if radius is None else radius)
    if resolved <= 0:
        raise ValueError(f"Ball radius must be positive, got {resolved}.")
    return resolved


def _ball_characteristic_function(
    t: Tensor,
    *,
    d: int,
    radius: float,
    n_quad: int,
) -> Tensor:
    """Characteristic function of a 1-D projection of a uniform d-ball.

    If ``X`` is uniform on the centered d-ball with radius ``radius`` and ``a``
    is unit-norm, then ``a^T X`` has density proportional to
    ``(1 - (s / radius)^2)^((d - 1) / 2)`` on ``[-radius, radius]``. This
    evaluates ``E[cos(t * a^T X)]`` by Gauss-Legendre quadrature on ``[-1, 1]``.
    The default ``radius=sqrt(d + 2)`` gives ``Cov[X] = I``.

    Args:
        t: Frequencies of shape ``(knots,)``.
        d: Dimension of the ball.
        radius: Radius of the ball.
        n_quad: Number of Gauss-Legendre quadrature nodes.

    Returns:
        Target characteristic function values of shape ``(knots,)``.
    """
    nodes, density_weights, norm = _ball_quadrature(d, n_quad, str(t.device))
    angles = (radius * t).unsqueeze(-1) * nodes.unsqueeze(0)
    return (angles.cos() * density_weights.unsqueeze(0)).sum(-1) / norm


class _LocalSIGReg(SIGReg):
    """SIGReg statistic on a caller-provided set of unit vectors.

    Reuses the SIGReg buffers and helpers unchanged; only the cluster entry
    point differs, so that all clusters of a batch share one broadcast sketch
    matrix instead of each cluster drawing its own. The inherited ``forward``
    keeps working as a plain SIGReg.
    """

    def _spectrum_loss(self, proj: Tensor, *, unit_vectors: Tensor) -> Tensor:
        """Compute the SIGReg loss for a cluster of projections.

        Args:
            proj: Projected embeddings of shape (V, N, D).
            unit_vectors: Sketch matrix of shape (D, num_vectors), shared
                across the clusters of the current batch.
        """
        num_samples = proj.size(-2)
        x_projected = self._project_embeddings_to_unit_vector(proj, unit_vectors)
        x_t = x_projected.unsqueeze(-1) * self.t
        err_per_frequency = self._compute_cf_error_at_each_frequency(x_t, num_samples)
        return self._integrate_via_trapezoidal_rule(err_per_frequency, num_samples)


class _LocalBallReg(SIGReg):
    """SIGReg statistic with the Gaussian target replaced by a uniform d-ball.

    This is the LocaLeReg test: the sketched empirical characteristic function
    of each cluster's centered projections is matched against the
    characteristic function of a 1-D projection of a uniform d-ball. The
    trapezoidal frequency grid, its Gaussian window, and the sketch handling
    are inherited unchanged from SIGReg; only the target ``phi`` differs. The
    inherited Gaussian ``phi`` buffer is unused in this mode because the ball
    target depends on the feature dimension, which is only known at forward
    time.
    """

    def __init__(
        self,
        *,
        knots: int = 17,
        t_max: float = 3.0,
        num_vectors: int = 1024,
        radius: float | None = None,
        n_quad: int = 64,
    ):
        """Initialize the frequency grid, ball target parameters, and weights.

        Args:
            knots: Number of frequency samples used for the integration grid.
            t_max: Maximum frequency for the integration grid.
            num_vectors: Number of random unit projection vectors (slices).
            radius: Ball radius. If None, uses ``sqrt(D + 2)``, which makes the
                target covariance the identity.
            n_quad: Number of Gauss-Legendre quadrature nodes for the target
                characteristic function.
        """
        super().__init__(
            knots=knots, t_max=t_max, num_vectors=num_vectors, gather_distributed=False
        )
        self.radius = radius
        self.n_quad = n_quad

    def _spectrum_loss(self, proj: Tensor, *, unit_vectors: Tensor) -> Tensor:
        """Compute the LocaLeReg loss for a cluster of projections.

        The projections are centered per cluster so the test constrains local
        residual shape rather than pulling every cluster centroid to zero.

        Args:
            proj: Projected embeddings of shape (V, N, D).
            unit_vectors: Sketch matrix of shape (D, num_vectors), shared
                across the clusters of the current batch.
        """
        num_samples = proj.size(-2)
        num_features = int(proj.size(-1))
        radius = _resolve_ball_radius(num_features, self.radius)
        proj = proj - proj.mean(dim=-2, keepdim=True)
        x_projected = self._project_embeddings_to_unit_vector(proj, unit_vectors)
        x_t = x_projected.unsqueeze(-1) * self.t
        cos_mean = x_t.cos().sum(-3) / num_samples
        sin_mean = x_t.sin().sum(-3) / num_samples
        phi = _ball_characteristic_function(
            self.t.to(dtype=x_t.dtype),
            d=num_features,
            radius=radius,
            n_quad=self.n_quad,
        )
        err_per_frequency = (cos_mean - phi).square() + sin_mean.square()
        return self._integrate_via_trapezoidal_rule(err_per_frequency, num_samples)


class LocaLeJEPALoss(nn.Module):
    """LocaLeJEPA loss: local maximum-entropy regularization with view invariance.

    The loss is a convex combination of two terms, mirroring
    :class:`lightly.loss.lejepa_loss.LeJEPALoss` with the global SIGReg term
    replaced by a local one:

    - A local regularizer applied independently to k-means neighborhoods of the
      batch. The batch is clustered on the detached mean of the global-view
      embeddings; within each surviving cluster, the sketched empirical
      characteristic function of the centered projections is matched to a
      maximum-entropy target. Two modes are supported: ``"localejereg"``
      (default, LocaLeReg) matches a uniform d-ball target whose covariance is
      the identity, and ``"local_sigreg"`` matches the isotropic Gaussian
      target of SIGReg as an ablation.
    - ``lejepa_invariance_loss(all_proj=all_proj, global_proj=global_proj)``
      pulls each view toward the mean of the global views.

    The total loss is
    ``lambda_param * local_reg(all_proj) + (1 - lambda_param) * invariance(all_proj, global_proj)``.

    Clusters smaller than ``min_cluster_size`` are skipped as too noisy, and if
    every cluster is skipped the regularizer silently falls back to the global
    test on the whole batch, as in the reference implementation.

    - [0]: LocaLeJEPA, 2026, https://arxiv.org/abs/2610.28458
    - [1]: https://github.com/alessioborgi/LocaLeJEPA

    Attributes:
        lambda_param:
            Weight for the local regularization term in ``[0, 1]``. The
            invariance term is weighted by ``(1 - lambda_param)``.
        mode:
            Local regularizer: ``"localejereg"`` (uniform-ball target,
            default) or ``"local_sigreg"`` (Gaussian target, ablation).
        num_clusters:
            Number of k-means neighborhoods to form. Clusters below
            ``min_cluster_size`` are dropped, so this is an upper bound on the
            effective neighborhood count.
        min_cluster_size:
            Clusters smaller than this are skipped as too noisy.
        kmeans_iters:
            Number of Lloyd iterations for the per-batch k-means.
        normalize_for_kmeans:
            If True, use cosine-like k-means assignments while still computing
            the regularizer on the raw projections.
        weighted:
            If True, average the cluster losses weighted by cluster size;
            otherwise each surviving cluster contributes equally.
        num_global:
            If not None, cluster on the mean of the first ``num_global`` global
            views instead of the mean of all global views.
        radius:
            Ball radius used by the ``"localejereg"`` mode. If None, uses
            ``sqrt(D + 2)``, which makes the target covariance the identity.
        n_quad:
            Number of Gauss-Legendre quadrature nodes for the ball target
            characteristic function.
        num_vectors:
            Number of random unit projection vectors (slices) drawn once per
            forward pass and shared across clusters.
        gather_distributed:
            If True, gather projections across distributed ranks before
            clustering so the neighborhoods and statistics use the global
            batch, and broadcast the shared sketch matrix across ranks.
        reg:
            The local regularizer module instantiated with the supplied
            ``knots``/``t_max``/``num_vectors``/``radius``/``n_quad``.

    Examples:
        >>> # initialize loss function
        >>> loss_fn = LocaLeJEPALoss()
        >>>
        >>> # generate local and global views
        >>> local_views = [transform(images) for _ in range(n_local)]
        >>> global_views = [transform(images) for _ in range(n_global)]
        >>>
        >>> # project each view and stack to shape (V, N, D)
        >>> local_proj = torch.stack([model(v) for v in local_views])
        >>> global_proj = torch.stack([model(v) for v in global_views])
        >>>
        >>> # calculate loss
        >>> loss = loss_fn(local_proj=local_proj, global_proj=global_proj)
    """

    def __init__(
        self,
        lambda_param: float = 0.05,
        *,
        mode: str = "localejereg",
        num_clusters: int = 8,
        min_cluster_size: int = 4,
        kmeans_iters: int = 10,
        normalize_for_kmeans: bool = True,
        weighted: bool = False,
        num_global: int | None = None,
        knots: int = 17,
        t_max: float = 3.0,
        num_vectors: int = 1024,
        radius: float | None = None,
        n_quad: int = 64,
        gather_distributed: bool = False,
    ):
        """Initialize the LocaLeJEPA loss.

        Args:
            lambda_param:
                Weight for the local regularization term in ``[0, 1]``. The
                invariance term is weighted by ``1 - lambda_param``.
            mode:
                Local regularizer: ``"localejereg"`` (default) or
                ``"local_sigreg"``.
            num_clusters:
                Number of k-means neighborhoods to form; clipped to the batch
                size.
            min_cluster_size:
                Minimum number of samples for a cluster to be used; floored at
                one.
            kmeans_iters:
                Number of Lloyd iterations for the per-batch k-means; floored
                at one.
            normalize_for_kmeans:
                If True, use cosine-like k-means assignments.
            weighted:
                If True, weight each cluster loss by the cluster's share of the
                accepted samples.
            num_global:
                If not None, cluster on the mean of the first ``num_global``
                global views. Must be in ``[1, num_global_views]``.
            knots:
                Number of frequency samples used for the integration grid.
            t_max:
                Maximum frequency for the integration grid.
            num_vectors:
                Number of random unit projection vectors (slices).
            radius:
                Ball radius for the ``"localejereg"`` target. If None, uses
                ``sqrt(D + 2)``.
            n_quad:
                Number of Gauss-Legendre quadrature nodes for the ball target
                characteristic function.
            gather_distributed:
                If True, gather projections across distributed ranks before
                clustering so the loss uses the global batch.

        Raises:
            ValueError: If any argument is invalid.
        """
        super().__init__()
        if not 0.0 <= lambda_param <= 1.0:
            raise ValueError("lambda_param must be in the unit interval [0, 1].")
        if mode not in ("localejereg", "local_sigreg"):
            raise ValueError(
                f"mode must be 'localejereg' or 'local_sigreg', got {mode!r}."
            )
        if radius is not None and radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}.")
        if n_quad < 1:
            raise ValueError("n_quad must be a positive integer.")
        if gather_distributed and not torch_dist.is_available():
            raise ValueError(
                "gather_distributed is True but torch.distributed is not available. "
                "Please set gather_distributed=False or install a torch version with "
                "distributed support."
            )

        self.lambda_param = lambda_param
        self.mode = mode
        self.num_clusters = num_clusters
        self.min_cluster_size = min_cluster_size
        self.kmeans_iters = kmeans_iters
        self.normalize_for_kmeans = normalize_for_kmeans
        self.weighted = weighted
        self.num_global = num_global
        self.num_vectors = num_vectors
        self.gather_distributed = gather_distributed
        self.reg: _LocalSIGReg | _LocalBallReg
        if mode == "local_sigreg":
            self.reg = _LocalSIGReg(knots=knots, t_max=t_max, num_vectors=num_vectors)
        else:
            self.reg = _LocalBallReg(
                knots=knots,
                t_max=t_max,
                num_vectors=num_vectors,
                radius=radius,
                n_quad=n_quad,
            )

    def _generate_unit_vectors(
        self,
        device: torch.device,
        dtype: torch.dtype,
        num_features: int,
    ) -> Tensor:
        """Sample unit vectors and broadcast them across distributed ranks.

        Follows the SIGReg convention so every rank evaluates the same sketch
        matrix on the same gathered batch. The vectors are drawn once per
        forward pass and shared across all clusters.
        """
        A = torch.randn(num_features, self.num_vectors, device=device, dtype=dtype)
        if self.gather_distributed and lightly_dist.world_size() > 1:
            torch_dist.broadcast(A, src=0)
        return A.div_(A.norm(p=2, dim=0))

    def _local_reg_loss(
        self, all_proj: Tensor, cluster_points: Tensor, unit_vectors: Tensor
    ) -> Tensor:
        """Apply the local regularizer over the k-means neighborhoods.

        Args:
            all_proj: Projected embeddings of shape ``(V, N, D)``.
            cluster_points: Detached point cloud of shape ``(N, D)`` used only
                for cluster assignment.
            unit_vectors: Sketch matrix of shape ``(D, num_vectors)`` shared
                across clusters.

        Returns:
            Scalar local regularization loss.
        """
        num_samples = int(all_proj.size(1))
        min_size = max(int(self.min_cluster_size), 1)
        labels = _torch_kmeans_labels(
            cluster_points,
            num_clusters=self.num_clusters,
            iters=self.kmeans_iters,
            normalize=self.normalize_for_kmeans,
        )
        num_clusters = min(max(int(self.num_clusters), 1), num_samples)
        # One host synchronization for every cluster size, instead of one per
        # cluster. bincount stays integral, so the sizes are exact in every
        # dtype.
        sizes = torch.bincount(labels, minlength=num_clusters).tolist()

        losses: list[Tensor] = []
        cluster_sizes: list[int] = []
        for cluster_idx in range(num_clusters):
            if sizes[cluster_idx] < min_size:
                continue
            mask = labels == cluster_idx
            losses.append(
                self.reg._spectrum_loss(all_proj[:, mask, :], unit_vectors=unit_vectors)
            )
            cluster_sizes.append(sizes[cluster_idx])

        if not losses:
            # Every cluster is below min_cluster_size: fall back to the global
            # test on the whole batch, as in the reference implementation.
            return self.reg._spectrum_loss(all_proj, unit_vectors=unit_vectors)

        cluster_losses = torch.stack(losses)
        if self.weighted:
            weights = torch.tensor(
                cluster_sizes, device=cluster_losses.device, dtype=cluster_losses.dtype
            )
            return (cluster_losses * (weights / weights.sum())).sum()
        return cluster_losses.mean()

    def _validate_num_global(self, global_proj: Tensor) -> None:
        if self.num_global is not None:
            num_global_views = int(global_proj.size(0))
            if not 1 <= self.num_global <= num_global_views:
                raise ValueError(
                    f"num_global must be in [1, {num_global_views}], got {self.num_global}."
                )

    def forward(self, *, local_proj: Tensor, global_proj: Tensor) -> Tensor:
        """Compute the LocaLeJEPA loss for a batch of multi-view projections.

        Args:
            local_proj: Local-view projected embeddings of shape ``(Vl, N, D)``.
            global_proj: Global-view projected embeddings of shape ``(Vg, N, D)``.

        Raises:
            ValueError: If the projections have invalid or mismatched shapes,
                or if ``num_global`` is outside ``[1, Vg]``.
        """
        lejepa_loss._validate_projection_shapes(
            local_proj=local_proj, global_proj=global_proj
        )
        self._validate_num_global(global_proj)
        all_proj = torch.cat([global_proj, local_proj], dim=0)

        if self.gather_distributed and lightly_dist.world_size() > 1:
            # Gather before clustering so every rank forms the same
            # neighborhoods on the global batch. lightly_dist.gather is
            # autograd-aware, so gradients flow back to the local batches.
            all_proj = torch.cat(lightly_dist.gather(all_proj), dim=-2)
            global_proj = torch.cat(lightly_dist.gather(global_proj), dim=-2)

        # No gradient may flow into the cluster assignments: k-means sees a
        # constant point cloud.
        cluster_views = (
            global_proj if self.num_global is None else global_proj[: self.num_global]
        )
        cluster_points = cluster_views.mean(dim=0).detach()

        unit_vectors = self._generate_unit_vectors(
            all_proj.device, all_proj.dtype, int(all_proj.size(-1))
        )
        reg_loss = self._local_reg_loss(all_proj, cluster_points, unit_vectors)
        inv_loss = lejepa_loss.lejepa_invariance_loss(
            all_proj=all_proj, global_proj=global_proj
        )
        loss: Tensor = (
            self.lambda_param * reg_loss + (1.0 - self.lambda_param) * inv_loss
        )
        return loss
