from typing import Callable, Union

import numpy as np
from numpy.typing import NDArray

# NumPy equivalents of the Keras losses used during training, reduced to a
# scalar per window (i.e. over all axes except the batch axis).
LOSS_FNS: dict[str, Callable[[NDArray, NDArray], NDArray]] = {
    "mse": lambda o, r: np.mean((o - r) ** 2, axis=tuple(range(1, o.ndim))),
    "mae": lambda o, r: np.mean(np.abs(o - r), axis=tuple(range(1, o.ndim))),
    "bce": lambda o, r: -np.mean(
        o * np.log(np.clip(r, 1e-7, 1))
        + (1 - o) * np.log(np.clip(1 - r, 1e-7, 1)),
        axis=tuple(range(1, o.ndim)),
    ),
}


class TokenCollapser:
    """
    Collapses consecutive overlapping tokens by selecting the one with minimal
    reconstruction error.

    When using stride=1 sliding windows, multiple tokens represent similar
    temporal positions.  This class selects the best representative from each
    group of ``group_size`` consecutive windows by comparing the pre-computed
    reconstructions to the originals using the same loss function as the model.

    Args:
        group_size: Number of consecutive windows per group.
        loss: Loss used to rank windows.  Either a string key (``"mae"``,
              ``"mse"``, ``"bce"``) or a callable ``(originals, reconstructions)
              -> per-window-error`` array of shape ``(n_windows,)``.
              Defaults to ``"mae"``.
    """

    def __init__(
        self,
        group_size: int = 10,
        loss: Union[str, Callable[[NDArray, NDArray], NDArray]] = "mae",
    ):
        self.group_size = group_size
        if isinstance(loss, str):
            if loss not in LOSS_FNS:
                raise ValueError(
                    f"Unknown loss {loss!r}. Choose from {list(LOSS_FNS)}."
                )
            self._loss_fn = LOSS_FNS[loss]
        else:
            self._loss_fn = loss

    # ── public API ───────────────────────────────────────────────────────

    def collapse(
        self,
        tokens: NDArray,
        original_windows: NDArray,
        reconstructions: NDArray,
    ) -> NDArray:
        """
        Select best token from each group of consecutive windows.

        Args:
            tokens: shape ``(n_windows,)`` or ``(n_windows, latent_dim)``
            original_windows: shape ``(n_windows, ...)``
            reconstructions: shape ``(n_windows, ...)`` – same shape as
                ``original_windows``

        Returns:
            Collapsed tokens with shape ``(n_groups, ...)``
        """
        indices = self._best_per_group(original_windows, reconstructions)
        return tokens[indices]

    def collapse_with_original_windows(
        self,
        tokens: NDArray,
        original_windows: NDArray,
        reconstructions: NDArray,
    ) -> tuple[NDArray, NDArray]:
        """Same as :meth:`collapse` but also returns the chosen original windows."""
        indices = self._best_per_group(original_windows, reconstructions)
        return tokens[indices], original_windows[indices]

    # ── internals ────────────────────────────────────────────────────────

    def _per_window_error(
        self, originals: NDArray, reconstructions: NDArray
    ) -> NDArray:
        """Per-window loss, using the same criterion as the model."""
        return self._loss_fn(originals, reconstructions)

    def _best_per_group(
        self, originals: NDArray, reconstructions: NDArray
    ) -> NDArray:
        """Return the global indices of the best window in each group."""
        errors = self._per_window_error(originals, reconstructions)
        return _best_indices_per_group(errors, self.group_size)


# ── standalone helpers ────────────────────────────────────────────────


def _best_indices_per_group(errors: NDArray, group_size: int) -> NDArray:
    """Return the global indices of the element with lowest error in each group."""
    n = len(errors)
    n_groups = n // group_size

    if n_groups == 0:
        return np.array([int(np.argmin(errors))])

    indices = np.empty(n_groups, dtype=np.intp)
    for g in range(n_groups):
        start = g * group_size
        end = start + group_size
        indices[g] = start + int(np.argmin(errors[start:end]))
    return indices


def collapse_from_errors(
    tokens: NDArray,
    errors: NDArray,
    group_size: int,
) -> NDArray:
    """
    Select the best token from each group using pre-computed per-window errors.

    This is the "offline" counterpart to :class:`TokenCollapser` — it works
    on errors that were already computed and stored to disk, so the original
    windows and reconstructions are not needed.
    """
    if group_size <= 1:
        return tokens.copy()
    return tokens[_best_indices_per_group(errors, group_size)]
