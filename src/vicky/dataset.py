from typing import Any, Protocol

import attrs
import numpy as np
import numpy.typing as npt


@attrs.define(frozen=True)
class SampleMeta:
    sample_id: str
    dataset_name: str
    split: str
    channel: str | None = None
    load_condition: str | None = None
    run_id: int | None = None
    label: str | int | None = None


@attrs.define(frozen=True)
class SignalSample:
    meta: SampleMeta
    values: npt.NDArray[np.float32]


class DatasetAdapter(Protocol):
    @property
    def dataset_name(self) -> str: ...

    def list_samples(self) -> list[SampleMeta]: ...

    def load_signal(
        self, sample_id: str, channel: str | None = None, normalize: bool = True
    ) -> npt.NDArray[np.float32]: ...

    def build_split(self) -> dict[str, list[str]]: ...

    def get_labels(self) -> dict[str, Any]: ...
