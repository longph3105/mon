"""MSEC: Afifi et al.'s exposure-errors dataset, MIT-Adobe FiveK raws rendered at five exposures.

Each scene is one FiveK raw rendered at relative EVs −1.5, −1, 0, +1 and +1.5 (under- and overexposed
inputs) with Expert C's rendering as the target; the test set also has the other four experts' renderings,
as upstream scores against each expert. 8-bit sRGB JPEG, long side about 900–1300 px, inputs and targets
of a scene the same size. Stored in the multi-exposure layout (workspace ``data/rules/datasets.md``):
``<split>/images/<scene>/<k>.JPG`` with ``<k>`` 1–5 for EV −1.5 … +1.5 (``_N1.5``, ``_N1``, ``_0``,
``_P1``, ``_P1.5`` upstream), ``<split>/targets/<scene>.jpg`` (Expert C), and
``test/targets_{a,b,d,e}/<scene>.jpg``. ``<scene>`` is the FiveK name (``a0001-jmac_DSC1459``).

One sample per exposure, ``{"image", "target", "meta"}``, with ``meta.stem`` = ``"<scene>/<k>"``.
``msec`` uses Expert C's targets in every split; ``msec_expert_{a,b,d,e}`` are its test split scored
against another expert (the same 5,905 inputs). ``msec_pairs`` gives one sample per scene instead: two of
its exposures and two of another scene's, drawn at each read (UEC's training data).

Warning:
    Every scene is a FiveK photo, and ``mit_5k`` splits FiveK differently: 692 ``msec`` train scenes are
    in ``mit_5k`` test and 822 ``msec`` test scenes in ``mit_5k`` train. Never evaluate a model trained
    on one of them on the other's test split. ``fivek_dark`` train has 1,055 ``msec`` test scenes and ``fivek_lite``
    train 706 (``msec`` train holds none of ``fivek_lite`` test). The five exposures of a scene share a target, so never
    re-split randomly by image. Upstream reports test scores per expert; the ``msec_expert_*`` variants
    reuse ``msec``'s test inputs: never count them as separate test sets.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {"msec", "msec_expert_a", "msec_expert_e"} <= set(DATASETS.names(tasks=Task.LLE))
    True
    >>> MSEC.splits() == {Split.TRAIN, Split.VAL, Split.TEST}, MSECExpertA.splits() == {Split.TEST}
    (True, True)
    >>> MSEC.pair_key("target", "a0001-jmac_DSC1459/3")
    'a0001-jmac_DSC1459'
    >>> ds = DATASETS.build("msec", "test")  # needs DATA_DIR  # doctest: +SKIP
    >>> len(ds), ds[0]["meta"].stem          # doctest: +SKIP
    (5905, 'a0016-jmac_MG_0795/1')

References:
    - Afifi, Derpanis, Ommer, Brown, "Learning Multi-Scale Photo Exposure Correction", CVPR 2021.
      https://arxiv.org/abs/2003.11596, https://github.com/mahmoudnafifi/Exposure_Correction
      (license follows MIT-Adobe FiveK). Built by ``make_msec.sh`` inside the dataset folder.
"""

__all__ = [
    "MSEC",
    "MSECExpertA",
    "MSECExpertB",
    "MSECExpertD",
    "MSECExpertE",
    "MSECPairs",
]

import torch

from mon.core.enums import Split, Task
from mon.core.path import Path
from mon.core.size import Size
from mon.core.utils import ReadOnlyDict
from mon.data.dataset import FolderDataset, Modality, paired_layout, register_dataset
from mon.data.io import read_image
from mon.data.structures import Sample, SampleMeta


@register_dataset("msec", tasks={Task.LLE})
class MSEC(FolderDataset):
    """MSEC: 3,535 train / 150 val / 1,181 test scenes, five exposures each (17,675 / 750 / 5,905 inputs).

    Targets are Expert C's renderings in every split.
    """

    folder = "msec"
    layout = paired_layout("train", "val", "test")

    @classmethod
    def pair_key(cls, modality: str, key: str) -> str:
        """Exposure ``"<scene>/<k>"`` → target ``"<scene>"``."""
        return key.split("/", 1)[0] if modality == "target" else key


def _expert_layout(expert: str) -> dict[Split, dict[str, Modality]]:
    return {Split.TEST: {"image": Modality("test/images"), "target": Modality(f"test/targets_{expert}")}}


@register_dataset("msec_expert_a", tasks={Task.LLE})
class MSECExpertA(MSEC):
    """MSEC test (5,905 inputs) with Expert A's renderings as targets."""

    layout = _expert_layout("a")


@register_dataset("msec_expert_b", tasks={Task.LLE})
class MSECExpertB(MSEC):
    """MSEC test (5,905 inputs) with Expert B's renderings as targets."""

    layout = _expert_layout("b")


@register_dataset("msec_expert_d", tasks={Task.LLE})
class MSECExpertD(MSEC):
    """MSEC test (5,905 inputs) with Expert D's renderings as targets."""

    layout = _expert_layout("d")


@register_dataset("msec_expert_e", tasks={Task.LLE})
class MSECExpertE(MSEC):
    """MSEC test (5,905 inputs) with Expert E's renderings as targets."""

    layout = _expert_layout("e")


_EXPOSURES = 5


@register_dataset("msec_pairs", tasks={Task.LLE})
class MSECPairs(FolderDataset):
    """MSEC scenes as exposure pairs, for training without retouched targets (UEC).

    One sample per scene (3,535 train / 150 val / 1,181 test), drawn anew at every read, as UEC's
    ``ExposureDataset``: two exposure indices ``i < j`` with ``i ~ U{1..4}``, ``j ~ U{i+1..5}``, in random order,
    as ``image`` and ``target``; then another scene, drawn uniformly, and two of its exposures drawn the same way,
    the darker as ``ref_dark`` and the brighter as ``ref_bright``. Experts' targets are not read. Draws use
    torch's generator (seeded per ``DataLoader`` worker). ``meta.stem`` is ``"<scene>/<k>"`` of ``image``.
    """

    folder = "msec"
    layout = {s: {"target": Modality(f"{s.value}/targets")} for s in (Split.TRAIN, Split.VAL, Split.TEST)}

    def _exposure(self, scene: str, k: int) -> Path:
        return self.root / self.split.value / "images" / scene / f"{k}.JPG"

    @staticmethod
    def _pair() -> tuple[int, int]:
        i = int(torch.randint(1, _EXPOSURES, ()))
        return i, int(torch.randint(i + 1, _EXPOSURES + 1, ()))

    def __getitem__(self, index: int) -> Sample:
        scene = self._items[index][0]
        i, j = self._pair()
        if torch.rand(()) < 0.5:
            i, j = j, i
        other = int(torch.randint(len(self) - 1, ()))
        other += other >= index  # any scene but this one
        other_scene = self._items[other][0]
        d, b = self._pair()
        paths = {"image": self._exposure(scene, i), "target": self._exposure(scene, j),
                 "ref_dark": self._exposure(other_scene, d), "ref_bright": self._exposure(other_scene, b)}
        sample: Sample = {k: read_image(p, "rgb") for k, p in paths.items()}
        sample["meta"] = SampleMeta(index=index, stem=f"{scene}/{i}", split=self.split, paths=ReadOnlyDict(paths),
                                    orig_size=Size.from_shape(sample["image"]))
        return self.transform(sample) if self.transform is not None else sample
