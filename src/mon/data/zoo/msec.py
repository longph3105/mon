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
against another expert (the same 5,905 inputs).

Warning:
    Every scene is a FiveK photo, and ``mit_5k`` splits FiveK differently: 692 ``msec`` train scenes are
    in ``mit_5k`` test and 822 ``msec`` test scenes in ``mit_5k`` train. Never evaluate a model trained
    on one of them on the other's test split. The five exposures of a scene share a target, so never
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
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, paired_layout, register_dataset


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
