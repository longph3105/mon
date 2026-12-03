"""Training recipes: a model's step, loss, init, and official defaults.

A model module defines one ``TrainRecipe`` per trainable model and names it in the model's
``MODELS`` entry (``train="module:RECIPE"``); ``mon.runners.trainer`` runs the generic loop
around it. The recipe's ``defaults`` reproduce the official training script and sit under
the user's config: every key stays overridable.

Most recipes use one optimizer over every parameter. A recipe with several optimizers names
them in ``optimizers`` (each over some submodules; built from the config's ``optimizer``, with
``per_optimizer`` overrides) and picks the ones that update at each step with ``schedule``:
one (SCI++ alternates) or several, updated in order on the same batch (Zero-LEINR's branches,
then its denoiser on the updated branches' output). Each update has its own forward pass, with
only that group's parameters requiring grad. The step is either one function returning
``loss_<name>`` for every optimizer, or one function per optimizer (``step={name: fn}``)
returning its own ``loss``.
"""

__all__ = [
    "StepFn",
    "StepOutput",
    "TrainRecipe",
]

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from torch import Tensor, nn

type StepOutput = dict[str, Tensor]
"""``{"loss": scalar to backpropagate, <term>: scalar, …}``; every value is logged (detached)."""

type StepFn = Callable[[nn.Module, nn.Module, dict[str, Any]], StepOutput]
"""``(model, loss, batch) -> StepOutput``."""


@dataclass(frozen=True)
class TrainRecipe:
    """One model's training definition.

    Attributes:
        loss: Builds the loss module (moved to the training device by the runner).
        step: ``(model, loss, batch) -> StepOutput`` for one training batch; ``batch`` is the
            collated dict (``"image"``, optional ``"target"``, ``"meta"``), already on the device,
            plus ``"epoch"`` (0-based) and ``"epochs"`` (absent in the batch-size probe).
            With ``optimizers``, also ``{name: step}``: each returns its optimizer's ``loss``.
            The model is in train mode (eval mode after ``eval_mode_after`` epochs, when the config
            sets it); the runner does backward, clipping, and the optimizer step.
        init: Applied to a freshly built model (training from scratch) after seeding, when the
            official script re-initializes parts the constructor doesn't; ``None``: constructor init.
        defaults: ``TrainConfig`` values of the official recipe (``optimizer``, ``epochs``,
            ``batch_size``, ``resize``, ``grad_clip``, ``seed``, …), applied under the user's config.
        source: The official script these follow, for the record.
        notes: Known differences from the official script.
        optimizers: ``{name: (submodule attribute, …)}``: one optimizer per entry over those
            submodules' parameters (disjoint); ``None``: one optimizer over all parameters.
        schedule: With ``optimizers``: ``(step) -> name`` of the optimizer that updates at this
            1-based global step, a tuple of names updated in that order on the same batch, or
            ``None`` for a step that updates nothing (the batch is consumed without a forward
            pass). A single step function then returns ``loss_<name>`` for every optimizer; the
            scheduled one is backpropagated. The logged ``loss`` is the sum over the step's updates.
    """

    loss      : Callable[[], nn.Module]
    step      : StepFn | Mapping[str, StepFn]
    init      : Callable[[nn.Module], None] | None = None
    defaults  : Mapping[str, Any] = field(default_factory=dict)
    source    : str = ""
    notes     : str = ""
    optimizers: Mapping[str, tuple[str, ...]] | None = None
    schedule  : Callable[[int], str | tuple[str, ...] | None] | None = None

    def __post_init__(self) -> None:
        if (self.optimizers is None) != (self.schedule is None):
            raise ValueError("TrainRecipe: optimizers and schedule go together")
        if self.optimizers is not None:
            parts = [p for group in self.optimizers.values() for p in group]
            if not self.optimizers or not all(self.optimizers.values()) or len(parts) != len(set(parts)):
                raise ValueError(
                    f"TrainRecipe.optimizers must be non-empty, disjoint groups, got {dict(self.optimizers)}",
                )
        if isinstance(self.step, Mapping) and (self.optimizers is None or set(self.step) != set(self.optimizers)):
            raise ValueError("TrainRecipe.step as a mapping needs one step per optimizer in optimizers")
