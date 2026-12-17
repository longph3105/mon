"""Concrete datasets, each a short ``FolderDataset`` declaration.

One module per upstream dataset family, named after its id (``lol``: ``lol_v1``, ``lol_v2_real``;
``mot``: ``mot16``, ``mot17``, ``mot20``; ``exdark``: ``exdark``), never by task: a dataset's tasks are its
``register_dataset(..., tasks=...)`` tags, and ``DATASETS.names(tasks=...)`` lists them. Shared
layouts live in ``mon.data.dataset``; shared label definitions in their family's module
(``cityscapes``).

Imported automatically on the first ``DATASETS`` lookup; import each dataset module here so it
registers itself.
"""

__all__: list[str] = []

from mon.data.zoo import (  # noqa: F401
<<<<<<< Updated upstream
    bdd100k, bmd_45, cifar, cityscapes, coco, crowdhuman, darkface, dronecrowd, dronergbt, exdark, fisheye8k, gopro,
    haze, hcmaicity, indraeye, lcdp, llvip, lol, lol_blur, loli_street, lsrw, lvis, mit_5k, mnist, mot, msec,
    nightcity, ntire, rain13k, realblur, reside, sice, snow100k, testkit, traffic_cam, ua_detrac, uavdt, uhd_ll,
    unpaired_lol, visdrone, weather, widerface, widerperson, ydld,
=======
    bdd100k, bmd_45, cifar, cityscapes, coco, darkface, dronecrowd, dronergbt, exdark, fisheye8k, gopro, haze,
    hcmaicity, imagenet, indraeye, lcdp, llvip, lol, lol_blur, loli_street, lsrw, lvis, mit_5k, mnist, mot, msec,
    nightcity, ntire, rain13k, realblur, reside, sice, snow100k, testkit, traffic_cam, ua_detrac, uavdt, uhd_ll,
    unpaired_lol, visdrone, weather, widerface, ydld,
>>>>>>> Stashed changes
)
