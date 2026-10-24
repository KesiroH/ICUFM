# EHRFM MIMIC336 supplement — private archive

This repository privately mirrors the exact local source/configuration ZIP assembled on 2026-10-23. It is an archive mirror, not a public software release or an unpacked source-code Git history.

- Base archive version: 1.0.0
- Local revision: `mimic336-supplement-20261023`
- Archive: `EHRFM_v1.0.0_mimic336_supplement_20261023.zip`
- SHA-256: `97a8b9d7906f000cc7f31a048ef88239b4ed23f8794ea7bdc539005ba9ce566c`
- Archive size: 305,819 bytes; 121 source/configuration/documentation members

The ZIP preserves the October EHRFM baseline and the separately identified MIMIC336 matching/filter/cache/pretraining source extraction. It includes source manifests, integration documentation, dependencies and synthetic tests. Unpack it and read `EHRFM_v1.0.0/README.md`, `docs/MIMIC336_INTEGRATION.md`, `docs/OPEN_ITEMS.md` and `LICENSE_STATUS.md` before use.

The two pretraining source lineages are not silently substituted: the main study workflow uses seed 67736 and explicit shared patient partitions; the supplied standalone runner uses seed 3407 and a different partition/cache contract. The full official-MIMIC-table-to-336-hour producer remains missing. Source integrity and synthetic checks do not establish complete clinical reproduction or authenticate the paper's final results.

No clinical source data, patient-level derivatives, matching lists/signatures, model weights, caches, logs or experimental result files are included. Access to source databases and hospital data must be obtained separately. The baseline license is provisional and rights for the added component require author confirmation; this mirror does not resolve those permissions. No license, tag, release or public access is established by this upload.

`ARCHIVE_MANIFEST.json` records the exact ZIP identity. The ZIP itself is unchanged; the repository README and manifest are mirror metadata only.
