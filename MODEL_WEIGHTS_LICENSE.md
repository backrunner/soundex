# Model weight licensing

SoundEx has no official pretrained weight release at present (models are
currently in training). Running the constructors initializes model parameters
locally.

SoundEx uses two separate weight release tracks depending on training-data
provenance:

1. **Apache-2.0 Commercial-Eligible Track:** Official weights trained solely on
   commercially cleared audio are intended for release under the
   [Apache License, Version 2.0](LICENSE).
2. **Non-Commercial Research Track:** Research weights trained or distilled with
   academic or non-commercial audio corpora are governed by
   [`SoundEx-NC-Research-1.0`](legal/NC_RESEARCH_WEIGHTS_LICENSE.md) and are
   never distributed as Apache-2.0 commercial weight releases.

An official release on either track must identify each artifact by filename and
SHA-256 in its model card, specify its license, and include the applicable
notices and credits. Refer to the documents distributed with that exact artifact.

The source code license does not assign a license to an unpublished checkpoint,
a third-party model, or any underlying recording. An unofficial file with a
matching architecture or name does not establish its origin or permissions.

This policy describes how to identify official releases. It adds no conditions
to the Apache License. See the [licensing overview](legal/LICENSING.md).
