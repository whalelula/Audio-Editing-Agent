# Model clients

`EngineManager` connects to services selected by `model_services.enabled`. Model calls return new assets and metadata. The caller chooses which assets enter the playlist. SAM separation returns a matched target and residual from the same candidate.

- [Local setup and weights](../../docs/installation.md)
- [Starting local services or connecting to remote services](../../docs/model-services.md)
- [Checking real inference](../../docs/model-validation.md)

Model IDs, accepted settings and available operations are defined in [registry.py](registry.py). The Python client API is in [clients.py](clients.py).
