# Prototype architecture

`backend.main` validates request types and size limits, routes PDF bytes through `pypdf`, then calls `OpenNyAIService`. The service adapts OpenNyAI's public `Pipeline` and `Data` interfaces and exposes its sentence annotations and summary without fabricating legal metadata. `AnalysisResponse` reserves separate entity and annotation fields for later indexing and explanation work.

The next retrieval layer should keep stable judgment identifiers, exact source spans, normalization provenance, and citation verification states. Similarity and graph explanations must be traceable to those records. There is intentionally no graph or citation fixture in this prototype.
