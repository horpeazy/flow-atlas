"""Identify the OpenAI embedding model used to build a Chroma collection."""


def collection_embedding_model(collection) -> str | None:
    metadata = getattr(collection, "metadata", None)
    metadata_model = metadata.get("embedding_model") if isinstance(metadata, dict) else None

    configuration = getattr(collection, "configuration_json", None)
    embedding_function = configuration.get("embedding_function") if isinstance(configuration, dict) else None
    config_model = None
    if isinstance(embedding_function, dict) and embedding_function.get("name") == "openai":
        config = embedding_function.get("config")
        if isinstance(config, dict):
            config_model = config.get("model_name")

    if metadata_model and config_model and metadata_model != config_model:
        raise ValueError(
            f"Collection embedding model metadata ({metadata_model}) conflicts with "
            f"Chroma configuration ({config_model})"
        )
    model = metadata_model or config_model
    return model if isinstance(model, str) and model.strip() else None
