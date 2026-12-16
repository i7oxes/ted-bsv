from importlib.metadata import version


def package_versions() -> dict[str, str]:
    return {key: version(key) for key in ("numpy", "scipy", "torch", "omegaconf")}
