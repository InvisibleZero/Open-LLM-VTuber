# config_manager/utils.py
import os
import re
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin

import chardet
import yaml
from loguru import logger
from pydantic import BaseModel, ValidationError

from .main import Config

T = TypeVar("T", bound=BaseModel)


def read_yaml(config_path: str) -> dict[str, Any]:
    """
    Read the specified YAML configuration file with environment variable substitution
    and guess encoding. Return the configuration data as a dictionary.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration data as a dictionary.

    Raises:
        FileNotFoundError: If the configuration file is not found.
        IOError: If the configuration file cannot be read.
    """

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    content = load_text_file_with_guess_encoding(config_path)
    if not content:
        raise OSError(f"Failed to read configuration file: {config_path}")

    # Replace environment variables
    pattern = re.compile(r"\$\{(\w+)\}")

    def replacer(match):
        env_var = match.group(1)
        return os.getenv(env_var, match.group(0))

    content = pattern.sub(replacer, content)

    try:
        return yaml.safe_load(content)
    except yaml.YAMLError as e:
        # YAML parser messages and mark snippets can contain the original input.
        mark = getattr(e, "problem_mark", None)
        if mark is None:
            logger.critical("Error parsing YAML ({})", type(e).__name__)
        else:
            logger.critical(
                "Error parsing YAML ({}) at line {}, column {}",
                type(e).__name__,
                mark.line + 1,
                mark.column + 1,
            )
        raise


def _safe_config_path(location: tuple[str | int, ...]) -> str:
    """Keep schema field names, not the user-supplied keys of free-form maps."""
    annotation = Config
    path = []
    for part in location:
        if isinstance(part, int):
            sequence = next(
                (
                    model
                    for model in (annotation, *get_args(annotation))
                    if get_origin(model) in (list, tuple)
                ),
                None,
            )
            if sequence is None:
                break
            path.append(str(part))
            annotation = next(iter(get_args(sequence)), None)
            continue
        candidates = (annotation, *get_args(annotation))
        field = next(
            (
                field
                for model in candidates
                for name, field in getattr(model, "model_fields", {}).items()
                if part == name or part == field.alias
            ),
            None,
        )
        if field is None:
            break
        path.append(part)
        annotation = field.annotation
    return ".".join(path) or "<root>"


def validate_config(config_data: dict) -> Config:
    """
    Validate configuration data against the Config model.

    Args:
        config_data: Configuration data to validate.

    Returns:
        Validated Config object.

    Raises:
        ValidationError: If the configuration fails validation.
    """
    try:
        return Config.model_validate(config_data)
    except ValidationError as e:
        for error in e.errors(
            include_input=False, include_context=False, include_url=False
        ):
            logger.critical(
                "Error validating configuration at {} ({})",
                _safe_config_path(error["loc"]),
                error["type"],
            )
        raise


def load_text_file_with_guess_encoding(file_path: str) -> str | None:
    """
    Load a text file with guessed encoding.

    Parameters:
    - file_path (str): The path to the text file.

    Returns:
    - str: The content of the text file or None if an error occurred.
    """
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "ascii", "cp936"]

    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
    # If common encodings fail, try chardet to guess the encoding
    try:
        with open(file_path, "rb") as file:
            raw_data = file.read()
        detected = chardet.detect(raw_data)
        if detected["encoding"]:
            return raw_data.decode(detected["encoding"])
    except Exception as e:
        logger.error("Error detecting config file encoding ({})", type(e).__name__)
    return None


def save_config(config: BaseModel, config_path: str | Path):
    """
    Saves a Pydantic model to a YAML configuration file.

    Args:
        config: The Pydantic model to save.
        config_path: Path to the YAML configuration file.
    """
    config_file = Path(config_path)
    config_data = config.model_dump(
        by_alias=True, exclude_unset=True, exclude_none=True
    )

    try:
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f, allow_unicode=True)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error writing YAML file: {e}")


def scan_config_alts_directory(config_alts_dir: str) -> list[dict]:
    """
    Scan the config_alts directory and return a list of config information.
    Each config info contains the filename and its display name from the config.

    Parameters:
    - config_alts_dir (str): The path to the config_alts directory.

    Returns:
    - list[dict]: A list of dicts containing config info:
        - filename: The actual config file name
        - name: Display name from config, falls back to filename if not specified
    """
    config_files = []

    # Add default config first
    default_config = read_yaml("conf.yaml")
    config_files.append(
        {
            "filename": "conf.yaml",
            "name": default_config.get("character_config", {}).get(
                "conf_name", "conf.yaml"
            )
            if default_config
            else "conf.yaml",
        }
    )

    # Scan other configs
    for root, _, files in os.walk(config_alts_dir):
        for file in files:
            if file.endswith(".yaml"):
                config: dict = read_yaml(os.path.join(root, file))
                config_files.append(
                    {
                        "filename": file,
                        "name": config.get("character_config", {}).get(
                            "conf_name", file
                        )
                        if config
                        else file,
                    }
                )
    logger.debug("Found {} config files", len(config_files))
    return config_files


def scan_bg_directory() -> list[str]:
    bg_files = []
    bg_dir = "backgrounds"
    for root, _, files in os.walk(bg_dir):
        for file in files:
            if file.endswith((".jpg", ".jpeg", ".png", ".gif")):
                bg_files.append(file)
    return bg_files
