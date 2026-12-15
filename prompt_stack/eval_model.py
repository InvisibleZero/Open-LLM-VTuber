"""Read the installed identity and numerical sampling defaults of a local model."""

import json
import urllib.request


_SAMPLING_KEYS = {
    "top_k",
    "top_p",
    "min_p",
    "seed",
    "temperature",
    "num_predict",
    "num_ctx",
    "repeat_penalty",
    "repeat_last_n",
    "presence_penalty",
    "frequency_penalty",
    "mirostat",
    "mirostat_eta",
    "mirostat_tau",
    "typical_p",
    "tfs_z",
}


def _ollama_json(path, payload=None):
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/" + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(request, timeout=10) as response:
        return json.load(response)


def installed_model_digest(model):
    for entry in _ollama_json("tags")["models"]:
        if entry.get("name") == model and entry.get("digest"):
            return entry["digest"]
    raise ValueError("包绑定的 Ollama 模型标签不可用")


def installed_sampling_defaults(model):
    params = _ollama_json("show", {"model": model}).get("parameters", "")
    out = {}
    for line in params.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in _SAMPLING_KEYS:
            key, value = fields
            out[key] = float(value)
    return out
