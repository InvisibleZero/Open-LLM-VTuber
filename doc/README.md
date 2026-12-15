For full documentation, please visit our [documentation site](https://open-llm-vtuber.github.io/) or view the [source repository](https://github.com/Open-LLM-VTuber/open-llm-vtuber.github.io).

**Project handoff.** Before starting any task, read the current baseline status and the shared agent instructions. [BASELINE_STATUS.md](../BASELINE_STATUS.md) · [AGENTS.md](../AGENTS.md)

## Local credentials and control panel status

- Keep `mcp_servers.json` local and untracked. If you use MCP in Docker, supply the file in the configuration volume mounted at `/app/conf`; the startup script uses it at runtime, not at build time. Populate the frontend submodule before building the image; Git metadata is excluded from the build context.
- `GET /api/state` reports `conf["live.sessdata_configured"]` as a boolean and never returns `conf["live.sessdata"]`. `POST /api/save` with `__kind: "live"` can still set `live.sessdata`. Omit it to keep the current value or send an empty string to clear it. Restart the bridge after saving to apply the change.
- The ignore rules do not clean up previously committed files, Docker images or event logs. Revoke or rotate any credentials that may have been exposed and handle existing copies according to your retention policy.

> **Note:**  
> The `sample_conf` directory contains legacy sample configuration files for running various models with sherpa-onnx. These files are deprecated and will be removed after we extract the relevant sherpa-onnx information.