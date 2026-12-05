# AGENT GUIDELINES

## General
1. Avoid excessive defensive coding; keep the code as concise, readable, and maintainable as possible.
2. Do not modify `AGENTS.md` or `README.md` without my explicit permission.
3. Do not create, modify, or commit git history without my explicit permission.
4. Record significant changes in `CHANGELOG.md` for future reference, while keeping the file as concise as possible.
5. If you want to download packages in local computer, please use `proxy_on` to enable proxy, which can significantly increase download speeds.

## Server Instructions
- **Connection:** `ssh zju3090`
- **Docker Environment:** Run `chenlong` on the server to enter the corresponding Docker container.
- **Project Path:** Project code is located in the corresponding subdirectory under `/data/hdd6t/chenlong/home/task_wam`.

**Prohibited Actions:**
1. Do not stop running processes on the server without authorization.
2. Do not modify any code or files outside `/data/hdd6t/chenlong/home` without my permission.
3. Do not upload local private keys or other sensitive information to the server.

## Project Instructions
1. Use `uv` for environment management instead of `conda`.