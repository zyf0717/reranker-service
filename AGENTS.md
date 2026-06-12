# Repo Instructions

- Keep this repo standalone; do not couple it to llama.cpp launch profiles, vector stores, or application prompt orchestration.
- Do not commit downloaded model weights, caches, `.env`, or local virtual environments.
- Keep ROCm/PyTorch installation documented separately from normal Python dependencies.
- Tests must not require GPU access or model downloads by default.
