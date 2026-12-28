# common setup for run.sh and first_run.sh
# Adapted from viam-modules/viam-isaac-sim (Apache-2.0); modified for MuJoCo.

# keep the venv in module data so it survives hot reloads
if [ -n "${VIAM_MODULE_DATA:-}" ]; then
	export UV_PROJECT_ENVIRONMENT="$VIAM_MODULE_DATA/venv"
fi

# Viam's hosted simulation ships an image with uv's cache already filled. Without this, uv still asks GitHub about
# the dependency that is a GitHub archive, so the module could not start while GitHub is unreachable. Frozen, uv
# installs exactly what uv.lock names and asks nothing. Only set there: elsewhere uv keeps checking the lock file.
if [ -n "${VIAM_SIM_SANDBOX:-}" ]; then
	export UV_FROZEN=1
fi

export PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >& /dev/null; then
	curl -LsSf https://astral.sh/uv/install.sh | sh
fi
