# One-time setup: Python deps + robot models (Franka Panda, RB-Y1) from google-deepmind/mujoco_menagerie
python -m pip install -r requirements.txt
$dst = Join-Path $PSScriptRoot "assets\mujoco_menagerie"
if (-not (Test-Path (Join-Path $dst ".git"))) {
    New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "assets") | Out-Null
    git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git $dst
}
git -C $dst sparse-checkout set franka_emika_panda rainbow_robotics_rby1
Write-Host "Setup complete. Try: python run_demo.py (v1) or python run_mobile.py (v2)"
Write-Host "Optional ML extras (BC insertion policy, VLM planner): python -m pip install -r requirements-ml.txt"
