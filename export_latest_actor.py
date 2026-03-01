from __future__ import annotations
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CKPT_ROOT = ROOT / "checkpoints"

# Cherche tous les actor.pt de PPO (dans ppo_learner/actor.pt)
actors = list(CKPT_ROOT.glob("**/ppo_learner/actor.pt"))
if not actors:
    raise SystemExit(f"Aucun actor.pt trouvé sous: {CKPT_ROOT}")

latest = max(actors, key=lambda p: p.stat().st_mtime)
print("Dernier actor:", latest)

# Destination: dans un dossier "deploy" (simple)
deploy_dir = ROOT / "deploy"
deploy_dir.mkdir(exist_ok=True)
dst = deploy_dir / "actor.pt"
shutil.copy2(latest, dst)
print("Copié vers:", dst)