# CRL exploration and depth scaling

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# Print the baseline and LBS+DISCOVER commands (no training).
python run.py --task ant
python run.py --task humanoid

# Train online D64 collectors first, then other depths, then frozen-data learners.
python run.py --task ant --methods baseline lbs_discover --depths 64 32 16 8 4 --mode both --execute
python run.py --task humanoid --methods baseline lbs_discover --depths 64 32 16 8 4 --mode both --execute

# DISCOVER-only reference conditions.
python run.py --task ant --methods discover --mode both --execute
python run.py --task humanoid --methods discover --mode both --execute

# One condition, or recovery of interrupted conditions.
python run.py --task humanoid --methods lbs_discover --depths 64 --mode online --execute
python run.py --task humanoid --methods lbs_discover --mode both --execute --resume

# Optional W&B logging; authenticate using your own environment.
wandb login
python run.py --task ant --execute --track --wandb-entity YOUR_ENTITY --wandb-project YOUR_PROJECT
```

```bash
# Load completed histories: mean/std of the five highest evaluation scores.
python results.py --root runs/reproduction --output results/scores.csv

# Retrieve your own run directory from a training server.
scp -r USER@HOST:/PATH/TO/crl-exploration-scaling/runs/reproduction ./runs/
python results.py --root runs/reproduction --output results/scores.csv
```
