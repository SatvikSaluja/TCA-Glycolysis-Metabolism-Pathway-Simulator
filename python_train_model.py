"""
train_model.py — Standalone GNN training script for the Cell Digital Twin.

Run this once before starting the server, so `main.py` boots instantly by
loading pre-trained weights instead of training on first request.

Usage:
    python train_model.py
"""
import os
import time

import gnn_model as gnn


def main():
    if not gnn.TORCH_AVAILABLE:
        raise SystemExit(
            "PyTorch is not installed. Run:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )
    if not gnn.TG_AVAILABLE:
        raise SystemExit(
            "torch_geometric is not installed. Run:\n"
            "  pip install torch_geometric"
        )

    print(f"Reactions:   {gnn.N_RXNS}")
    print(f"Metabolites: {gnn.N_METS}")
    print(f"Graph nodes: {gnn.N_NODES}")
    print(f"Conservation null-space dimension: {gnn.NULLITY}")
    print(f"Model will be saved to: {gnn.MODEL_PATH}")
    print("-" * 60)

    if os.path.exists(gnn.MODEL_PATH):
        resp = input(
            f"A trained model already exists at {gnn.MODEL_PATH}. "
            "Retrain and overwrite it? [y/N] "
        ).strip().lower()
        if resp != "y":
            print("Aborted — keeping existing weights.")
            return

    t0 = time.time()
    gnn._train_model()
    dt = time.time() - t0

    print("-" * 60)
    print(f"Done in {dt:.1f}s.")
    print(f"Weights saved to: {gnn.MODEL_PATH}")
    print(f"EWC anchor ready: {gnn._ewc is not None}")

    # Quick sanity check: run one prediction through the freshly trained model
    result = gnn.predict(glucose=8.0, oxygen=0.21, enzyme=1.0, temp=37.0)
    print("\nSanity-check prediction (glucose=8, oxygen=0.21, enzyme=1, temp=37):")
    print(f"  model:   {result['model']}")
    print(f"  ATP:     {result['atp']:.3f}")
    print(f"  warburg: {result['warburg']}")


if __name__ == "__main__":
    main()