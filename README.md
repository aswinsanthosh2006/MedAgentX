# MedAgent-X — Multi-Agent Framework for 3D Breast Tumor Segmentation

> **Target Workspace:** `E:\Medagentx`  
> **Target Hardware:** Consumer Edge Device (NVIDIA GeForce RTX 3050 Laptop GPU, 6GB VRAM, Windows 11)  
> **Target Completion Date:** Monday, 12 October 2026  

MedAgent-X is an inference-first, resource-aware multi-agent software framework designed for 3D breast tumor segmentation on Dynamic Contrast-Enhanced MRI (DCE-MRI) volumes.

---

## 📚 Project Documentation

- 📋 **[Implementation Status Log](file:///E:/Medagentx/outputs/logs/implementation_status.md):** Current source of truth for audited workspace status and deliverables.
- 📐 **[Revised Implementation Plan](file:///E:/Medagentx/docs/REVISED_IMPLEMENTATION_PLAN.md):** Detailed stage-by-stage priority roadmap and completion criteria.
- 🧠 **[Technical Decisions & Rationale](file:///E:/Medagentx/docs/TECHNICAL_DECISIONS.md):** Architectural policies, model specifications, preprocessing standards, and clinical boundaries.

---

## 🏗️ Architecture Layout

```
E:\Medagentx\
├── .venv/                      # Python 3.11 Virtual Environment
├── data/
│   ├── raw/                    # Synthetic & MAMA-MIA DCE-MRI volumes
│   ├── processed/              # Verified preprocessed volumes
│   └── predictions/            # Generated 3D NIfTI predictions
├── models/
│   └── nnunet/                 # Pretrained nnU-Net checkpoints (Folds 0-4)
├── src/                        # Core MedAgent-X multi-agent components
├── tests/                      # Unit & integration verification tests
├── outputs/
│   ├── figures/                # Tri-planar overlays & visualizations
│   ├── metrics/                # Evaluation JSON outputs (Dice, IoU, Volume)
│   ├── logs/                   # Implementation status & runtime logs
│   └── reports/                # AI-assisted technical reports
├── docs/                       # Technical specifications & decisions
├── scripts/                    # Dataset download & inspection scripts
├── run_pipeline.py             # CLI Entrypoint (Pending)
├── requirements_phase1.txt     # Dependency specifications
└── README.md                   # Project summary
```

---

## ⚡ Quick Start Verification

1. **Inspect System Environment & Status Log**:
   Check `outputs/logs/implementation_status.md` for current verified runtime state and blockers.

2. **Run Synthetic Data Verification Test**:
   ```bash
   python tests/create_synthetic_mri.py
   ```
   *Generates synthetic 3D MRI volume (`data/raw/synthetic_mri.nii.gz`) and mask (`data/raw/synthetic_gt.nii.gz`).*

---

## ⚠️ Disclaimer
MedAgent-X is an **AI-assisted technical research prototype** developed for engineering demonstration and validation on consumer edge hardware. It is **not** intended for autonomous clinical diagnosis or treatment planning.
