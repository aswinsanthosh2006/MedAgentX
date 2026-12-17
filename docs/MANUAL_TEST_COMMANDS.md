# MedAgent-X: Manual Test Commands
This document contains the exact PowerShell commands needed to execute the MedAgent-X demonstrations and tests. **Run all commands from the project root (`E:\Medagentx`).**

## 1. Real Inference Demonstration (Monday Demo)
This script runs the actual nnU-Net model on a real MAMA-MIA case (DUKE_001) and generates a before/after visualization.

```powershell
& ".\.venv\Scripts\python.exe" ".\scripts\run_real_inference_demo.py"
```
**Expected Output:**
- Predictions saved to `outputs/real_inference/DUKE_001/`
- Hardware telemetry logged to `inference_report.json`
- Visualization saved in `figures/DUKE_001_overlay.png`

## 2. Synthetic Pipeline Validation (Offline Mode)
This script runs the synthetic stress tests without loading PyTorch or the nnU-Net model.

```powershell
& ".\.venv\Scripts\python.exe" ".\scripts\run_synthetic_scenarios.py"
```
**Expected Output:**
- 8 failure scenarios generated and evaluated
- Metrics saved to `outputs/reports/synthetic_baseline_report.md`

## 3. Environment & Hardware Checks
Check if CUDA is available in the current environment:

```powershell
& ".\.venv\Scripts\python.exe" -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
```

Check dataset disk footprint:
```powershell
(Get-ChildItem -Path "E:\Medagentx\data\raw" -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum / 1GB
```
