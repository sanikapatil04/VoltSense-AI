# NASA PCoE Battery Dataset — Download Instructions

## Dataset

**Name:** NASA PCoE Li-ion Battery Aging Dataset (Battery Data Set)  
**Publisher:** NASA Ames Research Center, Prognostics Center of Excellence  
**Citation:** Saha, B. and Goebel, K. (2007). "Battery Data Set",
NASA Ames Prognostics Data Repository, Moffett Field, CA.  
**URL:** https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository

The dataset contains charge/discharge/impedance cycling data for 18650
lithium-ion cells. VoltSense AI uses cells **B0005, B0006, B0007, B0018**.

---

## Download Steps

### Option A — Direct Download (recommended)

1. Visit the NASA dataset page and navigate to **Battery Data Set**:  
   https://data.nasa.gov/dataset/Li-ion-Battery-Aging-Datasets/uj5r-zjdb

   Or the original PCoE repository:  
   https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

2. Download the following files:
   - `B0005.mat`
   - `B0006.mat`
   - `B0007.mat`
   - `B0018.mat`

3. Place all four files in `data/raw/nasa/`:

```
VoltSense-AI/
└── data/
    └── raw/
        └── nasa/
            ├── B0005.mat
            ├── B0006.mat
            ├── B0007.mat
            └── B0018.mat
```

### Option B — Kaggle mirror

A cleaned version is available on Kaggle:  
https://www.kaggle.com/datasets/patrickfleith/nasa-battery-dataset

Download and place the `.mat` files in `data/raw/nasa/` as above.

---

## Validate the Files

After downloading, run the validation script:

```powershell
python -m ml.src.data.cli validate --raw-data-dir data/raw/nasa
```

Expected output:
```
✓ PASS  Cell B0005  — 616 cycles
✓ PASS  Cell B0006  — 616 cycles
✓ PASS  Cell B0007  — 616 cycles
✓ PASS  Cell B0018  — 132 cycles
```

If files are missing or corrupt, the validator will report exact issues.

---

## Run the Full Ingestion Pipeline

```powershell
python -m ml.src.data.cli ingest
```

Outputs:
- `data/processed/discharge_cycles.parquet` — cleaned discharge cycles with SOH and RUL
- `data/processed/cycle_features.parquet` — engineered feature matrix
- `data/interim/cycles_summary_raw.parquet` — raw summary before cleaning

---

## Data Licence

The NASA PCoE dataset is in the public domain.
When publishing results, cite the dataset as:

> Saha, B. and Goebel, K. (2007). "Battery Data Set",
> NASA Ames Prognostics Data Repository (da.arc.nasa.gov/pcoe/index.cfm#dataset-7),
> NASA Ames Research Center, Moffett Field, CA.
