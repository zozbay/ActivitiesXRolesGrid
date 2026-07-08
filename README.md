# Activities × Roles Grid

An interactive matrix-based visualization for process mining reviving the
1920s Funktionendiagramm. Activities and roles are placed on two temporally
sorted axes, and each case in an event log is overlaid as a path through 
the resulting grid. The tool derives an alignment-inspired conformance score 
from path geometry and supports interactive filtering, selection, and inspection.

Developed as a seminar project for *Process Mining and Visual Analytics* 
by Prof. Dr. Jan Mendling, at Humboldt-Universität zu Berlin.

## Requirements

- Python 3.11
- Dependencies in `requirements.txt` (Dash, Plotly, pandas, pm4py)

## Setup

```bash
pip install -r requirements.txt
```

## Datasets

The Sepsis Cases log is included in this repository (`data/SepsisCases-EventLog.xes`)
so the tool can be tried immediately. The other two logs are larger and not included,
you can download them and place the `.xes` files in `data/`:

- **BPI Challenge 2020: Domestic Declarations** — https://data.4tu.nl/articles/dataset/BPI_Challenge_2020_Domestic_Declarations/12692543
- **BPI Challenge 2012** — https://data.4tu.nl/datasets/533f66a4-8911-4ac7-8612-1235d65d1f37/1

Sepsis dataset source: Mannhardt, F. (2016). *Sepsis Cases — Event Log*. 4TU.ResearchData.

## Running

```bash
python app.py
```

Then open the printed local address (e.g. `http://127.0.0.1:8050`) in a browser.