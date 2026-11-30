
<div align="center">

# ⛏️ Mining the Belt

### Constraint-Aware Asteroid Route Optimization

**Time-Aware Beam Search · Weighted Water-Filling · Orbital Screening · Lambert Transfers**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pytest](https://img.shields.io/badge/Tests-14%20Passed-2ea44f?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![ESA](https://img.shields.io/badge/ESA%20Validation-PASS-2ea44f?style=for-the-badge)](results/ESA_PASS.txt)

**A search-based optimization solution for planning resource-collection missions across 10,000 asteroids under strict time, fuel, and mining constraints.**

[Final Solution](results/best-9.81.json) · [ESA Verification Log](results/ESA_PASS.txt) · [Source Code](src/mtb/) · [Tests](tests/)

</div>

---

## 🏆 Verified Final Result

<div align="center">

# **9.813997074621**

**ESA-verified material score — `PASS`**

</div>

| Metric | Verified solution |
|:--|--:|
| **Objective / material score** | **9.813997074621** |
| Gold collected | 10.021491415337 |
| Platinum collected | 9.925569240316 |
| Nickel collected | 9.813997074621 |
| Asteroids in the route | **49** |
| Mission completion | **Day 1826.999999 / 1827** |
| Fuel remaining | **0.0567914121** (5.68% of tank capacity) |
| Local NumPy replay | **Valid** |
| Independent ESA evaluation | **PASS** |
| ESA verification process | **Exit code 0** |

> **Result integrity:** The saved score and the score returned by the ESA evaluator agree to the reported precision. The evaluator reports an equality constraint of `0.0` and no positive inequality-constraint violations. The full evaluator output is preserved in [`results/ESA_PASS.txt`](results/ESA_PASS.txt).

The objective maximizes the *minimum* of the three collected resource totals:

$$
\text{Score} = \min(M_{\text{Gold}},\ M_{\text{Platinum}},\ M_{\text{Nickel}})
$$

This rewards **balanced collection** rather than an excess of just one resource. In the final route, nickel is the limiting resource and therefore determines the score.

**ESA sign convention:** The optimization evaluator is formulated as a minimization problem, so its first fitness component is the negative of this score: **−9.813997074621**. The README and solution JSON report the equivalent *positive collected-material score*.

---

## 🎯 Problem & Mission Constraints

The challenge is to construct a feasible sequence of asteroid visits, choose transfer durations, and determine how long to mine at each destination. Orbital geometry changes with time, and every transfer consumes propellant; the route must balance resource collection against the costs of reaching the next asteroid.

| Constraint | Mission rule |
|:--|:--|
| Search space | **10,000 candidate asteroids** (`data/candidates.txt`) |
| Mission duration | **At most 1,827 days** |
| Mining duration | **At most 60 days per asteroid** |
| Mining rate | **1 unit of resource per 30 mining days**, capped by asteroid mass |
| Visits | **No asteroid may be visited twice** |
| Propulsion | Fuel-limited transfers; a full tank represents **10,000 m/s** of Δv budget |
| Refueling | Propellant asteroids replenish fuel, capped at full-tank capacity |
| Objective | **Maximize the minimum** of gold, platinum, and nickel collected |

The recorded route satisfies the evaluator's constraints; the exact route, arrival dates, mining durations, resource totals, and remaining fuel are stored in [`results/best-9.81.json`](results/best-9.81.json).

---

## 🧠 Optimization Approach

The final implementation combines **time-aware Beam Search** with orbital candidate filtering, physics-based transfer evaluation, and a balanced-resource heuristic.

### 1. Orbital Neighbor Screening

[`src/mtb/neighbors.py`](src/mtb/neighbors.py) builds a compact shortlist for each asteroid using an inexpensive approximation of orbital similarity.

It compares orbital-plane alignment and semi-major-axis differences, then preserves additional candidates from strategically important **platinum** and **propellant** categories.

This screening reduces the number of expensive transfer calculations without treating orbital proximity as proof that a transfer is feasible.

Candidate transfers are subsequently evaluated using the Lambert solver at multiple flight durations.

### 2. Physics-Based Transfer Evaluation

[`src/mtb/physics.py`](src/mtb/physics.py) contains the orbital and mission model:

- Keplerian ephemerides for asteroid position and velocity over time.
- A vectorized **Lambert transfer solver** for candidate trajectories.
- Δv calculations from departure and arrival velocity differences.
- Resource accumulation, fuel consumption, propellant replenishment, and mission replay.
- Feasibility checks for transfer times, fuel, mining limits, duplicate visits, and mission duration.

### 3. Time-Aware Beam Search

[`src/mtb/search.py`](src/mtb/search.py) expands partial routes by considering a shortlist of next asteroids and a grid of transfer times.

At each depth, it:

1. Removes asteroids already visited in a route.
2. Evaluates candidate transfer times and their fuel requirements.
3. Determines feasible mining time and the resources or fuel gained.
4. Scores projected future potential as well as achieved material balance.
5. Retains a bounded set of strong partial routes using **per-parent** and **per-asteroid** selection caps.
6. Refines selected transfer durations locally and tracks the best actual score.

The search uses **multiprocessing** to evaluate large batches of candidate transfers.

### 4. Weighted Water-Filling Heuristic

A greedy strategy that always selects the largest immediately available resource can leave one material severely under-collected.

The **Weighted Water-Filling projection** estimates how future collection effort could raise the lowest material totals, accounting for different resource-acquisition difficulty weights.

The projected value is used to **rank partial routes**.

The recorded final score is still the actual minimum of the three collected resource amounts, not the heuristic estimate.

### 5. Finalization and Independent Verification

The project includes tools for adjusting the final route against time and fuel margins, replaying orbital transfers, and submitting the saved route to the ESA evaluator.

The final JSON is independently checked rather than being accepted solely because the search program produced it.

---

## 🗂️ Repository Structure

```text
BlendinaSadiku-Mining/
├── data/
│   └── candidates.txt          # Dataset of 10,000 asteroid candidates
├── src/
│   └── mtb/
│       ├── __init__.py
│       ├── physics.py           # Ephemerides, Lambert solver, Δv and mission replay
│       ├── neighbors.py         # Orbital candidate screening and cached lists
│       └── search.py            # Beam Search and water-filling projection
├── tests/
│   ├── conftest.py              # Test import configuration
│   ├── test_neighbors.py        # Candidate filtering and cache checks
│   ├── test_physics.py          # Mining, time, fuel and visit constraints
│   ├── test_search.py           # Search projection and path management
│   └── test_result_json.py      # Saved-result consistency checks
├── results/
│   ├── best-9.81.json           # Final ESA-verified route and score
│   └── ESA_PASS.txt             # Full ESA evaluator output
├── run_search.py                # Start a new Beam Search run
├── finalize_route.py           # Final route time/fuel margin checks
├── replay_check.py             # Transfer-by-transfer orbital replay
├── tools_margins.py            # Mission-margin inspection utility
├── validate_esa.py             # Detailed ESA evaluator comparison
├── verify_esa.py               # ESA verification with PASS/FAIL exit status
├── esa_evaluation.py           # ESA evaluation interface used by this project
├── esa_evaluation_original.py  # Preserved evaluator reference
└── README.md
```

*The repository also retains intermediate result artifacts in `results/` as part of its development history. The primary submission artifact is `best-9.81.json`.*

---

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- NumPy
- pytest
- PyKEP 2.x for ESA verification
- Sufficient memory and CPU resources for full optimization runs

**Important:** The included ESA evaluator uses the older PyKEP 2 API. PyKEP 3 is not interchangeable with this evaluator.

### Installation

Clone the repository:

```bash
git clone https://github.com/BlendinaSadiku1/BlendinaSadiku-Mining.git
cd BlendinaSadiku-Mining
```

Install the local test dependencies:

```bash
python -m pip install numpy pytest
```

### A. Run Automated Tests

Execute:

```bash
python -m pytest tests/ -v
```

**Observed validation run:**

```text
14 passed in 0.20s
```

The tests cover:

- Mining rate and resource accumulation.
- Mission duration constraints.
- Fuel consumption and refueling.
- Duplicate asteroid prevention.
- Orbital-neighbor selection.
- Weighted Water-Filling calculations.
- Search path management.
- Saved-result consistency.

Unit tests do not replace official ESA validation.

### B. Verify the Final Result with ESA

The final submission is already available, so **a new optimization run is not required** to verify it.

Use an environment with PyKEP 2.x and NumPy.

From the repository root, execute:

```bash
python verify_esa.py results/best-9.81.json
```

Expected output:

```text
ESA score      = 9.813997074621
stored score   = 9.813997074621
visits         = 49
ESA PASS       = True
```

The verification process returns:

- **Exit code 0:** Successful verification.
- **Exit code 1:** Verification failed.

The complete evaluator output is available in:

[`results/ESA_PASS.txt`](results/ESA_PASS.txt)

**Environment note:** A new Kaggle environment may contain PyKEP 3 or may not have PyKEP installed. The evaluator requires a compatible PyKEP 2 environment.

If Matplotlib backend configuration causes an error in a headless environment, set `MPLBACKEND=Agg` when running verification.

### C. Inspect the Saved Route

The recorded route can be replayed locally using:

```bash
python replay_check.py results/best-9.81.json --quiet
```

The replay provides:

- Route validity.
- Collected resource totals.
- Final score.
- Total mission duration.
- Remaining fuel.
- Numerical Lambert-transfer diagnostics.

### D. Run a New Optimization Search (Optional)

A new route search can be launched using:

```bash
python run_search.py --out results/new_search.json --workers 4 --beam 100
```

Configurable parameters include:

- `--beam`: Beam width.
- `--workers`: Number of parallel worker processes.
- `--per-parent`: Maximum selected candidates per parent.
- `--per-ast`: Maximum selected candidates per destination asteroid.
- `--rho`: Projected resource collection rate.
- `--D`: Fuel value in the projection heuristic.
- `--c`: Material difficulty weights.
- `--k-start`: Initial neighbor count.
- `--max-depth`: Maximum search depth.

For all options:

```bash
python run_search.py --help
```

> **Reproducibility:** Verifying the saved JSON is different from rerunning the optimization algorithm. A new search may be computationally expensive and is not guaranteed to reproduce the exact same score. The official validated result is preserved in `best-9.81.json`.

---

## ✅ Validation & Quality Assurance

Validation is separated into three levels.

| Validation layer | Tool | Purpose |
|:--|:--|:--|
| **Unit Testing** | `pytest tests/` | Checks mining, fuel, time limits, neighbors, search helpers, and JSON consistency |
| **Numerical Replay** | `replay_check.py` | Replays the saved asteroid route using the local orbital model |
| **Official ESA Evaluation** | `verify_esa.py` | Evaluates the saved solution and checks score and constraints |

### Official ESA Validation

```text
ESA score      = 9.813997074621
stored score   = 9.813997074621
visits         = 49
ESA PASS       = True

Exit code: 0
```

The ESA evaluator confirms that the stored objective matches the independently calculated score and that mission constraints are satisfied.

**Verification evidence:** [`results/ESA_PASS.txt`](results/ESA_PASS.txt)

---

## 🔬 Development Strategy

The project was developed through iterative experimentation with optimization strategies, candidate selection, and route refinement.

The development process explored:

- Beam Search for asteroid route construction.
- Local optimization and search refinement.
- Diversity-based candidate exploration.
- Alternative search and scheduling strategies.
- Orbital-similarity candidate filtering.
- Physics-based Lambert transfer estimation.
- Time-aware search prioritization.
- Weighted Water-Filling for balanced resource collection.

These techniques informed the final implementation, which combines orbital screening, feasible transfer calculations, time-aware Beam Search, and resource-balancing heuristics.

The resulting optimization system prioritizes feasible routes while maximizing the minimum of the three target resources.

The repository's Git history documents the development and refinement of the project.

---

## 📌 Submission

### Final Deliverables

| Deliverable | Location |
|:--|:--|
| **Final optimized route** | [`results/best-9.81.json`](results/best-9.81.json) |
| **Official ESA verification** | [`results/ESA_PASS.txt`](results/ESA_PASS.txt) |
| **Beam Search implementation** | [`src/mtb/search.py`](src/mtb/search.py) |
| **Orbital physics model** | [`src/mtb/physics.py`](src/mtb/physics.py) |
| **Candidate selection** | [`src/mtb/neighbors.py`](src/mtb/neighbors.py) |
| **Unit tests** | [`tests/`](tests/) |

---

## 📚 References

- [European Space Agency (ESA)](https://www.esa.int/)
- [PyKEP – Astrodynamics Library](https://esa.github.io/pykep/)
- [NumPy – Numerical Computing](https://numpy.org/)
- [pytest – Python Testing Framework](https://docs.pytest.org/)
- [Python Documentation](https://docs.python.org/3/)

---

<div align="center">

### ⛏️ Mining the Belt

# **9.813997074621**

**49 Asteroid Visits · 1826.999999 Mission Days · ESA Verification: PASS**

**Developed by Blendina Sadiku**

</div>
