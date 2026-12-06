
# Mining SPOC

This project addresses the **Mine the Belt** optimization problem from the European Space Agency (ESA) Space Optimisation Competition (SpOC).

The objective is to find an efficient asteroid mining route that maximizes the minimum amount of three collected materials: Gold, Platinum, and Nickel, while respecting mission time, fuel, and orbital transfer constraints.

The solution is implemented in Python using heuristic search, orbital mechanics, and trajectory optimization.

## Final Result

| Metric | Result |
|---|---|
| **ESA Objective** | **-10.716876575578** |
| Material Score | 10.716876575578 |
| ESA Verification | PASS |
| Asteroids Visited | 48 |
| Mission End Day | 1826.999999 |
| Remaining Fuel | 0.016873920416 |

### Collected Materials

| Material | Amount |
|---|---|
| Gold | 10.716876575578 |
| Platinum | 10.735179495838 |
| Nickel | 10.734171622482 |

The optimization objective is:

**ESA Objective = -min(Gold, Platinum, Nickel)**

The negative sign is used because the ESA evaluator formulates the problem as a minimization task.

## Optimization Approach

The solution combines several optimization techniques:

- **Beam Search:** Explores multiple promising asteroid routes while keeping the search computationally manageable.
- **Weighted Water-Filling:** Estimates the potential of partial routes by balancing the expected collection of the three materials.
- **Clohessy-Wiltshire (CW) Screening:** Efficiently identifies promising asteroid transfer candidates using relative orbital motion.
- **Lambert Transfer Evaluation:** Calculates orbital transfer requirements and fuel consumption.
- **Tail Re-Search:** Improves existing solutions by exploring alternative route endings.
- **Route Polishing:** Refines transfer timing and validates the final trajectory.

These methods work together to identify feasible routes while improving material collection and resource efficiency.

## Project Structure

```text
BlendinaSadiku-Mining/
├── data/
│   └── candidates.txt
├── src/
│   └── mtb/
│       ├── __init__.py
│       ├── physics.py
│       ├── cw.py
│       ├── search.py
│       └── polish.py
├── results/
│   ├── best-9.81.json
│   ├── best-10.17.json
│   ├── best-10.71.json
│   ├── ESA_OBJECTIVE.txt
│   └── ESA_VERIFICATION.txt
├── tests/
│   ├── conftest.py
│   ├── test_physics.py
│   ├── test_search.py
│   ├── test_cw.py
│   └── test_result_json.py
├── run_search.py
├── improve.py
├── sweep.py
├── finalize_route.py
├── replay_check.py
├── verify_esa.py
├── validate_esa.py
└── README.md
```

## Running the Project

The project requires Python, NumPy, and the dependencies used for testing.

To run the search algorithm:

```bash
python run_search.py --beam 4000 --workers 4
```

To check the saved solution:

```bash
python replay_check.py results/best-10.71.json
```

To run the unit tests:

```bash
python -m pytest tests/ -v
```

## ESA Verification

The final solution is evaluated using the ESA fitness function, which checks mission constraints and calculates the official objective value.

To verify the saved solution in an environment with the compatible PyKEP installation:

```bash
python verify_esa.py results/best-10.71.json
```

The saved verification records report:

```text
ESA score      = 10.716876575578
stored score   = 10.716876575578
visits         = 48
ESA PASS       = True
```

Verification files:

- [Final Solution](results/best-10.71.json)
- [ESA Objective](results/ESA_OBJECTIVE.txt)
- [ESA Verification](results/ESA_VERIFICATION.txt)

## Results History

| Version | ESA Objective | Verification |
|---|---|---|
| Initial Optimized Solution | -9.813997074621 | ESA PASS |
| Tail Re-Search | -10.173975752778 | ESA PASS |
| V40 – CW Optimization | **-10.716876575578** | ESA PASS |

The improvements were achieved through refinements in candidate selection, heuristic evaluation, search strategies, and trajectory optimization.

## Conclusion

The project demonstrates how heuristic search algorithms and orbital mechanics can be combined to solve a complex space mission optimization problem.

The final solution achieves an ESA objective of **-10.716876575578**, with 48 asteroid visits within the mission constraints.

## Author

**Blendina Sadiku**

Computer Engineering

## Original Problem Source

European Space Agency (ESA) — Space Optimisation Competition (SpOC), Mine the Belt.

[ESA – Mine the Belt Challenge](https://optimize.esa.int/challenge/spoc-mining/About)
