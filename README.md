# Mining the Belt

This project solves the **Mining the Belt** optimization problem by planning a feasible asteroid mining route under mission constraints such as time, fuel, and mining limits.

The final solution was verified with the official **ESA evaluator**.

## Final Result

- **Final score:** 9.813997074621
- **ESA verification:** PASS
- **Asteroids visited:** 49
- **Mission end day:** 1826.999999
- **Fuel remaining:** 0.0567914121

### Collected Materials
- **Gold:** 10.021491415337
- **Platinum:** 9.925569240316
- **Nickel:** 9.813997074621

The score is the minimum of the three collected materials:

\[
Score = \min(Gold,\ Platinum,\ Nickel)
\]

For the final route, the minimum value is **Nickel = 9.813997074621**, so this is the final score.

## Project Idea

The goal of the project is to find a valid sequence of asteroid visits that maximizes the collected materials while respecting all mission constraints.

The final implementation is based on:

- **Time-Aware Beam Search**
- **Weighted Water-Filling heuristic**
- **Orbital neighbor screening**
- **Lambert transfer evaluation**
- **Constraint-aware route validation**

## Repository Structure

```text
BlendinaSadiku-Mining/
├── data/
│   └── candidates.txt
├── src/
│   └── mtb/
│       ├── __init__.py
│       ├── physics.py
│       ├── neighbors.py
│       └── search.py
├── tests/
│   ├── conftest.py
│   ├── test_neighbors.py
│   ├── test_physics.py
│   ├── test_search.py
│   └── test_result_json.py
├── results/
│   ├── best-9.81.json
│   └── ESA_PASS.txt
├── run_search.py
├── finalize_route.py
├── replay_check.py
├── tools_margins.py
├── validate_esa.py
├── verify_esa.py
├── esa_evaluation.py
├── esa_evaluation_original.py
└── README.md
```

## Main Files

- **src/mtb/physics.py**  
  Handles orbital physics, Lambert transfers, fuel use, mining, and route replay.

- **src/mtb/neighbors.py**  
  Builds candidate asteroid neighbor lists based on orbital similarity.

- **src/mtb/search.py**  
  Implements the main Beam Search strategy and the Weighted Water-Filling heuristic.

- **run_search.py**  
  Runs the search algorithm and saves a route.

- **replay_check.py**  
  Replays a saved route and checks if the score and mission values are consistent.

- **finalize_route.py**  
  Adjusts and finalizes a route while checking time and fuel margins.

- **verify_esa.py**  
  Verifies the final saved route with the official ESA evaluator.

## Testing

The project includes unit tests for the current implementation.

To run the tests:

```bash
python -m pytest tests/ -v
```

Test coverage includes:

- mining behavior
- mission time limits
- fuel usage and refueling
- duplicate asteroid rejection
- neighbor selection
- search helper logic
- saved result consistency

### Test Result

The current tests passed successfully:

```text
14 passed
```

## ESA Verification

The final result was verified with the official ESA evaluator.

To verify the final route:

```bash
python verify_esa.py results/best-9.81.json
```

Expected result:

```text
ESA PASS = True
```

The saved verification output is available in:

- `results/ESA_PASS.txt`

## Route File

The final route is stored in:

- `results/best-9.81.json`

This file contains:

- asteroid IDs
- arrival days
- mining days
- collected materials
- remaining fuel
- final score

## Notes

This repository keeps the development history of the project, but the main focus is the final verified solution with score **9.813997074621**.

The final result is supported by:

- unit tests
- local replay validation
- official ESA verification

## Author

**Blendina Sadiku**
