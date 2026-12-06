
import json
from pathlib import Path
import numpy as np


def main():
    data_path = Path('data/candidates.txt')
    result_path = Path('results/best-10.71.json')
    for path in [data_path, result_path]:
        if not path.is_file():
            raise SystemExit(f'File missing: {path}. Run from the project root.')

    with result_path.open(encoding='utf-8') as stream:
        solution = json.load(stream)
    ids = solution['asteroids']
    arrivals = solution['arrival_days']
    mining = solution['mining_days']
    if not (len(ids) == len(arrivals) == len(mining)):
        raise SystemExit('Lengths of asteroid IDs, arrival_days and mining_days do not match.')
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise SystemExit('Need a route with at least two unique asteroid IDs.')
    if ids[0] != 0 or arrivals[0] != 0 or mining[0] != 0:
        print('Note: first-asteroid conventions should be checked against ESA rules.')
    if not all(0 <= int(i) < 10000 and int(i) == i for i in ids):
        raise SystemExit('Invalid asteroid ID.')
    if not all(0 <= d <= 60 for d in mining):
        raise SystemExit('Mining duration outside ESA [0, 60] limits.')
    if max(arrivals[i] + mining[i] for i in range(len(ids))) > 1827 + 1e-8:
        raise SystemExit('Route exceeds mission 1827 days.')

    import esa_evaluation as esa  # imports and loads official candidate orbits
    chromosome = esa.convert_to_chromosome(arrivals + mining + ids)
    result = esa.udp.fitness(chromosome, verbose=True)
    official = -float(result[0])
    constraints = np.asarray(result[1:], dtype=float)
    print('\n--- SCORE COMPARISON ---')
    print(f'Simulator score: {solution["score"]:.9f}')
    print(f'ESA score:       {official:.9f}')
    print(f'Difference:      {abs(official - solution["score"]):.9g}')
    print(f'ESA equality:    {constraints[0]:.9g} (must be 0)')
    print(f'Max inequality:  {max(constraints[1:],default=0):.9g} (must be <= 0)')
    if not np.isclose(official, solution['score'], rtol=1e-7, atol=1e-7):
        print('WARNING: scores disagree; inspect each transfer above.')
    elif constraints[0] != 0 or np.any(constraints[1:] > 1e-8):
        print('WARNING: the evaluator reported a constraint violation.')
    else:
        print('PASS: ESA score matches the project simulator for this route.')


if __name__ == '__main__':
    main()
