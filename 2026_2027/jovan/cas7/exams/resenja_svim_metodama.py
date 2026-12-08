"""Rešenja četiri ispitna zadatka metodama iz materijala 2025/2026.

Metode:
    - lokalna pretraga, simulirano kaljenje i VNS (03)
    - genetski algoritam (04)
    - PSO i binarni PSO (06)
    - ACO (07)

Metode iz 01, 02 i 05 nisu uključene jer rešavaju druge tipove problema:
najmanje kvadrate, linearno programiranje sa realnim promenljivama i
genetsko programiranje.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Zajednički obrasci: lokalna pretraga, SA i VNS
# ---------------------------------------------------------------------------

def local_search(
    solution,
    value: Callable[[object], float],
    neighbor: Callable[[object], object],
    iterations: int,
):
    current = solution
    current_value = value(current)
    for _ in range(iterations):
        candidate = neighbor(current)
        candidate_value = value(candidate)
        if candidate_value < current_value:
            current, current_value = candidate, candidate_value
    return current, current_value


def simulated_annealing(
    solution,
    value: Callable[[object], float],
    neighbor: Callable[[object], object],
    iterations: int,
):
    current = solution
    current_value = value(current)
    best, best_value = current, current_value
    for i in range(1, iterations + 1):
        candidate = neighbor(current)
        candidate_value = value(candidate)
        if (
            candidate_value < current_value
            or random.random() < 1 / math.sqrt(i)
        ):
            current, current_value = candidate, candidate_value
        if current_value < best_value:
            best, best_value = current, current_value
    return best, best_value


def vns(
    solution,
    value: Callable[[object], float],
    neighborhoods: list[Callable[[object], object]],
    iterations: int,
):
    current = solution
    current_value = value(current)
    best, best_value = current, current_value
    for _ in range(iterations):
        for neighbor in neighborhoods:
            candidate, candidate_value = local_search(
                neighbor(current), value, neighbor, 20
            )
            if candidate_value < current_value:
                current, current_value = candidate, candidate_value
                break
        if current_value < best_value:
            best, best_value = current, current_value
    return best, best_value


# ---------------------------------------------------------------------------
# JAN1/01 — TSP
# ---------------------------------------------------------------------------

TSP_D = [
    [0, 4, 1, 3],
    [4, 0, 2, 1],
    [1, 2, 0, 5],
    [3, 1, 5, 0],
]


def tsp_value(route, distances):
    return sum(
        distances[route[i]][route[(i + 1) % len(route)]]
        for i in range(len(route))
    )


def tsp_swap(route):
    result = route.copy()
    i, j = random.sample(range(len(result)), 2)
    result[i], result[j] = result[j], result[i]
    return result


def tsp_two_opt(route):
    i, j = sorted(random.sample(range(len(route)), 2))
    return route[:i] + route[i:j + 1][::-1] + route[j + 1:]


def solve_tsp_local_search(distances, iterations=2000):
    route = list(range(len(distances)))
    random.shuffle(route)
    return local_search(
        route,
        lambda x: tsp_value(x, distances),
        tsp_swap,
        iterations,
    )


def solve_tsp_sa(distances, iterations=2000):
    route = list(range(len(distances)))
    random.shuffle(route)
    return simulated_annealing(
        route,
        lambda x: tsp_value(x, distances),
        tsp_swap,
        iterations,
    )


def solve_tsp_vns(distances, iterations=300):
    route = list(range(len(distances)))
    random.shuffle(route)
    return vns(
        route,
        lambda x: tsp_value(x, distances),
        [tsp_swap, tsp_two_opt],
        iterations,
    )


def ordered_crossover(parent1, parent2):
    a, b = sorted(random.sample(range(len(parent1)), 2))
    child = [None] * len(parent1)
    child[a:b] = parent1[a:b]
    rest = [x for x in parent2 if x not in child]
    j = 0
    for i in range(len(child)):
        if child[i] is None:
            child[i] = rest[j]
            j += 1
    return child


def solve_tsp_ga(distances, population_size=100, generations=300):
    def random_route():
        route = list(range(len(distances)))
        random.shuffle(route)
        return route

    population = [random_route() for _ in range(population_size)]
    elite_size = max(2, population_size // 10)
    for _ in range(generations):
        population.sort(key=lambda x: tsp_value(x, distances))
        new_population = population[:elite_size]
        while len(new_population) < population_size:
            parent1, parent2 = random.sample(population[:population_size // 2], 2)
            child = ordered_crossover(parent1, parent2)
            if random.random() < 0.1:
                child = tsp_swap(child)
            new_population.append(child)
        population = new_population
    best = min(population, key=lambda x: tsp_value(x, distances))
    return best, tsp_value(best, distances)


class TspParticle:
    """Jednostavna permutaciona PSO varijanta za mali TSP."""

    def __init__(self, size, distances):
        self.distances = distances
        self.route = list(range(size))
        random.shuffle(self.route)
        self.value = tsp_value(self.route, distances)
        self.best_route = self.route.copy()
        self.best_value = self.value

    def move(self, global_route):
        candidate = self.route.copy()
        if random.random() < 0.8:
            i = random.randrange(len(candidate))
            j = candidate.index(global_route[i])
            candidate[i], candidate[j] = candidate[j], candidate[i]
        if random.random() < 0.5:
            candidate = tsp_swap(candidate)
        candidate_value = tsp_value(candidate, self.distances)
        if candidate_value < self.value:
            self.route, self.value = candidate, candidate_value
        if self.value < self.best_value:
            self.best_route, self.best_value = self.route.copy(), self.value


def solve_tsp_pso(distances, particles=30, iterations=300):
    swarm = [TspParticle(len(distances), distances) for _ in range(particles)]
    global_particle = min(swarm, key=lambda x: x.best_value)
    global_route = global_particle.best_route.copy()
    global_value = global_particle.best_value
    for _ in range(iterations):
        for particle in swarm:
            particle.move(global_route)
            if particle.best_value < global_value:
                global_route = particle.best_route.copy()
                global_value = particle.best_value
    return global_route, global_value


def solve_tsp_aco(
    distances,
    ants=50,
    iterations=200,
    evaporation=0.95,
):
    n = len(distances)
    pheromone = np.ones((n, n), dtype=float)
    best_route, best_value = None, float("inf")
    for _ in range(iterations):
        routes = []
        for _ in range(ants):
            route = [0]
            unvisited = set(range(1, n))
            while unvisited:
                current = route[-1]
                candidates = list(unvisited)
                weights = np.array([
                    pheromone[current, j] / max(distances[current][j], 1e-12)
                    for j in candidates
                ])
                probabilities = weights / weights.sum()
                next_city = int(np.random.choice(candidates, p=probabilities))
                route.append(next_city)
                unvisited.remove(next_city)
            route_value = tsp_value(route, distances)
            routes.append((route, route_value))
            if route_value < best_value:
                best_route, best_value = route.copy(), route_value
        pheromone *= evaporation
        for route, route_value in routes:
            for a, b in zip(route, route[1:] + route[:1]):
                pheromone[a, b] += 1 / route_value
                pheromone[b, a] += 1 / route_value
    return best_route, best_value


# ---------------------------------------------------------------------------
# JAN1/02 — Ackley funkcija
# ---------------------------------------------------------------------------

def ackley(x):
    x = np.asarray(x, dtype=float)
    d = len(x)
    return (
        -20 * np.exp(-0.2 * np.sqrt(np.sum(x * x) / d))
        - np.exp(np.sum(np.cos(2 * np.pi * x)) / d)
        + 20
        + np.e
    )


ACKLEY_BOUNDS = [(-32, 32)] * 5


def real_neighbor(x, bounds=ACKLEY_BOUNDS, sigma=0.5):
    result = x + np.random.normal(0, sigma, len(x))
    return np.clip(
        result,
        [lo for lo, _ in bounds],
        [hi for _, hi in bounds],
    )


def solve_ackley_local_search(iterations=3000):
    x = np.array([random.uniform(lo, hi) for lo, hi in ACKLEY_BOUNDS])
    return local_search(x, ackley, real_neighbor, iterations)


def solve_ackley_sa(iterations=3000):
    x = np.array([random.uniform(lo, hi) for lo, hi in ACKLEY_BOUNDS])
    return simulated_annealing(x, ackley, real_neighbor, iterations)


def solve_ackley_vns(iterations=300):
    x = np.array([random.uniform(lo, hi) for lo, hi in ACKLEY_BOUNDS])
    return vns(
        x,
        ackley,
        [
            lambda y: real_neighbor(y, sigma=0.2),
            lambda y: real_neighbor(y, sigma=1.0),
        ],
        iterations,
    )


def solve_ackley_ga(population_size=80, generations=300):
    population = [
        np.array([random.uniform(lo, hi) for lo, hi in ACKLEY_BOUNDS])
        for _ in range(population_size)
    ]
    for _ in range(generations):
        population.sort(key=ackley)
        new_population = population[:population_size // 10]
        while len(new_population) < population_size:
            p1, p2 = random.sample(population[:population_size // 2], 2)
            mask = np.random.random(len(p1)) < 0.5
            child = np.where(mask, p1, p2)
            child = real_neighbor(child, sigma=0.2)
            new_population.append(child)
        population = new_population
    best = min(population, key=ackley)
    return best, ackley(best)


class RealParticle:
    swarm_best_position = None
    swarm_best_value = float("inf")

    def __init__(self, bounds, objective):
        self.lb = np.array([x[0] for x in bounds])
        self.ub = np.array([x[1] for x in bounds])
        self.objective = objective
        self.position = np.random.uniform(self.lb, self.ub)
        self.velocity = np.random.uniform(-1, 1, len(bounds))
        self.value = objective(self.position)
        self.best_position = self.position.copy()
        self.best_value = self.value
        if self.value < RealParticle.swarm_best_value:
            RealParticle.swarm_best_value = self.value
            RealParticle.swarm_best_position = self.position.copy()

    def move(self):
        self.position = np.clip(
            self.position + self.velocity, self.lb, self.ub
        )
        self.value = self.objective(self.position)
        if self.value < self.best_value:
            self.best_value = self.value
            self.best_position = self.position.copy()
        if self.value < RealParticle.swarm_best_value:
            RealParticle.swarm_best_value = self.value
            RealParticle.swarm_best_position = self.position.copy()
        social = np.random.random(len(self.position)) * (
            RealParticle.swarm_best_position - self.position
        )
        cognitive = 1.5 * np.random.random(len(self.position)) * (
            self.best_position - self.position
        )
        self.velocity = 0.2 * self.velocity + social + cognitive


def solve_ackley_pso(particles=30, iterations=1000):
    RealParticle.swarm_best_position = None
    RealParticle.swarm_best_value = float("inf")
    swarm = [RealParticle(ACKLEY_BOUNDS, ackley) for _ in range(particles)]
    for _ in range(iterations):
        for particle in swarm:
            particle.move()
    return RealParticle.swarm_best_position, RealParticle.swarm_best_value


# ---------------------------------------------------------------------------
# JAN2/Zadatak_1 — zbir podskupa
# ---------------------------------------------------------------------------

SUBSET_ARRAY = [6, 2, -4, 23, 56, 8, 3]
SUBSET_TARGET = 34


def subset_value(code, array=SUBSET_ARRAY, target=SUBSET_TARGET):
    if not np.any(code):
        return abs(target) + 1
    return abs(target - int(np.dot(code, array)))


def subset_neighbor(code):
    result = code.copy()
    result[random.randrange(len(result))] ^= 1
    if not result.any():
        result[random.randrange(len(result))] = 1
    return result


def subset_solution(code, array=SUBSET_ARRAY):
    return [x for x, bit in zip(array, code) if bit]


def solve_subset_local_search(iterations=2000):
    best, best_error = None, float("inf")
    for _ in range(50):
        code = np.random.randint(0, 2, len(SUBSET_ARRAY))
        if not code.any():
            code[0] = 1
        candidate, error = local_search(
            code, subset_value, subset_neighbor, iterations
        )
        if error < best_error:
            best, best_error = candidate, error
    return subset_solution(best), best_error


def solve_subset_sa(iterations=2000):
    code = np.random.randint(0, 2, len(SUBSET_ARRAY))
    if not code.any():
        code[0] = 1
    best, error = simulated_annealing(
        code, subset_value, subset_neighbor, iterations
    )
    return subset_solution(best), error


def solve_subset_vns(iterations=300):
    code = np.random.randint(0, 2, len(SUBSET_ARRAY))
    if not code.any():
        code[0] = 1
    best, error = vns(
        code,
        subset_value,
        [subset_neighbor, subset_neighbor],
        iterations,
    )
    return subset_solution(best), error


def solve_subset_ga(population_size=100, generations=300):
    population = [
        np.random.randint(0, 2, len(SUBSET_ARRAY))
        for _ in range(population_size)
    ]
    for _ in range(generations):
        population.sort(key=subset_value)
        new_population = population[:30]
        while len(new_population) < population_size:
            p1, p2 = random.sample(population[:50], 2)
            point = random.randrange(1, len(p1))
            child = np.r_[p1[:point], p2[point:]]
            if random.random() < 0.05:
                child = subset_neighbor(child)
            new_population.append(child)
        population = new_population
    best = min(population, key=subset_value)
    return subset_solution(best), subset_value(best)


def binary_pso(
    objective,
    size,
    iterations=500,
    particles=30,
    repair: Callable[[np.ndarray], np.ndarray] | None = None,
):
    positions = np.random.randint(0, 2, (particles, size))
    if repair is not None:
        positions = np.array([repair(x) for x in positions])
    velocities = np.random.uniform(-1, 1, (particles, size))
    local_positions = positions.copy()
    local_values = np.array([objective(x) for x in positions])
    index = np.argmin(local_values)
    global_position = positions[index].copy()
    global_value = local_values[index]

    for _ in range(iterations):
        for i in range(particles):
            velocities[i] = (
                0.2 * velocities[i]
                + np.random.random(size) * (local_positions[i] - positions[i])
                + 1.5 * np.random.random(size)
                * (global_position - positions[i])
            )
            probability = 1 / (1 + np.exp(-velocities[i]))
            positions[i] = (
                np.random.random(size) < probability
            ).astype(int)
            if repair is not None:
                positions[i] = repair(positions[i])
            value = objective(positions[i])
            if value < local_values[i]:
                local_positions[i] = positions[i].copy()
                local_values[i] = value
                if value < global_value:
                    global_position = positions[i].copy()
                    global_value = value
    return global_position, global_value


def solve_subset_pso(iterations=1000):
    code, error = binary_pso(subset_value, len(SUBSET_ARRAY), iterations)
    return subset_solution(code), error


def solve_binary_aco(
    objective,
    size,
    ants=50,
    iterations=200,
    exact_ones=None,
):
    pheromone = np.ones((size, 2), dtype=float)
    best_code, best_value = None, float("inf")
    for _ in range(iterations):
        candidates = []
        for _ in range(ants):
            probabilities = pheromone / pheromone.sum(axis=1, keepdims=True)
            code = np.array([
                np.random.choice([0, 1], p=probabilities[i])
                for i in range(size)
            ])
            if exact_ones is not None:
                code = repair_exact_ones(code, exact_ones)
            value = objective(code)
            candidates.append((code, value))
            if value < best_value:
                best_code, best_value = code.copy(), value
        pheromone *= 0.95
        for code, value in candidates:
            for i, bit in enumerate(code):
                pheromone[i, bit] += 1 / (1 + value)
    return best_code, best_value


def solve_subset_aco(iterations=300):
    code, error = solve_binary_aco(
        subset_value, len(SUBSET_ARRAY), iterations=iterations
    )
    return subset_solution(code), error


# ---------------------------------------------------------------------------
# JUN1/01 — p-medijana
# ---------------------------------------------------------------------------

PMEDIAN_C = [
    [1, 2, 1, 4],
    [6, 1, 2, 3],
    [5, 2, 3, 1],
    [3, 3, 3, 8],
    [4, 5, 3, 2],
]
PMEDIAN_P = 2


def median_value(code, C=PMEDIAN_C):
    opened = np.flatnonzero(code)
    if len(opened) == 0:
        return float("inf")
    return sum(min(row[j] for j in opened) for row in C)


def repair_exact_ones(code, p):
    result = code.copy()
    ones = np.flatnonzero(result)
    zeros = np.flatnonzero(result == 0)
    if len(ones) > p:
        remove = np.random.choice(ones, len(ones) - p, replace=False)
        result[remove] = 0
    elif len(ones) < p:
        add = np.random.choice(zeros, p - len(ones), replace=False)
        result[add] = 1
    return result


def median_neighbor(code):
    result = code.copy()
    opened = np.flatnonzero(result)
    closed = np.flatnonzero(result == 0)
    result[np.random.choice(opened)] = 0
    result[np.random.choice(closed)] = 1
    return result


def solve_median_local_search(iterations=2000):
    code = np.zeros(len(PMEDIAN_C[0]), dtype=int)
    code[np.random.choice(len(code), PMEDIAN_P, replace=False)] = 1
    return local_search(code, median_value, median_neighbor, iterations)


def solve_median_sa(iterations=2000):
    code = np.zeros(len(PMEDIAN_C[0]), dtype=int)
    code[np.random.choice(len(code), PMEDIAN_P, replace=False)] = 1
    return simulated_annealing(code, median_value, median_neighbor, iterations)


def solve_median_vns(iterations=300):
    code = np.zeros(len(PMEDIAN_C[0]), dtype=int)
    code[np.random.choice(len(code), PMEDIAN_P, replace=False)] = 1
    return vns(code, median_value, [median_neighbor], iterations)


def solve_median_ga(population_size=100, generations=300):
    population = [
        repair_exact_ones(
            np.random.randint(0, 2, len(PMEDIAN_C[0])),
            PMEDIAN_P,
        )
        for _ in range(population_size)
    ]
    for _ in range(generations):
        population.sort(key=median_value)
        new_population = population[:30]
        while len(new_population) < population_size:
            p1, p2 = random.sample(population[:50], 2)
            point = random.randrange(1, len(p1))
            child = np.r_[p1[:point], p2[point:]]
            child = repair_exact_ones(child, PMEDIAN_P)
            if random.random() < 0.05:
                child = median_neighbor(child)
            new_population.append(child)
        population = new_population
    best = min(population, key=median_value)
    return best, median_value(best)


def solve_median_pso(iterations=1000):
    return binary_pso(
        median_value,
        len(PMEDIAN_C[0]),
        iterations,
        repair=lambda x: repair_exact_ones(x, PMEDIAN_P),
    )


def solve_median_aco(iterations=300):
    code, value = solve_binary_aco(
        median_value,
        len(PMEDIAN_C[0]),
        iterations=iterations,
        exact_ones=PMEDIAN_P,
    )
    return code, value


# ---------------------------------------------------------------------------
# Pokretanje na ispitnim primerima
# ---------------------------------------------------------------------------

def print_solution(name, solution):
    print(f"{name}: {solution}")


if __name__ == "__main__":
    print_solution("TSP local search", solve_tsp_local_search(TSP_D))
    print_solution("TSP SA", solve_tsp_sa(TSP_D))
    print_solution("TSP VNS", solve_tsp_vns(TSP_D))
    print_solution("TSP GA", solve_tsp_ga(TSP_D))
    print_solution("TSP PSO", solve_tsp_pso(TSP_D))
    print_solution("TSP ACO", solve_tsp_aco(TSP_D))

    print_solution("Ackley local search", solve_ackley_local_search())
    print_solution("Ackley SA", solve_ackley_sa())
    print_solution("Ackley VNS", solve_ackley_vns())
    print_solution("Ackley GA", solve_ackley_ga())
    print_solution("Ackley PSO", solve_ackley_pso())

    print_solution("Subset local search", solve_subset_local_search())
    print_solution("Subset SA", solve_subset_sa())
    print_solution("Subset VNS", solve_subset_vns())
    print_solution("Subset GA", solve_subset_ga())
    print_solution("Subset PSO", solve_subset_pso())
    print_solution("Subset ACO", solve_subset_aco())

    print_solution("p-median local search", solve_median_local_search())
    print_solution("p-median SA", solve_median_sa())
    print_solution("p-median VNS", solve_median_vns())
    print_solution("p-median GA", solve_median_ga())
    print_solution("p-median PSO", solve_median_pso())
    print_solution("p-median ACO", solve_median_aco())
