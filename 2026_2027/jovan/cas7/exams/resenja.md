# Rešenja ispitnih zadataka 2020/2021

Rešenja koriste samo obrasce i biblioteke obrađene u materijalima
`Materijali-sa-vezbi/2025_2026`.

## Varijante direktno po metodama iz svezaka 01–07

Od traženih zadataka, odgovarajuće direktne veze su:

| Ispitni zadatak | Materijal | Metoda |
|---|---|---|
| `jan1/01.ipynb` | `07.ipynb` | ACO za ciklus trgovačkog putnika |
| `jan1/02.ipynb` | `06.ipynb` | PSO |
| `jan2/Zadatak_1.ipynb` | `04.ipynb` | genetski algoritam |
| `jun1/01.ipynb` | `04.ipynb` | GA sa binarnim kodom i popravkom kardinalnosti |

### `jan1/01.ipynb` — ACO iz `07.ipynb`

```python
import numpy as np
import networkx as nx
from matplotlib import pyplot as plt

def make_graph(D):
    g = nx.Graph()
    for i in range(len(D)):
        g.add_node(i)
    for i in range(len(D)):
        for j in range(i + 1, len(D)):
            g.add_edge(i, j, weight=D[i][j], pheromones=1.0)
    return g

def traverse(g, start_node=0, alpha=1, beta=1):
    cycle = [start_node]
    visited = {start_node}
    current = start_node
    cycle_weight = 0

    while len(visited) < len(g.nodes):
        candidates = list(set(g[current]) - visited)
        weights = np.array([g[current][u]["weight"] for u in candidates],
                           dtype=float)
        pheromones = np.array(
            [g[current][u]["pheromones"] for u in candidates], dtype=float)
        scores = pheromones**alpha / np.maximum(weights, 1e-12)**beta
        probabilities = scores / scores.sum()
        next_node = int(np.random.choice(candidates, p=probabilities))
        cycle.append(next_node)
        cycle_weight += g[current][next_node]["weight"]
        visited.add(next_node)
        current = next_node

    cycle.append(start_node)
    cycle_weight += g[current][start_node]["weight"]
    return cycle, cycle_weight

def aco(D, num_iters=100, num_ants=50, start_node=0,
        evaporation_rate=0.95):
    g = make_graph(D)
    best_cycle, best_value = None, float("inf")
    history = []

    for _ in range(num_iters):
        cycles = [traverse(g, start_node) for _ in range(num_ants)]
        for cycle, value in cycles:
            for u, v in zip(cycle[:-1], cycle[1:]):
                g.edges[u, v]["pheromones"] += 1 / value
            if value < best_value:
                best_cycle, best_value = cycle, value
        for edge in g.edges:
            g.edges[edge]["pheromones"] *= evaporation_rate
        history.append(best_value)

    plt.plot(history)
    plt.xlabel("iteracija")
    plt.ylabel("najbolja dužina ciklusa")
    plt.show()
    return best_value, best_cycle
```

Ovde se ruta zatvara dodavanjem početnog grada na kraj ciklusa, kao u
`traverse` iz `07.ipynb`.

### `jan1/02.ipynb` — PSO iz `06.ipynb`

```python
import numpy as np
from matplotlib import pyplot as plt

class Particle:
    swarm_best_position = None
    swarm_best_value = float("inf")

    def __init__(self, bounds, objective, c_inertia, c_social, c_cognitive):
        self.lb, self.ub = bounds[:, 0], bounds[:, 1]
        self.objective = objective
        self.c_inertia = c_inertia
        self.c_social = c_social
        self.c_cognitive = c_cognitive
        self.position = np.random.uniform(self.lb, self.ub, len(bounds))
        self.velocity = np.random.uniform(-1, 1, len(bounds))
        self.value = objective(self.position)
        self.best_position = self.position.copy()
        self.best_value = self.value
        if self.value < Particle.swarm_best_value:
            Particle.swarm_best_value = self.value
            Particle.swarm_best_position = self.position.copy()

    def move(self):
        self.position = (self.position + self.velocity).clip(self.lb, self.ub)
        self.value = self.objective(self.position)
        if self.value < self.best_value:
            self.best_value = self.value
            self.best_position = self.position.copy()
            if self.value < Particle.swarm_best_value:
                Particle.swarm_best_value = self.value
                Particle.swarm_best_position = self.position.copy()

        social = (self.c_social * np.random.random(len(self.position))
                  * (Particle.swarm_best_position - self.position))
        cognitive = (self.c_cognitive * np.random.random(len(self.position))
                     * (self.best_position - self.position))
        self.velocity = self.c_inertia * self.velocity + social + cognitive

def pso_ackley(num_particles, num_iters, bounds, ackley):
    Particle.swarm_best_position = None
    Particle.swarm_best_value = float("inf")
    swarm = [Particle(bounds, ackley, 0.75, 2, 1) for _ in range(num_particles)]
    history = []
    for _ in range(num_iters):
        for particle in swarm:
            particle.move()
        history.append(Particle.swarm_best_value)
    plt.plot(history)
    plt.show()
    return Particle.swarm_best_position, Particle.swarm_best_value
```

Za ispitni poziv koristiti `bounds = np.array([(-32, 32)] * 5)` i
`pso_ackley(25, 300, bounds, ackley)`.

### `jan2/Zadatak_1.ipynb` — GA iz `04.ipynb`

U odnosu na UFLP primer iz `04.ipynb`, menja se samo funkcija cilja:
fitnes je negativna apsolutna greška zbira podskupa.

```python
import random
import numpy as np

class Individual:
    def __init__(self, array, target, code=None):
        self.array = array
        self.target = target
        self.code = (np.random.randint(0, 2, len(array))
                     if code is None else code.copy())
        self.fitness = self.calc_fitness()

    def calc_fitness(self):
        if not self.code.any():
            return -float("inf")
        value = np.dot(self.code, self.array)
        return -abs(self.target - value)

    def __lt__(self, other):
        return self.fitness < other.fitness

def tournament(population, tournament_size):
    return max(random.sample(population, tournament_size))

def single_point_crossover(p1, p2):
    point = random.randrange(1, len(p1.code))
    c1 = np.r_[p1.code[:point], p2.code[point:]]
    c2 = np.r_[p2.code[:point], p1.code[point:]]
    return c1, c2

def mutate(code, probability):
    result = code.copy()
    for i in range(len(result)):
        if random.random() < probability:
            result[i] = 1 - result[i]
    return result
```

Glavna petlja je ista kao u `GeneticAlgorithm.solve` iz `04.ipynb`:
sortiranje po fitnesu, elitizam od 30%, turnirska selekcija,
jednopoziciono ukrštanje i mutacija. Dobija se podskup čija je suma 34.

### `jun1/01.ipynb` — GA iz `04.ipynb` uz očuvanje `p`

Kod p-medijane binarni kod označava otvorene resurse. Pošto mora biti
otvoreno tačno `p` resursa, posle ukrštanja i mutacije radi se popravka
koda. To je ista GA struktura iz `04.ipynb`, uz drugi fitnes.

```python
import random
import numpy as np

def repair(code, p):
    code = code.copy()
    ones = np.flatnonzero(code == 1)
    zeros = np.flatnonzero(code == 0)
    if len(ones) > p:
        code[np.random.choice(ones, len(ones) - p, replace=False)] = 0
    elif len(ones) < p:
        code[np.random.choice(zeros, p - len(ones), replace=False)] = 1
    return code

def mutate(code, probability):
    result = code.copy()
    for i in range(len(result)):
        if random.random() < probability:
            result[i] = 1 - result[i]
    return result

class MedianIndividual:
    def __init__(self, C, p, code=None):
        self.C, self.p = C, p
        if code is None:
            self.code = np.zeros(len(C[0]), dtype=int)
            self.code[np.random.choice(len(self.code), p, replace=False)] = 1
        else:
            self.code = repair(code, p)
        self.fitness = self.calc_fitness()

    def calc_fitness(self):
        opened = np.flatnonzero(self.code)
        value = sum(min(row[j] for j in opened) for row in self.C)
        return -value

    def __lt__(self, other):
        return self.fitness < other.fitness

def solve_p_median(C, p, population_size=100, generations=100,
                   mutation_probability=0.05, elitism_fraction=0.30,
                   tournament_size=6):
    population = [MedianIndividual(C, p) for _ in range(population_size)]
    elite_size = int(population_size * elitism_fraction)
    for _ in range(generations):
        population.sort(reverse=True)
        new_population = population[:elite_size]
        while len(new_population) < population_size:
            parent1 = max(random.sample(population, tournament_size))
            parent2 = max(random.sample(population, tournament_size))
            point = random.randrange(1, len(parent1.code))
            code1 = np.r_[parent1.code[:point], parent2.code[point:]]
            code2 = np.r_[parent2.code[:point], parent1.code[point:]]
            code1 = repair(mutate(code1, mutation_probability), p)
            code2 = repair(mutate(code2, mutation_probability), p)
            new_population.extend([
                MedianIndividual(C, p, code1),
                MedianIndividual(C, p, code2),
            ])
        population = new_population[:population_size]
    best = max(population)
    return -best.fitness, list(np.flatnonzero(best.code))
```

Napomena: za matricu iz zadatka, direktnim računanjem svih parova dobija
se optimum `9` sa resursima `[2, 3]` (treći i četvrti resurs, uz
indeksiranje od nule). Vrednost `10` i resursi `[1, 2]` navedeni u
komentaru originalne sveske nisu konzistentni sa datom matricom.

## JAN1 — 01: TSP i simulirano kaljenje

```python
import math
import random

def initialize(n):
    solution = list(range(n))
    random.shuffle(solution)
    return solution

def calcSolutionValue(solution, D):
    return sum(D[solution[i]][solution[(i + 1) % len(solution)]]
               for i in range(len(solution)))

def createNewSolution(solution):
    new_solution = solution.copy()
    i, j = random.sample(range(len(new_solution)), 2)
    new_solution[i], new_solution[j] = new_solution[j], new_solution[i]
    return new_solution

def simulatedAnnealing(D, iters):
    solution = initialize(len(D))
    value = calcSolutionValue(solution, D)
    best_solution = solution.copy()
    best_value = value

    for i in range(1, iters + 1):
        new_solution = createNewSolution(solution)
        new_value = calcSolutionValue(new_solution, D)
        if new_value < value or random.random() < 1 / math.sqrt(i):
            solution, value = new_solution, new_value
        if value < best_value:
            best_solution, best_value = solution.copy(), value

    return best_value, best_solution
```

Za malu matricu optimalna vrednost je `7`, a ruta je ciklus
`0 -> 2 -> 1 -> 3 -> 0`.

## JAN1 — 02: PSO za Ackley-jevu funkciju

```python
import random
import numpy as np
import matplotlib.pyplot as plt

class Particle:
    def __init__(self, objective, bounds, w, c1, c2):
        self.objective = objective
        self.bounds = bounds
        self.w, self.c1, self.c2 = w, c1, c2
        self.position = np.array(
            [random.uniform(lo, hi) for lo, hi in bounds], dtype=float)
        self.velocity = np.array(
            [random.uniform(-(hi - lo), hi - lo) for lo, hi in bounds],
            dtype=float)
        self.currentValue = objective(self.position)
        self.bestPosition = self.position.copy()
        self.bestValue = self.currentValue

    def updateVelocity(self, globalBestPosition):
        r1 = np.random.random(len(self.position))
        r2 = np.random.random(len(self.position))
        self.velocity = (
            self.w * self.velocity
            + self.c1 * r1 * (self.bestPosition - self.position)
            + self.c2 * r2 * (globalBestPosition - self.position)
        )

    def updatePosition(self, globalBestPosition, globalBestValue):
        self.updateVelocity(globalBestPosition)
        self.position += self.velocity
        for i, (lo, hi) in enumerate(self.bounds):
            self.position[i] = np.clip(self.position[i], lo, hi)
        self.currentValue = self.objective(self.position)
        if self.currentValue < self.bestValue:
            self.bestValue = self.currentValue
            self.bestPosition = self.position.copy()

def pso(numParticles, iters):
    particles = [Particle(ackley, bounds, 0.75, 1, 2)
                 for _ in range(numParticles)]
    global_best = min(particles, key=lambda p: p.bestValue)
    global_position = global_best.bestPosition.copy()
    global_value = global_best.bestValue
    history = []

    for _ in range(iters):
        for particle in particles:
            particle.updatePosition(global_position, global_value)
            if particle.bestValue < global_value:
                global_value = particle.bestValue
                global_position = particle.bestPosition.copy()
        history.append(global_value)

    plt.plot(history)
    plt.xlabel("iteracija")
    plt.ylabel("najbolja vrednost")
    plt.show()
    return global_position, global_value
```

## JAN1 — 03: CIFAR-10 konvolutivna mreža

```python
import numpy as np
from keras.datasets import cifar10
from keras.models import Sequential
from keras.layers import Conv2D, Dense, MaxPooling2D, Flatten, Dropout
from keras.losses import SparseCategoricalCrossentropy
from matplotlib import pyplot as plt

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
x_train, y_train = x_train[:10000], y_train[:10000].ravel()
x_test, y_test = x_test[:1000], y_test[:1000].ravel()
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

def make_model(dropout=False):
    layers = [
        Conv2D(32, (3, 3), activation="relu", input_shape=x_train.shape[1:]),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
    ]
    if dropout:
        layers.append(Dropout(0.2))
    layers += [
        Conv2D(64, (3, 3), activation="relu"),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
    ]
    if dropout:
        layers.append(Dropout(0.2))
    layers += [Flatten(), Dense(64, activation="relu")]
    if dropout:
        layers.append(Dropout(0.2))
    layers.append(Dense(10, activation="softmax"))
    model = Sequential(layers)
    model.compile(
        optimizer="adam",
        loss=SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model

model = make_model()
history = model.fit(
    x_train, y_train, batch_size=64, epochs=10, validation_split=0.2
)
model.evaluate(x_test, y_test)

model_dropout = make_model(dropout=True)
history_dropout = model_dropout.fit(
    x_train, y_train, batch_size=64, epochs=10, validation_split=0.2
)
model_dropout.evaluate(x_test, y_test)

def plot_history(h, metric, ylabel):
    plt.plot(h.history[metric], label="obučavanje")
    plt.plot(h.history["val_" + metric], label="validacija")
    plt.xlabel("epoha")
    plt.ylabel(ylabel)
    plt.legend()
    plt.show()

plot_history(history, "loss", "greška")
plot_history(history, "accuracy", "tačnost")
plot_history(history_dropout, "loss", "greška")
plot_history(history_dropout, "accuracy", "tačnost")
```

Model sa dropout-om se obično bolje generalizuje: validaciona greška i
tačnost su merodavnije od trening krivih. Ako su trening i validacioni
rezultati slični, nema izraženog overfitting-a; ako trening rezultat
nastavlja da se poboljšava, a validacioni stagnira ili se pogoršava,
dropout je prikladniji.

## JAN2 — 01: genetski algoritam za zbir podskupa

```python
import random

class Individual:
    def __init__(self, array, target):
        self.array = array.copy()
        self.target = target
        self.code = self.initialize(len(array))
        self.fitness = self.calculateFitness()

    def initialize(self, n):
        code = [random.randint(0, 1) for _ in range(n)]
        if not any(code):
            code[random.randrange(n)] = 1
        return code

    def __lt__(self, other):
        return self.fitness < other.fitness

    def invert(self, index=None):
        if index is None:
            index = random.randrange(len(self.code))
        self.code[index] = 1 - self.code[index]

    def calculateFitness(self):
        value = sum(x * bit for x, bit in zip(self.array, self.code))
        if not any(self.code):
            return -abs(self.target) - 1
        return -abs(self.target - value)

def selection(population, size):
    return max(random.sample(population, size))

def crossover(parent1, parent2, child1, child2):
    point = random.randrange(1, len(parent1.code))
    child1.code = parent1.code[:point] + parent2.code[point:]
    child2.code = parent2.code[:point] + parent1.code[point:]
    child1.fitness = child1.calculateFitness()
    child2.fitness = child2.calculateFitness()

def mutation(individual, probability):
    for i in range(len(individual.code)):
        if random.random() < probability:
            individual.invert(i)
    individual.fitness = individual.calculateFitness()

POPULATION_SIZE = 100
SELECTION_SIZE = 6
MUTATION_PROB = 0.05
ELITISM_SIZE = int(0.30 * POPULATION_SIZE)
MAX_ITER = 500

population = [Individual(array, target) for _ in range(POPULATION_SIZE)]
for _ in range(MAX_ITER):
    population.sort(reverse=True)
    new_population = population[:ELITISM_SIZE]
    while len(new_population) < POPULATION_SIZE:
        p1 = selection(population, SELECTION_SIZE)
        p2 = selection(population, SELECTION_SIZE)
        c1 = Individual(array, target)
        c2 = Individual(array, target)
        crossover(p1, p2, c1, c2)
        mutation(c1, MUTATION_PROB)
        mutation(c2, MUTATION_PROB)
        new_population.extend([c1, c2])
    population = new_population[:POPULATION_SIZE]

bestIndividual = max(population)
bestSubset = [x for x, bit in zip(array, bestIndividual.code) if bit]
bestSubset, sum(bestSubset), bestIndividual.fitness
```

Za dati primer jedno optimalno rešenje je `[23, 8, 3]`, sa sumom `34`.

## JAN2 — 02: Barzilai–Borwein metoda

```python
import numpy as np
from scipy import optimize as opt

def barzilai_borwein(f, grad, x0, gamma0, max_iterations, epsilon):
    x_prev = np.asarray(x0, dtype=float).copy()
    g_prev = np.asarray(grad(x_prev), dtype=float)
    if np.linalg.norm(g_prev) < epsilon:
        return x_prev, 0

    x = x_prev - gamma0 * g_prev
    for iteration in range(1, max_iterations + 1):
        g = np.asarray(grad(x), dtype=float)
        if np.linalg.norm(g) < epsilon:
            return x, iteration
        dx = x - x_prev
        dg = g - g_prev
        denominator = np.dot(dg, dg)
        if denominator == 0:
            gamma = gamma0
        else:
            gamma = np.dot(dx, dg) / denominator
        if gamma <= 0 or not np.isfinite(gamma):
            gamma = gamma0
        x_prev, g_prev = x, g
        x = x - gamma * g
    return x, max_iterations

def rosenbrock(x):
    a, b = x
    return (1 - a)**2 + 100 * (b - a**2)**2

def rosenbrock_gradient(x):
    a, b = x
    return np.array([
        -2 * (1 - a) - 400 * a * (b - a**2),
        200 * (b - a**2),
    ])

x0 = np.array([2.1, 1.3])
x_bb, iterations = barzilai_borwein(
    rosenbrock, rosenbrock_gradient, x0,
    gamma0=0.01, max_iterations=100, epsilon=1e-8
)
print(x_bb, rosenbrock(x_bb), iterations)

comparison = opt.minimize(
    rosenbrock, x0, jac=rosenbrock_gradient, method="BFGS"
)
print(comparison.x, comparison.fun)
```

Minimum Rosenbrock-ove funkcije je u tački `(1, 1)`, gde je vrednost
funkcije `0`. Zbog ograničenja od 100 iteracija BB rezultat može biti
manje precizan od `scipy.optimize.minimize`, ali treba da konvergira ka
istoj tački.

## JAN2 — 03: linearna regresija prodaje kafe

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

train = pd.read_csv("coffee.csv")
validation = pd.read_csv("coffee_validation.csv")

plt.scatter(train["ShelfSpace"], train["Sales"])
plt.xlabel("širina police")
plt.ylabel("prodaja")
plt.show()

# Tačke imaju približno linearan trend, pa je linearni model opravdan.
X = train[["ShelfSpace"]]
y = train["Sales"]
model = LinearRegression().fit(X, y)

# Isti model bez scikit-learn-a: normalna jednačina.
xs = X.to_numpy(dtype=float).ravel()
ys = y.to_numpy(dtype=float)
A = np.column_stack((np.ones(len(xs)), xs))
w = np.linalg.lstsq(A, ys, rcond=None)[0]

def predict_manual(x):
    return w[0] + w[1] * np.asarray(x)

pred = model.predict(validation[["ShelfSpace"]])
pred_manual = predict_manual(validation["ShelfSpace"])
print("sklearn:", model.intercept_, model.coef_[0])
print("ručno:", w)
print("MAE:", mean_absolute_error(validation["Sales"], pred))
print("MSE:", mean_squared_error(validation["Sales"], pred))
print("RMSE:", np.sqrt(mean_squared_error(validation["Sales"], pred)))
print("R2:", r2_score(validation["Sales"], pred))
```

## JUN1 — 01: p-medijana i lokalna pretraga

```python
import random

def initialize(n, p):
    if not 0 < p <= n:
        raise ValueError("mora važiti 0 < p <= n")
    return random.sample(range(n), p)

def calcSolutionValue(solution, C):
    return sum(min(C[i][j] for j in solution) for i in range(len(C)))

def createNewSolution(solution, n=None):
    if n is None:
        n = max(solution) + 1
    new_solution = solution.copy()
    selected = random.randrange(len(new_solution))
    unused = [j for j in range(n) if j not in new_solution]
    if unused:
        new_solution[selected] = random.choice(unused)
    return new_solution

def localSearch(C, p, iters):
    current = initialize(len(C[0]), p)
    current_value = calcSolutionValue(current, C)
    best = current.copy()
    best_value = current_value

    for _ in range(iters):
        candidate = createNewSolution(current, len(C[0]))
        candidate_value = calcSolutionValue(candidate, C)
        if candidate_value < current_value:
            current, current_value = candidate, candidate_value
            if current_value < best_value:
                best, best_value = current.copy(), current_value
    return best_value, best
```

Za matricu iz zadatka optimum je `9`, sa otvorenim resursima `2` i `3`
(treći i četvrti resurs, indeksirano od nule).

## Potpun pregled primenljivosti metoda 01–07

Sledeća tabela razlikuje direktnu primenu metode od veštačke
transformacije problema:

| Zadatak | 01: linearna algebra | 02: LP | 03: lokalna pretraga / SA / VNS | 04: GA | 05: GP | 06: PSO | 07: ACO |
|---|---|---|---|---|---|---|---|
| TSP | nije primenljivo | nije primenljivo | direktno | moguće uz permutacioni kod | nije primenljivo | nije direktno primenljivo | direktno |
| Ackley | nije primenljivo | nije primenljivo | direktno | moguće uz realni kod | nije primenljivo | direktno | nije direktno primenljivo |
| zbir podskupa | nije primenljivo | nije egzaktno bez celobrojnog LP-a | direktno | direktno | nije primenljivo | moguće kao binarni PSO | nije direktno primenljivo |
| p-medijana | nije primenljivo | nije egzaktno bez binarnih promenljivih | direktno | direktno uz popravku `p` | nije primenljivo | moguće kao binarni PSO | nije direktno primenljivo |

`01.ipynb` obrađuje najmanje kvadrate, a `05.ipynb` genetsko
programiranje/simboličku regresiju, pa nijedna od te dve metode nema
prirodnu ulogu u ova četiri zadatka. `02.ipynb` koristi linearno
programiranje sa realnim promenljivama; binarne/permutacione verzije
nisu ista metoda. Za TSP je `07.ipynb` prirodni izbor, za Ackley
`06.ipynb`, a za preostale diskretne probleme `03.ipynb` i `04.ipynb`.

### Metode iz `03.ipynb` za sva četiri tipa problema

Osnovni obrazac iz sveske 03 je: predstavi rešenje, napravi suseda,
izračunaj cilj i prihvati samo poboljšanje (lokalna pretraga), ili
ponekad prihvati lošije rešenje (simulirano kaljenje).

```python
import math
import random
import numpy as np

def tsp_value(solution, D):
    return sum(D[solution[i]][solution[(i + 1) % len(solution)]]
               for i in range(len(solution)))

def median_value(solution, C):
    return sum(min(C[i][j] for j in solution) for i in range(len(C)))

def local_search_tsp(D, iters=1000):
    s = list(range(len(D)))
    random.shuffle(s)
    value = tsp_value(s, D)
    for _ in range(iters):
        i, j = random.sample(range(len(s)), 2)
        candidate = s.copy()
        candidate[i], candidate[j] = candidate[j], candidate[i]
        candidate_value = tsp_value(candidate, D)
        if candidate_value < value:
            s, value = candidate, candidate_value
    return value, s

def simulated_annealing_tsp(D, iters=1000):
    s = list(range(len(D)))
    random.shuffle(s)
    value = tsp_value(s, D)
    best, best_value = s.copy(), value
    for i in range(1, iters + 1):
        candidate = s.copy()
        a, b = random.sample(range(len(s)), 2)
        candidate[a], candidate[b] = candidate[b], candidate[a]
        candidate_value = tsp_value(candidate, D)
        if (candidate_value < value
                or random.random() < 1 / math.sqrt(i)):
            s, value = candidate, candidate_value
        if value < best_value:
            best, best_value = s.copy(), value
    return best_value, best

def simulated_annealing_ackley(f, bounds, iters=1000):
    x = np.array([random.uniform(lo, hi) for lo, hi in bounds])
    value = f(x)
    best, best_value = x.copy(), value
    for i in range(1, iters + 1):
        candidate = x + np.random.normal(0, 0.5, len(x))
        candidate = np.clip(candidate,
                            [lo for lo, _ in bounds],
                            [hi for _, hi in bounds])
        candidate_value = f(candidate)
        if (candidate_value < value
                or random.random() < 1 / math.sqrt(i)):
            x, value = candidate, candidate_value
        if value < best_value:
            best, best_value = x.copy(), value
    return best, best_value

def local_search_subset(array, target, iters=1000):
    code = np.random.randint(0, 2, len(array))
    if not code.any():
        code[random.randrange(len(code))] = 1
    value = abs(target - np.dot(code, array))
    for _ in range(iters):
        candidate = code.copy()
        candidate[random.randrange(len(code))] ^= 1
        if not candidate.any():
            continue
        candidate_value = abs(target - np.dot(candidate, array))
        if candidate_value < value:
            code, value = candidate, candidate_value
    return [x for x, bit in zip(array, code) if bit], value

def local_search_p_median(C, p, iters=1000):
    opened = random.sample(range(len(C[0])), p)
    value = median_value(opened, C)
    for _ in range(iters):
        candidate = opened.copy()
        selected = random.randrange(p)
        unused = [j for j in range(len(C[0])) if j not in candidate]
        candidate[selected] = random.choice(unused)
        candidate_value = median_value(candidate, C)
        if candidate_value < value:
            opened, value = candidate, candidate_value
    return value, opened
```

Poziv je isti obrazac za svaki zadatak: `local_search_tsp(D)`,
`simulated_annealing_ackley(ackley, bounds)`,
`local_search_subset(array, target)` i `local_search_p_median(C, p)`.

### Binarni PSO iz `06.ipynb` za diskretne zadatke

PSO iz `06.ipynb` je prirodno realan. Za zbir podskupa i p-medijanu
može se primeniti binarna varijanta: brzina se prevodi u verovatnoću
jedinice sigmoidnom funkcijom, a za p-medijanu se kod nakon toga
popravlja na tačno `p` jedinica.

```python
def binary_pso(objective, size, iters, exact_ones=None, particles=30):
    positions = np.random.randint(0, 2, (particles, size))
    if exact_ones is not None:
        positions = np.array([repair(x, exact_ones) for x in positions])
    velocities = np.random.uniform(-1, 1, (particles, size))
    local_positions = positions.copy()
    local_values = np.array([objective(x) for x in positions])
    best_index = np.argmin(local_values)
    global_position = positions[best_index].copy()
    global_value = local_values[best_index]

    for _ in range(iters):
        for i in range(particles):
            velocities[i] = (
                0.2 * velocities[i]
                + np.random.random(size) * (local_positions[i] - positions[i])
                + 1.5 * np.random.random(size)
                * (global_position - positions[i])
            )
            probability = 1 / (1 + np.exp(-velocities[i]))
            positions[i] = (np.random.random(size) < probability).astype(int)
            if exact_ones is not None:
                positions[i] = repair(positions[i], exact_ones)
            value = objective(positions[i])
            if value < local_values[i]:
                local_positions[i] = positions[i].copy()
                local_values[i] = value
                if value < global_value:
                    global_position = positions[i].copy()
                    global_value = value
    return global_position, global_value

subset_objective = lambda code: abs(target - np.dot(code, array))
code, error = binary_pso(subset_objective, len(array), 500)

median_objective = lambda code: sum(
    min(row[j] for j in np.flatnonzero(code)) for row in C
)
code, value = binary_pso(median_objective, len(C[0]), 500, exact_ones=p)
```

Za TSP se ovaj binarni PSO ne može direktno koristiti, jer TSP zahteva
permutaciju, a ne binarni vektor; potrebna je posebna permutaciona PSO
varijanta koja nije obrađena u `06.ipynb`.

## JUN1 — 02: fazi upravljanje brzinom

```python
import numpy as np
from enum import Enum, unique

class FuzzyInput:
    def __init__(self, name, xs, ys, x0):
        self.name = name
        self.points = list(zip(xs, ys))
        self.mu = self.calcMu(x0)

    def calcMu(self, x0):
        points = self.points
        if x0 < points[0][0] or x0 > points[-1][0]:
            return 0.0
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            if x1 <= x0 <= x2:
                if x2 == x1:
                    return float(max(y1, y2))
                t = (x0 - x1) / (x2 - x1)
                return float(y1 + t * (y2 - y1))
        return 0.0

class FuzzyOutput:
    def __init__(self, name, xs, ys):
        self.name = name
        self.points = list(zip(xs, ys))
        self.mu = 0.0
        self.c = (xs[0] + xs[-1]) / 2

@unique
class LogicOp(Enum):
    AND = 0
    OR = 1

class Rule:
    def __init__(self, input1, input2, output, operator):
        self.input1, self.input2, self.output = input1, input2, output
        if operator == LogicOp.AND:
            strength = min(input1.mu, input2.mu)
        else:
            strength = max(input1.mu, input2.mu)
        output.mu = max(output.mu, strength)

temperatura = [
    FuzzyInput("hladno", [5, 10], [1, 0], 16),
    FuzzyInput("umereno", [5, 10, 15, 20], [0, 1, 1, 0], 16),
    FuzzyInput("toplo", [15, 20], [0, 1], 16),
]
oblacnost = [
    FuzzyInput("mala", [10, 25], [1, 0], 81),
    FuzzyInput("srednja", [10, 25, 75, 90], [0, 1, 1, 0], 81),
    FuzzyInput("velika", [75, 90], [0, 1], 81),
]
brzina = [
    FuzzyOutput("sporo", [20, 40], [1, 0]),
    FuzzyOutput("srednje", [20, 40, 80, 120], [0, 1, 1, 0]),
    FuzzyOutput("brzo", [80, 120], [0, 1]),
]

pravila = [
    Rule(temperatura[2], oblacnost[0], brzina[2], LogicOp.AND),
    Rule(temperatura[0], oblacnost[2], brzina[0], LogicOp.OR),
    Rule(temperatura[0], oblacnost[1], brzina[1], LogicOp.AND),
]

aktivne = [x for x in brzina if x.mu > 0]
resenje = sum(x.mu * x.c for x in aktivne) / sum(x.mu for x in aktivne)
print(resenje)
```

Za zadate vrednosti aktivno je pravilo za sporu vožnju sa jačinom `0.4`,
pa ovaj diskretni centroidni obračun daje brzinu `30 km/h`.

## JUN1 — 03: Fashion-MNIST potpuno povezana mreža

```python
import numpy as np
from keras.datasets import fashion_mnist
from keras.models import Sequential
from keras.layers import Flatten, Dense
from keras.losses import SparseCategoricalCrossentropy
from matplotlib import pyplot as plt

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
print(x_train.shape, x_test.shape)
print(x_train[0].shape, x_test[0].shape)

x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255

class_names = [
    "majica", "pantalone", "džemper", "haljina", "kaput",
    "sandalе", "košulja", "patika", "torba", "čizma",
]

fig, axes = plt.subplots(3, 3)
for i, ax in enumerate(axes.flat):
    ax.imshow(x_test[i], cmap="gray")
    ax.set_title(class_names[y_test[i]])
    ax.axis("off")
plt.tight_layout()
plt.show()

model = Sequential([
    Flatten(input_shape=x_train.shape[1:]),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax"),
])
model.compile(
    optimizer="adam",
    loss=SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)
history = model.fit(
    x_train, y_train, batch_size=64, epochs=10, validation_split=0.2
)
model.evaluate(x_test, y_test)

fig, axes = plt.subplots(3, 3)
predictions = model.predict(x_test[:9], verbose=0).argmax(axis=1)
for i, ax in enumerate(axes.flat):
    ax.imshow(x_test[i], cmap="gray")
    ax.set_title(
        f"stvarno: {class_names[y_test[i]]}\n"
        f"predikcija: {class_names[predictions[i]]}"
    )
    ax.axis("off")
plt.tight_layout()
plt.show()
```
