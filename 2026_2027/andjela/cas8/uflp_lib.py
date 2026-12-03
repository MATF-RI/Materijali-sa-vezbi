import numpy as np 
import random
from copy import deepcopy
from uflp_utils import read_bk_instance 

# Brojac evaluacija svakog optimizacionog algoritma 
evaluationCount = 0
history = []

def resetParameters():
    global evaluationCount, history
    evaluationCount = 0
    history = []


def isFeasible(solution):
    return sum(solution) > 0

def initialize(n: int):
    sol = np.array([random.random() < 0.25 for _ in range(n)])
    
    if not isFeasible(sol):
        sol[random.randrange(len(sol))] = True
    return sol

def calcSolutionValue(solution, costs, facilityCost):
    global evaluationCount, history
    evaluationCount += 1
    total_cost = solution @ facilityCost
    
    built = np.where(solution)[0]
    
    total_cost += costs[:, built].min(axis = 1).sum()
    
    if len(history) == 0:
        history.append(total_cost)
    else:
        history.append(min(history[-1], total_cost))    
    return total_cost

def flipBit(solution):
    k = random.randrange(len(solution))
    solution[k] = not solution[k]

    while not isFeasible(solution):
        solution[k] = not solution[k]
        k = random.randrange(len(solution))
        solution[k] = not solution[k]
    return k

def shaking(solution, k):
    swaps = random.sample(range(len(solution)), k)

    for i in swaps:
        solution[i] = not solution[i]
    return swaps

def localSearchFirstImprovement(costs, facilityCost):
    """
    Lokalna pretraga sa prvim poboljšanjem rešenja.
    """
    global evaluationCount, history
    resetParameters()

    sol = initialize(len(facilityCost))
    value = calcSolutionValue(sol, costs, facilityCost)
    
    while True:
        currValue = value
        
        for i in range(len(sol)):
            sol[i] = not sol[i]
            
            if not isFeasible(sol):
                sol[i] = not sol[i]
                continue
            
            newValue = calcSolutionValue(sol, costs, facilityCost)
            
            if newValue < value:
                value = newValue
                improved = False
                break
            else:
                sol[i] = not sol[i]
        
        if currValue == value:
            break
    return sol, value

def localSearch(costs, facilityCost, numIters):
    global evaluationCount, history
    resetParameters()

    sol = initialize(len(facilityCost))
    value = calcSolutionValue(sol, costs, facilityCost)

    for _ in range(numIters):
        k = flipBit(sol)
        newValue = calcSolutionValue(sol, costs, facilityCost)

        if newValue < value:
            value = newValue
        else:
            sol[k] = not sol[k]
    
    return sol, value

def sa(costs, facilityCost, numIters, T = 100, alpha = 0.995):
    global evaluationCount, history
    resetParameters()

    # po zelji zameniti T i alpha sa funkcijom zavisnom od broja iteracija 

    sol = initialize(len(facilityCost))
    currValue = calcSolutionValue(sol, costs, facilityCost)

    bestSol = sol.copy()
    bestValue = currValue

    for _ in range(numIters):
        k = flipBit(sol)
        newValue = calcSolutionValue(sol, costs, facilityCost)

        if newValue < currValue:
            currValue = newValue
            if newValue < bestValue:
                bestValue = newValue
                bestSol = sol.copy()
        else:
            if random.random() < np.exp((currValue - newValue) / T):
                currValue = newValue
                currSol = sol.copy()
            else:
                sol[k] = not sol[k]

        T *= alpha
    return bestSol, bestValue

def localSearchForVNS(costs, facilityCost, solution, value):
    while True:
        currValue = value
        
        for i in range(len(solution)):
            solution[i] = not solution[i]
            
            if not isFeasible(solution):
                solution[i] = not solution[i]
                continue
            
            newValue = calcSolutionValue(solution, costs, facilityCost)
            
            if newValue < value:
                value = newValue
                improved = False
                break
            else:
                solution[i] = not solution[i]
        
        if currValue == value:
            break
    return value

def VNS(costs, facilityCost, numIters, maxLevel):
    global evaluationCount, history
    resetParameters()

    sol = initialize(len(facilityCost))
    value = calcSolutionValue(sol, costs, facilityCost)

    for _ in range(numIters):
        level = 1 

        while level <= maxLevel:
            swaps = shaking(sol, level)
            newSol = sol.copy()

            if not isFeasible(sol):
                for i in swaps:
                    sol[i] = not sol[i]
                level += 1
                continue 
            
            newValue = localSearchForVNS(costs, facilityCost, newSol, calcSolutionValue(newSol, costs, facilityCost))

            if newValue < value:
                value = newValue
                sol = newSol.copy()
                level = 1
            else:
                for i in swaps:
                    sol[i] = not sol[i]
                level += 1
    return sol, value

class Individual:
    def __init__(self, numResources, costs, facilityCost):
        self.code = initialize(numResources)
        self.fitness = self.calcFitness(costs, facilityCost) # ili samo direktno pozvati calcSoltuionValue
        
    def calcFitness(self, costs, facilityCost):
        return calcSolutionValue(self.code, costs, facilityCost) 
    
    def __lt__(self, other):
        return self.fitness < other.fitness

def tournamentSelection(population, tournamentSize):
    chosen = random.sample(population, tournamentSize)
    
    chosen = sorted(chosen, key = lambda x: x.fitness)
    
    return chosen[0], chosen[1]


def crossover(parent1, parent2):
    child1 = deepcopy(parent1)
    child2 = deepcopy(parent2)
    
    for i in range(len(child1.code)):
        if random.random() > 0.5:
            child1.code[i] = parent2.code[i]
            child2.code[i] = parent1.code[i]
    return child1, child2

def mutation(child, mutationProb):
    for i in range(len(child.code)):
        if random.random() < mutationProb:
            child.code[i] = not child.code[i]

    if not isFeasible(child.code):
        child.code[random.randrange(len(child.code))] = True

def ga(costs, facilityCost, numResources, popuationSize, numGenerations, elitismSize, mutationProb):
    global evaluationCount, history
    resetParameters()

    population = [Individual(numResources, costs, facilityCost) for _ in range(popuationSize)]
    
    if elitismSize < 0:
        elitismSize = abs(elitismSize)
    elitism = int(popuationSize * elitismSize)
    
    if (popuationSize - elitism) % 2:
        elitism += 1
    
    for _ in range(numGenerations):
        population = sorted(population, key = lambda x: x.fitness)
        new_population = deepcopy(population[:elitism])
        
        for i in range(int((popuationSize - elitism) / 2)):
            parent1, parent2 = tournamentSelection(population, 10)
            
            child1, child2 = crossover(parent1, parent2)
            mutation(child1, mutationProb)
            mutation(child2, mutationProb)
            
            child1.fitness = child1.calcFitness(costs, facilityCost)
            child2.fitness = child2.calcFitness(costs, facilityCost)
            
            new_population.append(child1)
            new_population.append(child2)
            
        population = deepcopy(new_population)
    best = min(population, key= lambda x: x.fitness)
    return best.code, best.fitness

class Particle:
    globalBestPos = None
    globalBestVal = float('inf')
    
    def __init__(self, costs, facilityCost, bounds,objective, w, c1, c2):
        self.pos = initialize(len(facilityCost))
        self.currVal = objective(self.pos, costs, facilityCost)
        self.objective = objective
        
        self.bestVal = self.currVal
        self.bestPos = self.pos.copy()
        
        random_point = np.random.uniform(low = bounds[0][0], high = bounds[0][1], size = len(bounds))
        self.velocity = random_point - self.pos
        
        if self.bestVal < Particle.globalBestVal:
            Particle.globalBestVal = self.bestVal
            Particle.globalBestPos = self.bestPos.copy()
            
        self.w = w
        self.c1 = c1
        self.c2 = c2

        self.costs = costs
        self.facilityCost = facilityCost
        
        self.bounds = bounds
        
    def move(self):
        probabilities = 1 / (1 + np.exp(-self.velocity))
        self.pos = np.random.random(size=len(self.pos)) < probabilities

        if not isFeasible(self.pos):
            self.pos[random.randrange(len(self.pos))] = True
        
        inertia = self.velocity * self.w
        
        cognitive_inteligence = self.c1 * (self.bestPos.astype(int) - self.pos.astype(int)) * np.random.random(size=len(self.pos))
        social_inteligence = self.c2 * (Particle.globalBestPos.astype(int) - self.pos.astype(int)) * np.random.random(size=len(self.pos))
        
        self.velocity = inertia + cognitive_inteligence + social_inteligence
        
        self.currVal = self.objective(self.pos, self.costs, self.facilityCost)
        if self.currVal < self.bestVal:
            self.bestPos = self.pos.copy()
            self.bestVal = self.currVal
            
            if Particle.globalBestVal > self.bestVal:
                Particle.globalBestVal = self.bestVal
                Particle.globalBestPos = self.bestPos.copy()

def pso(costs, facilityCost, numIters, swarmSize, bounds, objective, w, c1, c2):
    global evaluationCount, history
    resetParameters()

    Particle.globalBestPos = None
    Particle.globalBestVal = float('inf')

    swarm = [Particle(costs, facilityCost, bounds, objective, w, c1, c2) for i in range(swarmSize)]
    
    for _ in range(numIters):
        for particle in swarm:
            particle.move()
    
    return Particle.globalBestPos, Particle.globalBestVal