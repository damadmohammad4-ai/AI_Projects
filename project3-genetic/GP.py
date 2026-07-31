# Import necessary libraries
import random
import math
import numpy as np
import matplotlib.pyplot as plt

# Define the function to approximate
def target_function(x):
    if(x < 0):
        return 3 * x
    else:
        return x**2 + x

# Define the terminal and functions
Terminal = ["x"]
Functions = ["+", "-", "*", "/", "sin", "cos"]

# Generate the initial population
def generate_individual(depth=3):
    if depth == 0 or (depth > 0 and random.random() < 0.5):
        return "x"
    else:
        func = random.choice(Functions)
        if func in ["sin", "cos"]:
            return [func, generate_individual(depth - 1)]
        else:
            return [func, generate_individual(depth - 1), generate_individual(depth - 1)]

# Calculating a function list
def calc_func_list(individual, x):
    if isinstance(individual, str):
        if individual == "x":
            return x
    elif isinstance(individual, list):
        func = individual[0]
        if func == "+":
            return calc_func_list(individual[1], x) + calc_func_list(individual[2], x)
        elif func == "-":
            return calc_func_list(individual[1], x) - calc_func_list(individual[2], x)
        elif func == "*":
            return calc_func_list(individual[1], x) * calc_func_list(individual[2], x)
        elif func == "/":
            denom = calc_func_list(individual[2], x)
            return calc_func_list(individual[1], x) / denom if denom != 0 else 1
        elif func == "sin":
            return math.sin(calc_func_list(individual[1], x))
        elif func == "cos":
            return math.cos(calc_func_list(individual[1], x))

# Fitness function
def fitness(individual, x_values, y_values):
    predictions = [calc_func_list(individual, x) for x in x_values]
    mse = np.mean([(y - pred)**2 for y, pred in zip(y_values, predictions)])
    return mse

# Crossover operation
def crossover(parent1, parent2):
    def is_terminal(node):
        return isinstance(node, str) or not isinstance(node, list)
    if is_terminal(parent1) or is_terminal(parent2):
        return random.choice([parent1, parent2])
    child = parent1.copy()
    if random.random() < 0.5:
        if len(parent1) > 1 and len(parent2) > 1:
            child[1] = crossover(parent1[1], parent2[1])
    else:
        if len(parent1) > 2 and len(parent2) > 2:
            child[2] = crossover(parent1[2], parent2[2])
    return child

# Mutation operation
def mutate(individual, depth=3):
    if random.random() < 0.1:
        return generate_individual(depth)
    if isinstance(individual, list):
        if len(individual) == 2:
            individual[1] = mutate(individual[1], depth - 1)
        elif len(individual) == 3:
            individual[1] = mutate(individual[1], depth - 1)
            individual[2] = mutate(individual[2], depth - 1)
    return individual

# Run the genetic programming algorithm
def genetic_programming(generations=50, population_size=100):
    population = [generate_individual() for _ in range(population_size)]
    x_values = np.linspace(-10, 10, 100)
    y_values = [target_function(x) for x in x_values]

    best_individual = None
    best_fitness = float("inf")

    for generation in range(generations):
        fitnesses = [fitness(ind, x_values, y_values) for ind in population]
        sorted_population = [ind for _, ind in sorted(zip(fitnesses, population), key=lambda item: item[0])]

        if fitnesses[0] < best_fitness:
            best_fitness = fitnesses[0]
            best_individual = sorted_population[0]

        print(f"Generation {generation}, Best Fitness: {best_fitness}")

        next_population = []
        for _ in range(population_size // 2):
            parent1, parent2 = random.choices(sorted_population[:population_size // 2], k=2)
            child1 = mutate(crossover(parent1, parent2))
            child2 = mutate(crossover(parent2, parent1))
            next_population.extend([child1, child2])

        population = next_population

    return best_individual

# Main execution
if __name__ == "__main__":
    best_program = genetic_programming()
    print("Approximated Func:", best_program)

    # Plot results
    x_values = np.linspace(-10, 10, 100)
    y_values = [target_function(x) for x in x_values]
    predictions = [calc_func_list(best_program, x) for x in x_values]

    plt.plot(x_values, y_values, label="Target Function")
    plt.plot(x_values, predictions, label="GP Approximation")
    plt.legend()
    plt.show()
