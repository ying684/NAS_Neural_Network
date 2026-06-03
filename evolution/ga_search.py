# project/evolution/ga_search.py
import random
import numpy as np
from test_run import generate_random_chromosome  # Tái sử dụng hàm sinh gen
from training.evaluate import evaluate_fitness
from models.model_builder import SEARCH_SPACE

class GASearch:
    def __init__(self, pop_size, generations, mutation_rate=0.1):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.population = []
        
    def initialize_population(self):
        for _ in range(self.pop_size):
            self.population.append(generate_random_chromosome())
            
    def mutate(self, chromosome):
        """Đột biến ngẫu nhiên một gen trong chuỗi."""
        mutated = list(chromosome)
        if random.random() < self.mutation_rate:
            # Đột biến số lớp
            mutated[0] = random.choice(SEARCH_SPACE['num_layers'])
            
        for i in range(3):
            # Đột biến số units
            if random.random() < self.mutation_rate:
                mutated[1 + i*2] = random.choice(SEARCH_SPACE['units'])
            # Đột biến activation
            if random.random() < self.mutation_rate:
                mutated[2 + i*2] = random.choice(SEARCH_SPACE['activations'])
        return mutated
        
    def crossover(self, parent1, parent2):
        """Lai ghép 1 điểm (Single-point crossover)."""
        crossover_point = random.randint(1, len(parent1) - 1)
        child1 = parent1[:crossover_point] + parent2[crossover_point:]
        child2 = parent2[:crossover_point] + parent1[crossover_point:]
        return child1, child2

    def search(self, x_train, y_train, x_val, y_val):
        self.initialize_population()
        best_overall_chromosome = None
        best_overall_fitness = -float('inf')
        
        for gen in range(self.generations):
            print(f"\n--- THẾ HỆ {gen + 1}/{self.generations} ---")
            fitness_scores = []
            
            # 1. Đánh giá toàn bộ quần thể
            for i, chromo in enumerate(self.population):
                fit, acc, params = evaluate_fitness(chromo, x_train, y_train, x_val, y_val)
                fitness_scores.append(fit)
                print(f"Model {i+1}: Gen {chromo} | Acc: {acc:.4f} | Params: {params} | Fit: {fit:.4f}")
                
                if fit > best_overall_fitness:
                    best_overall_fitness = fit
                    best_overall_chromosome = chromo
                    
            # 2. Chọn lọc (Tournament Selection)
            next_generation = []
            while len(next_generation) < self.pop_size:
                # Chọn ngẫu nhiên 3 cá thể, lấy cá thể tốt nhất làm cha mẹ
                tournament = random.sample(list(zip(self.population, fitness_scores)), 3)
                parent1 = max(tournament, key=lambda item: item[1])[0]
                tournament = random.sample(list(zip(self.population, fitness_scores)), 3)
                parent2 = max(tournament, key=lambda item: item[1])[0]
                
                # 3. Lai ghép và Đột biến
                child1, child2 = self.crossover(parent1, parent2)
                next_generation.append(self.mutate(child1))
                if len(next_generation) < self.pop_size:
                    next_generation.append(self.mutate(child2))
                    
            self.population = next_generation
            
        print(f"\n=> TÌM KIẾM HOÀN TẤT. BEST GEN: {best_overall_chromosome} (Fitness: {best_overall_fitness:.4f})")
        return best_overall_chromosome