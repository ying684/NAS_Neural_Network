# project/evolution/ga_search.py
import random
import numpy as np
from test_run import generate_random_chromosome
from training.evaluate import evaluate_fitness
from models.model_builder import SEARCH_SPACE

class GASearch:
    def __init__(self, pop_size, generations, mutation_rate=0.2):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.population = []
        
    def initialize_population(self):
        for _ in range(self.pop_size):
            self.population.append(generate_random_chromosome())
            
    def mutate(self, chromosome):
        """Đột biến gen cho kiến trúc Block-based."""
        mutated = list(chromosome)
        
        # 1. Đột biến số lượng block
        if random.random() < self.mutation_rate:
            mutated[0] = random.choice(SEARCH_SPACE['num_blocks'])
            
        # 2. Đột biến cấu trúc bên trong các block (tối đa 5 blocks)
        for i in range(5):
            # Vị trí index của block_type là (1 + i*2), của filters là (2 + i*2)
            
            # Đột biến loại block (Standard, ResNet, MobileNet)
            if random.random() < self.mutation_rate:
                mutated[1 + i*2] = random.choice(SEARCH_SPACE['block_types'])
                
            # Đột biến số lượng filters
            if random.random() < self.mutation_rate:
                mutated[2 + i*2] = random.choice(SEARCH_SPACE['filters'])
                
        return mutated
        
    def crossover(self, parent1, parent2):
        """Lai ghép 1 điểm."""
        # Chọn điểm cắt ngẫu nhiên từ index 1 đến 10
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
            
            # Đánh giá toàn bộ quần thể
            for i, chromo in enumerate(self.population):
                fit, acc, params = evaluate_fitness(chromo, x_train, y_train, x_val, y_val)
                fitness_scores.append(fit)
                
                # In log đẹp để copy vào báo cáo
                print(f"Model {i+1}: Blocks={chromo[0]} | Params={params:,} | Acc={acc:.4f} | Fit={fit:.4f}")
                
                if fit > best_overall_fitness:
                    best_overall_fitness = fit
                    best_overall_chromosome = chromo
                    
            # Chọn lọc & Lai ghép (Tournament Selection)
            next_generation = []
            while len(next_generation) < self.pop_size:
                tournament1 = random.sample(list(zip(self.population, fitness_scores)), 3)
                parent1 = max(tournament1, key=lambda item: item[1])[0]
                
                tournament2 = random.sample(list(zip(self.population, fitness_scores)), 3)
                parent2 = max(tournament2, key=lambda item: item[1])[0]
                
                child1, child2 = self.crossover(parent1, parent2)
                next_generation.extend([self.mutate(child1), self.mutate(child2)])
                
            # Cắt bớt nếu số lượng vượt quá pop_size do hàm extend
            self.population = next_generation[:self.pop_size]
            
        print(f"\n=> TÌM KIẾM HOÀN TẤT. BEST GEN: {best_overall_chromosome} (Fit: {best_overall_fitness:.4f})")
        return best_overall_chromosome