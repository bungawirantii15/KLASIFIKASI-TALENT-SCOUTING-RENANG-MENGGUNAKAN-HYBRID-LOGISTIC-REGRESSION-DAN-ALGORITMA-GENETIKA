import numpy as np 
import random
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

class GeneticFeatureSelector:
    def __init__(self, X, y, X_val, y_val, population_size, generations, mutation_rate, crossover_rate, C, solver):
        self.X = X
        self.y = y
        self.X_val = X_val
        self.y_val = y_val
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.C = C
        self.solver = solver    
        self.n_features = X.shape[1]
     
    #inisialisasi populasi
    def init_population(self):
        return np.random.randint(0, 2, size=(self.population_size, self.n_features))

    #fitness dihitung menggunakan logistic regression
    def fitness(self, chromosome):
        if chromosome.sum() == 0:
            return 0
        X_sel = self.X.iloc[:, chromosome == 1]
        X_val_sel = self.X_val.iloc[:, chromosome == 1]
        model = LogisticRegression(max_iter=300, solver=self.solver, C=self.C, random_state=42)
        model.fit(X_sel, self.y)
        pred = model.predict(X_val_sel)
        return accuracy_score(self.y_val, pred)

    # 3. Seleksi: Roulette Wheel Selection ->mempertahankan individu baik tanpa menghilangkan keberagaman populasi.
    def selection(self, population, fitness_scores):
        if np.sum(fitness_scores) == 0:
            idx = np.random.choice(len(population), size=2, replace=False)
            return population[idx]

        probabilities = fitness_scores / np.sum(fitness_scores)
        idx = np.random.choice(len(population), size=2, replace=False, p=probabilities)
        return population[idx]

    #mutation setelah crossover
    def mutate(self, chromosome):
        for i in range(self.n_features):
            if random.random() < self.mutation_rate:
                chromosome[i] = 1 - chromosome[i]

        return chromosome

    #crossover -> menggabungkan solusi-solusi baik
    def crossover(self, parent1, parent2):
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        point = random.randint(1, self.n_features - 1)
        child1 = np.append(parent1[:point], parent2[point:])
        child2 = np.append(parent2[:point], parent1[point:])
        return child1, child2

    #evolusi GA 
    def evolve(self):
        population = self.init_population()
        best_chromosome = None
        best_score = 0

        for gen in range(1, self.generations + 1):  #ulangi proses evolusi sebanyak jumlah generasi
            fitness_scores = np.array([self.fitness(ind) for ind in population])
            best_idx = np.argmax(fitness_scores)

            if fitness_scores[best_idx] > best_score:
                best_score = fitness_scores[best_idx]
                best_chromosome = population[best_idx]

            print(f"Generasi {gen:02d} | Fitness terbaik saat ini: {best_score:.4f}")

            #ELITISME
            elitism_count = max(1, int(self.population_size * 0.20))
            top_idx = np.argsort(fitness_scores)[-elitism_count:]
            elite_individuals = [population[i].copy() for i in top_idx]

            children = elite_individuals.copy()
            
            # Seleksi parent & menghasilkan anak baru
            while len(children) < self.population_size:
                parents = self.selection(population, fitness_scores)

                p1 = parents[np.random.randint(0, 2)]
                p2 = parents[np.random.randint(0, 2)]

                c1, c2 = self.crossover(p1, p2)

                children.append(self.mutate(c1))

                if len(children) < self.population_size:
                    children.append(self.mutate(c2))

            population = np.array(children)

        print("\nFitur terbaik ditemukan ✅")
        print("Subset fitur terbaik:\n", best_chromosome)
        print("Fitness terbaik:", best_score)

        return best_chromosome, best_score

def train_hybrid_ga_lr(X_train, X_test, X_val, y_train, y_test, y_val, C_val, solver, pop, gen, mutation, crossover):

    ga = GeneticFeatureSelector(
        X_train, y_train,
        X_val, y_val,
        population_size=pop,
        generations=gen,
        mutation_rate=mutation,
        crossover_rate=crossover,
        C=C_val,
        solver = solver

    )

    best, best_fitness = ga.evolve()
    selected_features = X_train.columns[best == 1]

    model = LogisticRegression(C=C_val, solver=solver, max_iter=300, random_state=42)
    model.fit(X_train[selected_features], y_train)

    pred = model.predict(X_test[selected_features])
    acc = accuracy_score(y_test, pred)

    return acc, pred, selected_features, best_fitness