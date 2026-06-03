# project/test_run.py
import random
from models.model_builder import SEARCH_SPACE, decode_chromosome_to_model
from data.dataset import get_mnist_data
from training.evaluate import evaluate_fitness

def generate_random_chromosome():
    """Sinh ra một chuỗi gen ngẫu nhiên hợp lệ từ SEARCH_SPACE."""
    num_layers = random.choice(SEARCH_SPACE['num_layers'])
    chromosome = [num_layers]
    
    # Gen cho 3 lớp (kể cả khi num_layers < 3 thì gen vẫn tồn tại nhưng không được build)
    for _ in range(3):
        chromosome.append(random.choice(SEARCH_SPACE['units']))
        chromosome.append(random.choice(SEARCH_SPACE['activations']))
        
    return chromosome

if __name__ == "__main__":
    print("=== TEST 1: SINH GEN VÀ BUILD MODEL ===")
    random_chromo = generate_random_chromosome()
    print(f"Gen sinh ra: {random_chromo}")
    
    model = decode_chromosome_to_model(random_chromo)
    model.summary()
    
    print("\n=== TEST 2: TEST HÀM FITNESS (TRAIN 1 EPOCH) ===")
    print("Đang tải dữ liệu CIFAR-10...")
    x_train, y_train, x_test, y_test = get_cifar10_data()  # Dùng CIFAR-10 cho test nhanh hơn, nếu muốn dùng MNIST thì gọi get_mnist_data() thay vì get_cifar10_data()  
    
    # Lấy 1000 mẫu để test cho lẹ (không cần train hết 60000 mẫu lúc test code)
    x_train_sub, y_train_sub = x_train[:1000], y_train[:1000]
    
    print("Đang train thử model...")
    fitness, val_acc, num_params = evaluate_fitness(
        random_chromo, 
        x_train_sub, y_train_sub, 
        x_test[:500], y_test[:500]
    )
    
    print(f"Kết quả Test - Fitness: {fitness:.4f}, Accuracy: {val_acc:.4f}, Params: {num_params}")