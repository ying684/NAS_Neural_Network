# project/main.py
import json
import os
from data.dataset import get_mnist_data
from evolution.ga_search import GASearch
from models.model_builder import decode_chromosome_to_model

def ensure_dirs():
    """Tạo các thư mục đầu ra nếu chưa có."""
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('report', exist_ok=True)

if __name__ == "__main__":
    ensure_dirs()
    
    print("1. Tải và xử lý dữ liệu...")
    x_train, y_train, x_test, y_test = get_cifar10_data()
        
    # Chia validation set từ train set để GA tìm kiếm nhanh hơn
    x_train_ga = x_train[:10000]
    y_train_ga = y_train[:10000]
    x_val_ga = x_test[:2000]
    y_val_ga = y_test[:2000]
    
    print("\n2. Khởi động Neural Architecture Search bằng GA...")
    # Cấu hình nhỏ cho MVP: Quần thể 10 mô hình, lai ghép qua 3 thế hệ.
    # Khi chạy thật để báo cáo, em có thể tăng lên pop_size=20, generations=5
    ga = GASearch(pop_size=10, generations=3, mutation_rate=0.2)
    best_chromosome = ga.search(x_train_ga, y_train_ga, x_val_ga, y_val_ga)
    
    print("\n3. Lưu kiến trúc tốt nhất ra JSON...")
    arch_config = {
        "best_chromosome": best_chromosome,
        "num_layers": best_chromosome[0]
    }
    with open('outputs/best_arch.json', 'w') as f:
        json.dump(arch_config, f, indent=4)
        
    print("\n4. Huấn luyện toàn diện (Full Train) với kiến trúc tốt nhất...")
    best_model = decode_chromosome_to_model(best_chromosome)
    best_model.summary()
    
    # Train full model trên toàn bộ tập dữ liệu (10 epochs)
    history = best_model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=128,
        validation_data=(x_test, y_test)
    )
    
    final_loss, final_acc = best_model.evaluate(x_test, y_test, verbose=0)
    print(f"\n[HOÀN THÀNH] Accuracy cuối cùng trên tập Test: {final_acc * 100:.2f}%")

    final_loss, final_acc = best_model.evaluate(x_test, y_test, verbose=0)
    print(f"\n[HOÀN THÀNH] Accuracy cuối cùng trên tập Test: {final_acc * 100:.2f}%")
    
    # LƯU THÊM DÒNG NÀY ĐỂ XUẤT MODEL ĐÃ TRAIN XONG
    best_model.save('outputs/best_model.keras')
    print("Đã lưu toàn bộ kiến trúc và trọng số mô hình vào 'outputs/best_model.keras'")
