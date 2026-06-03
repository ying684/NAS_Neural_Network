# project/training/evaluate.py
"""
ta train mô hình đúng 1 epoch để lấy Validation Accuracy. 
Heuristic điều chỉnh thực nghiệm để trừ điểm (phạt) nếu mô hình sinh ra quá cồng kềnh.
Mục tiêu: Cùng accuracy, model nào nhẹ hơn sẽ có fitness cao hơn.
"""

from models.model_builder import decode_chromosome_to_model
import numpy as np

def evaluate_fitness(chromosome, x_train, y_train, x_val, y_val):
    """Train 1 epoch và trả về điểm fitness."""
    model = decode_chromosome_to_model(chromosome)
    
    # Train siêu tốc: 1 epoch, batch_size lớn để tiết kiệm thời gian tìm kiếm
    history = model.fit(
        x_train, y_train,
        epochs=1,
        batch_size=256,
        validation_data=(x_val, y_val),
        verbose=0 # Tắt log chi tiết của Keras để console sạch sẽ
    )
    
    val_acc = history.history['val_accuracy'][0]
    num_params = model.count_params()
    
    # Heuristic điều chỉnh thực nghiệm: Phạt penalty nhẹ nếu model quá nhiều tham số
    # Mục tiêu: Cùng accuracy, model nào nhẹ hơn sẽ có fitness cao hơn
    lambda_penalty = 1e-7
    fitness = val_acc - (lambda_penalty * num_params)
    
    return fitness, val_acc, num_params