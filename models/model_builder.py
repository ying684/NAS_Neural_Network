# project/models/model_builder.py
# Đây là linh hồn của NAS. Thay vì tìm kiếm vô hạn, ta giới hạn mô hình có tối đa 3 lớp ẩn (hidden layers).
# Một "Nhiễm sắc thể" (chromosome) sẽ là một mảng gồm 7 phần tử: [số_lớp_ẩn, units_lớp_1, act_lớp_1, units_lớp_2, act_lớp_2, units_lớp_3, act_lớp_3]

import tensorflow as tf

# Định nghĩa Search Space (Từ điển gen)
SEARCH_SPACE = {
    'num_layers': [1, 2, 3],
    'units': [16, 32, 64, 128],
    'activations': ['relu', 'sigmoid', 'tanh']
}

def decode_chromosome_to_model(chromosome):
    """
    Biên dịch gen thành Keras Model.
    Ví dụ chromosome: [2, 128, 'relu', 64, 'tanh', 16, 'relu']
    -> Build mạng 2 lớp ẩn: Lớp 1 (128, relu), Lớp 2 (64, tanh). Bỏ qua lớp 3.
    """
    num_layers = chromosome[0]
    
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=(784,)))
    
    # Duyệt qua số lớp được chỉ định bởi gen đầu tiên
    for i in range(num_layers):
        units = chromosome[1 + i*2]
        activation = chromosome[2 + i*2]
        model.add(tf.keras.layers.Dense(units, activation=activation))
        
    # Output layer cho MNIST (10 classes)
    model.add(tf.keras.layers.Dense(10, activation='softmax'))
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model