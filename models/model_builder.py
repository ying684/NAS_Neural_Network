# project/models/model_builder.py
# Đây là linh hồn của NAS. Thay vì tìm kiếm vô hạn, ta giới hạn mô hình có tối đa 3 lớp ẩn (hidden layers).
# Một "Nhiễm sắc thể" (chromosome) sẽ là một mảng gồm 7 phần tử: [số_lớp_ẩn, units_lớp_1, act_lớp_1, units_lớp_2, act_lớp_2, units_lớp_3, act_lớp_3]

import tensorflow as tf
from tensorflow.keras.layers import Conv2D, BatchNormalization, ReLU, Add, DepthwiseConv2D, GlobalAveragePooling2D, Dense, Input

# Không gian tìm kiếm hiện đại (Block-based Search Space)
SEARCH_SPACE = {
    'num_blocks': [2, 3, 4, 5], # Số lượng block tối đa trong mạng
    'block_types': ['standard_conv', 'resnet_block', 'mobilenet_block'],
    'filters': [32, 64, 128] # Số lượng kênh màu (channels)
}

def standard_conv(x, filters):
    """Khối Tích chập tiêu chuẩn."""
    x = Conv2D(filters, (3, 3), padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    return ReLU()(x)

def resnet_block(x, filters):
    """Khối Residual (Skip Connection) - Chống Vanishing Gradient."""
    # Đảm bảo số filter của input khớp với output để cộng Element-wise
    shortcut = x
    if x.shape[-1] != filters:
        shortcut = Conv2D(filters, (1, 1), padding='same', use_bias=False)(shortcut)
        shortcut = BatchNormalization()(shortcut)
    
    x = Conv2D(filters, (3, 3), padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Conv2D(filters, (3, 3), padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    
    x = Add()([shortcut, x]) # Tính năng làm nên tên tuổi của ResNet
    return ReLU()(x)

def mobilenet_block(x, filters):
    """Khối Depthwise Separable - Tối ưu cực mạnh cho Edge AI / CPU inference."""
    x = DepthwiseConv2D((3, 3), padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    
    x = Conv2D(filters, (1, 1), padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    return ReLU()(x)

def decode_chromosome_to_model(chromosome, input_shape=(32, 32, 3), num_classes=10):
    """
    Gen mới có dạng: [num_blocks, block1_type, block1_filter, block2_type, block2_filter, ...]
    Ví dụ: [3, 'resnet_block', 64, 'mobilenet_block', 128, 'standard_conv', 64]
    """
    num_blocks = chromosome[0]
    
    inputs = Input(shape=input_shape)
    
    # Stem convolution (chuẩn hóa đầu vào, đảm bảo tính toàn vẹn thông tin)
    x = standard_conv(inputs, 16)
    
    # Xây dựng các block dựa trên gen
    for i in range(num_blocks):
        block_type = chromosome[1 + i*2]
        filters = chromosome[2 + i*2]
        
        if block_type == 'standard_conv':
            x = standard_conv(x, filters)
        elif block_type == 'resnet_block':
            x = resnet_block(x, filters)
        elif block_type == 'mobilenet_block':
            x = mobilenet_block(x, filters)
            
        # Thêm MaxPooling để giảm chiều không gian sau mỗi block
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), padding='same')(x)
        
    x = GlobalAveragePooling2D()(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model