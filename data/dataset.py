# project/data/dataset.py
import tensorflow as tf

def get_mnist_data():
    """Tải và chuẩn hóa tập MNIST, đảm bảo tính toàn vẹn thông tin cho việc train."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Chuẩn hóa về [0, 1] và reshape cho mảng 1D (vì ta dùng Dense Layer cho đơn giản)
    x_train = x_train.reshape(-1, 28 * 28).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28 * 28).astype('float32') / 255.0
    
    # Chuyển label sang one-hot encoding
    y_train = tf.keras.utils.to_categorical(y_train, 10)
    y_test = tf.keras.utils.to_categorical(y_test, 10)
    
    return x_train, y_train, x_test, y_test