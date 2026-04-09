import cv2
import numpy as np
import os
import sys
import tensorflow as tf


from sklearn.model_selection import train_test_split

EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4
TF_ENABLE_ONEDNN_OPTS=0


def main():

    # Check command-line arguments
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    # Get image arrays and labels for all image files
    images, labels = load_data(sys.argv[1])
    
    #images,labels=load_data("gtsrb")
    # Split data into training and testing sets
    labels = tf.keras.utils.to_categorical(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE
    )

    # Get a compiled neural network
    model = get_model()

    # Fit model on training data
    model.fit(x_train, y_train, epochs=EPOCHS)

    # Evaluate neural network performance
    model.evaluate(x_test,  y_test, verbose=2)

    # Save model to file
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    """
    Load image data from directory `data_dir`.

    Assume `data_dir` has one directory named after each category, numbered
    0 through NUM_CATEGORIES - 1. Inside each category directory will be some
    number of image files.

    Return tuple `(images, labels)`. `images` should be a list of all
    of the images in the data directory, where each image is formatted as a
    numpy ndarray with dimensions IMG_WIDTH x IMG_HEIGHT x 3. `labels` should
    be a list of integer labels, representing the categories for each of the
    corresponding `images`.
    """
    images=[]
    labels=[]
    for i in range(NUM_CATEGORIES):
        subfolder=os.path.join(data_dir,str(i))
        print("Loading set "+str(i+1)+" of "+str(NUM_CATEGORIES))
        for filename in os.listdir(subfolder):
            filepath = os.path.join(subfolder, filename)
            image=cv2.imread(filepath)
            resized_image=cv2.resize(image,(IMG_WIDTH,IMG_HEIGHT))
            images.append(resized_image)
            labels.append(i)

    return (images,labels)




def get_model():
    """
    Returns a compiled convolutional neural network model. Assume that the
    `input_shape` of the first layer is `(IMG_WIDTH, IMG_HEIGHT, 3)`.
    The output layer should have `NUM_CATEGORIES` units, one for each category.
    """
    model = tf.keras.models.Sequential([
        #Convolutional layer, learn 32 filters using a 3x3 kernel for edges
        tf.keras.layers.Conv2D(
            32, (3,3), activation="relu", input_shape=(30,30,3)
        ),
        #Add Batch normalization to avoid speed up convergence and stabilize training
        tf.keras.layers.BatchNormalization(),
        #Max pooling layers, using 2x2 pool size
        tf.keras.layers.MaxPooling2D(pool_size=(2,2)),

        # Convolutional layerfor shapes
        tf.keras.layers.Conv2D(
            64, (3, 3), activation="relu",
        ),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),

        #Flatten units
        tf.keras.layers.Flatten(),

        #Add a hidden layer with dropout
        tf.keras.layers.Dense(256,activation="relu"),
        tf.keras.layers.Dropout(0.3),

        #Add an output layer with output units for all categories
        tf.keras.layers.Dense(NUM_CATEGORIES,activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

if __name__ == "__main__":
    main()
