# CNN Flower Image Classification

This repository contains a Jupyter notebook for an introductory image classification assignment using TensorFlow and Keras.

## Project overviewa

The notebook loads the TensorFlow `flower_photos` image dataset, resizes images to 180 × 180 pixels, scales pixel values to `[0, 1]`, and creates training and validation splits. It defines a sequential convolutional neural network (CNN), trains it for 10 epochs, evaluates it on the validation split, and plots accuracy and loss curves.

The CNN uses three convolution/max-pooling blocks followed by a flatten layer, a 128-unit dense layer, and a softmax output. It is compiled with the Adam optimizer, sparse categorical cross-entropy loss, and accuracy metric.

## Assignment requirements in the notebook

The notebook includes these assignment prompts:

1. Load and preprocess images, then split them into training and validation sets.
2. Build a CNN with convolution, ReLU, pooling, flattening, and fully connected layers.
3. Compile and train the model with an optimizer, loss function, and evaluation metric.
4. Evaluate the model and test it on sample images.
5. Review training and validation curves, discuss performance, and suggest improvements.

These are prompts embedded in the notebook. They describe the assignment scope; they are not additional setup requirements for this README.

## Dataset

The notebook downloads the `flower_photos` archive from TensorFlow's public example data storage. It requests an 80/20 training/validation split with a fixed seed (`123`) and batches of 32 images.

## Requirements

- Python 3
- TensorFlow (with `tf.keras`)
- NumPy
- Matplotlib
- Jupyter Notebook or JupyterLab

## Run the notebook

1. Open `Assignment9_CNN_model.ipynb` in Jupyter.
2. Run the cells from top to bottom.
3. The first dataset-loading run requires internet access to download the dataset.

## Important result and data-label issue

The saved notebook output reports **3,670 images belonging to 1 class**. It also shows **0.00% training and validation accuracy** and **0.0000 loss** throughout training. This indicates the notebook's current dataset loading is not producing the intended multi-class flower labels, so the saved model results are not meaningful as a flower classifier.

Before interpreting or presenting model performance, check that the directory passed to `image_dataset_from_directory` directly contains one subdirectory per flower category (for example, daisy, dandelion, roses, sunflowers, and tulips). Then rerun the notebook and confirm it detects five classes. The assignment prompt also asks for testing sample images, but the notebook currently evaluates only the validation dataset and plots learning curves; a sample-image prediction and written performance discussion still need to be added.

## Possible next improvements

- Correct and verify the class directory structure before training.
- Add sample-image inference and compare predicted labels with the true labels.
- Use data augmentation and dropout to improve generalization.
- Consider transfer learning with a pretrained image model.
- Report additional metrics, such as a confusion matrix and per-class precision/recall.

## File

- `Assignment9_CNN_model.ipynb` — data loading, preprocessing, CNN construction, training, validation evaluation, and learning-curve plotting.
