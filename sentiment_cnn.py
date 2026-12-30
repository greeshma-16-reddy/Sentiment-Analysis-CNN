import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------------
# 1. Project Configuration
# -----------------------------
VOCAB_SIZE = 10000
MAX_LENGTH = 200

# -----------------------------
# 2. Load IMDB Dataset
# -----------------------------
print("Loading IMDB dataset...")

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=VOCAB_SIZE
)

print("Training samples:", len(x_train))
print("Testing samples:", len(x_test))

# -----------------------------
# 3. Preprocessing
# -----------------------------
print("Padding sequences...")

x_train = pad_sequences(
    x_train,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)

x_test = pad_sequences(
    x_test,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)

# -----------------------------
# 4. Build CNN Model
# -----------------------------
model = Sequential([
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=128,
        input_length=MAX_LENGTH
    ),

    Conv1D(
        filters=128,
        kernel_size=5,
        activation="relu"
    ),

    GlobalMaxPooling1D(),

    Dense(64, activation="relu"),

    Dropout(0.5),

    Dense(1, activation="sigmoid")
])

# -----------------------------
# 5. Compile Model
# -----------------------------
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary:")
model.summary()

# -----------------------------
# 6. Train Model
# -----------------------------
print("\nTraining the model...")

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.2
)

# -----------------------------
# 7. Evaluate Model
# -----------------------------
print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test
)

print("\nTest Accuracy:", test_accuracy)

# -----------------------------
# 8. Predictions
# -----------------------------
y_pred_probability = model.predict(x_test)

y_pred = (y_pred_probability > 0.5).astype("int32")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    )
)

# -----------------------------
# 9. Confusion Matrix
# -----------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 10. Accuracy Graph
# -----------------------------
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend(["Training Accuracy", "Validation Accuracy"])

plt.show()

# -----------------------------
# 11. Loss Graph
# -----------------------------
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend(["Training Loss", "Validation Loss"])

plt.show()
# -----------------------------
# 12. Custom Review Prediction
# -----------------------------

word_index = imdb.get_word_index()

def predict_sentiment(review):
    words = review.lower().split()

    encoded_review = []

    for word in words:
        index = word_index.get(word)

        if index is not None and index < VOCAB_SIZE:
            encoded_review.append(index + 3)
        else:
            encoded_review.append(2)

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(padded_review, verbose=0)[0][0]

    if prediction >= 0.5:
        print("\nSentiment: POSITIVE 😊")
    else:
        print("\nSentiment: NEGATIVE 😞")


# Test your own review
review = input("\nEnter a movie review: ")

predict_sentiment(review)