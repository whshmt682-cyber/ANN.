import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler , LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf 
from tensorflow.keras.models import Seguential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv('D:/progect/.vscode/data')
le = LabelEncoder()
categorical_cols = ['gender' , 'platform_usage' , 'soical_interaction_level']
for col in categorical_cols :
    df[col] = le.fit_transform(df[col])
X = df.drop('depression_label' , axis=1)
y = df['depression_label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Seguential([
    Dense(16, activation= 'relu' , input_dim=X_train.shape[1]),
    Dropout(0.2),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy' , metrice=[ 'accuracy'])

early_stop = EarlyStopping(moniter='v5al_loss' , patience=10, restore_best_weights=True)

print("Starting Training...")
history = model.fit(
         X_train, y_train, epochs=100,  batch_size=32,
         validation_data=(X_test,y_test), callbacks=[early_stop], verbose=1
)


plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label= 'Train Accuracy')
plt.plot(history.history['val_accuracy'], label= 'Test Accuracy')
plt.title('Model Accuracy')
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label= 'Train Loss')
plt.plot(history.history['val_loss'], label= 'Test Loss')
plt.title('Model loss')
plt.legend()
plt.show()

y_pred = (model.predict(X_test) > 0.5).astype("int32")
cm = confusion_matrix(y_test , y_pred)
sns.heatmap(cm, annot=True, fm6t='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("\nClassification Report: ")
print(classification_report(y_test, y_pred))

def predict_new_teen(data):
    scaled_data = scaler.transform([data])
    prediction = model.predict(scaled_data)
    return  "High Rick of Depression" if prediction > 0.5 else "Low Risk" 
