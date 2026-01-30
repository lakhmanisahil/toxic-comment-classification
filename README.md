# Toxic Comment Classification using BiLSTM (TensorFlow)

This project implements an **end-to-end multi-label toxic comment classification system** using a **Bidirectional LSTM (BiLSTM)** neural network. The model detects different types of toxic behavior in user-generated text and supports real-time inference through a **Gradio web interface**.

The project focuses on **practical NLP modeling**, **efficient data pipelines**, **robust evaluation**, and **deployment-ready inference**, making it suitable for applied machine learning roles.

Visit: [Google Colab Notebook Link](https://colab.research.google.com/drive/1ic42YnrvEoGUalGI4KJWB1F_KyP9F26G)

---

## Project Overview

Online platforms often struggle with moderating harmful content at scale. This project addresses that challenge by building a deep learning model that classifies comments into multiple toxicity categories such as:
- Toxic
- Severe Toxic
- Obscene
- Threat
- Insult
- Identity Hate

The system processes raw text, converts it into numerical representations, trains a recurrent neural network, and serves predictions via a user-friendly interface.

---

## Key Features

- Multi-label text classification using **Bidirectional LSTM**
- Custom text preprocessing with **Keras TextVectorization**
- Optimized data pipeline using **`tf.data`** (cache, shuffle, batch, prefetch)
- Evaluation using **Precision, Recall, and ROC-AUC**
- Model deployment with **Gradio** for real-time comment scoring
- GPU-compatible training and inference

---

## Tech Stack

- **Python**
- **TensorFlow / Keras**
- **NumPy, Pandas**
- **scikit-learn**
- **Matplotlib**
- **Gradio**
- **Google Colab**

---

## Dataset

The model is trained on a labeled dataset of online comments (`train.csv`) containing:
- `comment_text`
- Multiple binary toxicity labels (multi-label classification)

---

## Pipeline Overview

1. **Data Loading**
   - Read and inspect raw comment data from CSV

2. **Text Preprocessing**
   - Tokenization and integer encoding using `TextVectorization`
   - Fixed-length padding for sequence modeling

3. **Efficient Data Pipeline**
   - Built using `tf.data.Dataset`
   - Applied caching, shuffling, batching, and prefetching for performance

4. **Model Architecture**
   - Embedding layer
   - Bidirectional LSTM
   - Fully connected dense layers
   - Sigmoid outputs for multi-label prediction

5. **Training & Validation**
   - Binary cross-entropy loss
   - Adam optimizer
   - Validation split for monitoring performance

6. **Evaluation**
   - Precision
   - Recall
   - ROC-AUC

7. **Deployment**
   - Real-time inference using a Gradio web interface

---

## Model Evaluation Metrics

- **Precision**
- **Recall**
- **ROC-AUC (Receiver Operating Characteristic – Area Under Curve)**

These metrics help evaluate performance on imbalanced, multi-label data.

---

## Live Demo (Gradio)

The trained model is wrapped in a Gradio interface that allows users to input any comment and receive toxicity predictions in real time.

---

## Google Colab Notebook

You can view, run, and experiment with the complete implementation here:

 **Check Colab link:**  
https://colab.research.google.com/drive/1ic42YnrvEoGUalGI4KJWB1F_KyP9F26G

---

## How to Run Locally

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib gradio
```
---
Then run the notebook or Python script and launch the Gradio interface:
```bash
interface.launch(share=True)
```

---
## Future Improvements

1. Hyperparameter tuning (LSTM size, embedding dimension)

2. Transformer-based models (BERT, DistilBERT)

3. Model calibration and threshold optimization

4. Deployment on cloud platforms (Azure / GCP)

5. Dataset expansion and bias analysis
---

## Author

Sahil Lakhmani \
IIT (BHU)\
📧 Mail: [lakhmanisahil8@gmail.com] \
🌐 Linkedin: [http://linkedin.com/in/lakhmani-sahil]

---

## License

This project is for educational and research purposes.

----
