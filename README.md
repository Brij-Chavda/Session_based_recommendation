# 🛒 Session-Based Next-Item Recommendation with Knowledge Distillation

A **session-based recommender system** that predicts the next item a user is likely to interact with during an e-commerce session.
The project uses the **RetailRocket dataset** and implements a **two-stage retrieval–ranking architecture** with **sequential modeling and knowledge distillation**.

This project demonstrates practical recommender system design including **sequential user modeling, candidate retrieval, ranking, and model compression**.

---

# 🚀 Key Features

* Sequential modeling of user sessions using **GRU**
* **Two-stage recommender system architecture** (retrieval + ranking)
* **Knowledge distillation** to compress a deep model into a lightweight ranking model
* **Time-based evaluation strategy** to avoid data leakage
* Ranking evaluation using **NDCG@K**

---

# 🧠 Problem Statement

In many e-commerce platforms, users interact with products in **sessions**.

Example session:

```
Item A → Item B → Item C → ?
```

The goal is to **predict the next item** the user will interact with.

This type of problem is known as **session-based recommendation**, where predictions rely only on the **current session context**, without long-term user history.

---

# 📊 Dataset

The project uses the **RetailRocket e-commerce dataset**, which contains anonymized interaction logs.

Dataset includes:

* user sessions
* item interactions
* timestamps
* view, add-to-cart, and purchase events

For this project, **view interactions** are used to model sequential user behavior.

Dataset source:
RetailRocket public dataset.

---

# 🏗 System Architecture

The recommender system follows a **two-stage pipeline**, similar to real production systems.

```
User Session
     ↓
Sequential Model (GRU Teacher)
     ↓
Top-K Candidate Retrieval
     ↓
Student Ranking Model
     ↓
Top-N Recommendations
```

### Stage 1 — Candidate Retrieval

A deep **GRU-based sequential model** learns session behavior and retrieves the **top-K candidate items** likely to be the next interaction.

### Stage 2 — Ranking

A lightweight student model ranks candidate items.
The student model is trained using **knowledge distillation** from the teacher model.

This allows faster inference while preserving ranking quality.

---

# 🤖 Model Architecture

### Teacher Model

The teacher model captures sequential user behavior.

Architecture:

```
Item Embedding Layer
        ↓
GRU Sequential Encoder
        ↓
Fully Connected Layer
        ↓
Softmax over item space
```

The GRU encodes session interactions and predicts the next item.

---

### Knowledge Distillation

Instead of deploying the heavy teacher model for ranking, we train a **student model** to mimic the teacher.

Distillation process:

1. Teacher predicts probability distribution over candidate items
2. Top-K candidates are selected
3. Student model learns to reproduce teacher ranking behavior

Benefits:

* faster inference
* reduced memory usage
* scalable ranking system

---

# 📈 Evaluation

To ensure realistic evaluation, a **time-based data split** is used.

Evaluation metric:

### NDCG@10 (Normalized Discounted Cumulative Gain)

NDCG measures ranking quality by giving higher weight to correct predictions appearing near the top of the recommendation list.

---

# 📁 Project Structure

```
session-recommender/
│
├── preprocess.py
├── data.py
├── model_teacher.py
├── model_student.py
├── train_teacher.py
├── train_student_distill.py
├── main_teacher.py
├── main_student.py
├── evaluate_student.py
└── README.md
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Brij-Chavda/session-recommender.git
cd session-recommender
```

Install dependencies:

```bash
pip install torch pandas numpy scikit-learn
```

---

# ▶️ Running the Project

### 1️⃣ Preprocess dataset

```bash
python preprocess.py
```

This converts raw interaction logs into session sequences.

---

### 2️⃣ Train teacher model

```bash
python main_teacher.py
```

This trains the GRU sequential recommendation model.

---

### 3️⃣ Train student model via distillation

```bash
python main_student.py
```

---

### 4️⃣ Evaluate ranking performance

```bash
python evaluate_student.py
```

---

# 🔑 Key Concepts Demonstrated

This project showcases several important machine learning and recommender system techniques:

* Sequential modeling for recommendation
* Session-based recommendation systems
* Retrieval–ranking architecture
* Knowledge distillation
* Ranking evaluation metrics (NDCG)
* Time-aware validation strategies

---

# 🔮 Future Improvements

Possible extensions for this project include:

* Transformer-based sequential models (SASRec)
* Contrastive learning for item embeddings
* Learning-to-rank models (LambdaMART)
* Multi-session personalization

⭐ If you find this project useful, consider giving it a star!
