# 5-Minute Viva Preparation Sheet

## 1. The Whole Project in 3 Sentences (Memorize This!)
> "Vaccines spoil if temperatures go above `8°C` during transit. My project uses shipment and sensor data to solve two problems:
> 1. **Multiple Linear Regression** predicts **how much potency (%) was lost**.
> 2. **K-Nearest Neighbors (KNN)** predicts **whether the shipment is Safe or Spoiled**, evaluated with **ROC-AUC** after **Standardization (`StandardScaler`)**."

---

## 2. Only 4 Concepts You Need to Know Cold

### 1. Why `StandardScaler` (Standardization)?
- Cargo value is in tens of thousands (`$50,000`) while door opens are tiny (`0–12`).
- **KNN uses Euclidean distance**—without scaling, big numbers completely overpower small numbers.
- `StandardScaler` converts every feature to `mean = 0, std = 1`, fitted **only on training data** (to prevent data leakage).

### 2. How **Multiple Linear Regression** Works Here
- Formula: $\hat{y} = b_0 + w_1 x_1 + w_2 x_2 + \dots + w_n x_n$
- It learns weights $w_i$ by minimizing **Mean Squared Error (MSE)** between actual and predicted `potency_loss_pct`.
- **R²** tells us how much variation in potency loss the model explains (**`0.8851` = `88.5%`**).

### 3. How **KNN (`K = 15`)** Works Here
- To classify a new shipment, KNN looks at the **15 most similar past shipments** in the training data and takes a **majority vote** (`Safe` vs `Spoiled`).
- Very small `K` (`K=1`) overfits noise; `K=15` gives smooth, accurate boundaries.

### 4. Why **ROC Curve & AUC** Instead of Only Accuracy?
- Only **11.75%** of shipments are spoiled! A lazy model that guesses "Safe" every time still gets **88.25% accuracy** while missing **100% of spoiled vaccines**.
- **ROC-AUC** measures how well KNN separates `Safe` from `Spoiled` across **all probability thresholds** (`0.5` = random guess, `1.0` = perfect).
