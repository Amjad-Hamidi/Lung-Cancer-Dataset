# 🩺 Lung Cancer Dataset – Data Mining Project

This project was developed as part of the **Data Mining course** at Palestine Technical University – Kadoorie (PTUK).  
It focuses on **data preprocessing, analysis, and visualization** of a large **lung cancer dataset (~890K records)** to simulate real-world challenges in preparing healthcare data for AI/ML workflows.

---

## 📌 Project Objectives
- Perform **Exploratory Data Analysis (EDA)** on the dataset.  
- Detect and handle **missing values, duplicates, noisy and inconsistent data**.  
- Apply **outlier detection techniques** to identify anomalies (e.g., abnormal BMI, cholesterol levels, invalid ages).  
- Address **class imbalance** in survival outcomes.  
- Visualize key dataset patterns using **Matplotlib & Seaborn**.  
- Prepare a **clean dataset** suitable for future AI/ML modeling.  
- Simulate real-world challenges by generating a **dirty dataset** with errors, noise, and outliers.  

---

## 🛠️ Tech Stack
- **Language:** Python  
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, SciPy  

---

## 📂 Project Structure
```
📁 lung-cancer-dataset
│── 📄 Lung-Cancer-Dataset.pdf        # Report describing dataset issues & findings
│── 📄 Lung Cancer.csv                # Original dataset (clean)
│── 📄 Lung Cancer_dirty.csv          # Artificially created dirty dataset
│── 📄 dirt.py                        # Script to generate dirty dataset (adds noise, outliers, inconsistencies)
│── 📄 main.py                        # Python code for preprocessing, EDA, and visualization
│── 📄 Data Mining Requirements.pdf   # Project assignments & requirements
│── 📄 README.md                      # Project documentation
```

---

## 📊 Key Steps & Methods
1. **Data Cleaning**  
   - Removed duplicates and inconsistent entries.  
   - Handled missing values using imputation strategies.  

2. **Outlier Detection**  
   - Applied IQR and visualization (boxplots, histograms).  
   - Flagged anomalies in age, BMI, cholesterol, and cancer stages.  

3. **Class Imbalance Handling**  
   - Analyzed survival outcome distribution.  
   - Prepared dataset for balancing techniques (e.g., SMOTE, undersampling).  

4. **Visualization**  
   - Created plots for feature distributions, correlations, and anomalies.  

5. **Dataset Simulation (dirt.py)**  
   - Introduced **null values** randomly.  
   - Added **duplicate rows**.  
   - Inserted **inconsistent values** (e.g., unrealistic ages, invalid BMI, unknown genders).  
   - Added **noisy categorical values** (e.g., "??", "abcd").  
   - Inserted **extreme outliers** for BMI and cholesterol.  
   - Saved the modified dataset as `Lung Cancer_dirty.csv`.  

---

## 🚀 How to Run
1. Clone the repository:  
   ```bash
   git clone https://github.com/Amjad-Hamidi/lung-cancer-dataset.git
   cd lung-cancer-dataset
   ```
2. Run `dirt.py` to generate a dirty dataset:  
   ```bash
   python dirt.py
   ```
3. Run the main analysis script:  
   ```bash
   python main.py
   ```

---

## 📌 Future Work
- Apply machine learning models for **classification & prediction**.  
- Implement advanced balancing techniques (SMOTE, ADASYN).  
- Compare model accuracy on raw vs. cleaned dataset.  

---

## 👨‍💻 Author
**Amjad Hamidi**  
- 📍 Tulkarm, Palestine  
- 📧 [Gmail](mailto:amjadhmaidi1@gmail.com)  
- 🔗 [LinkedIn](https://www.linkedin.com/in/amjad-hamidi)  
- 🔗 [GitHub](https://github.com/Amjad-Hamidi)  

---

## 📷 Images
<img width="500" height="480" alt="Age boxplot" src="https://github.com/user-attachments/assets/5f9618ce-b50a-4a26-8d50-abc94f5a4eec" />
<img width="500" height="480" alt="BMI boxplot" src="https://github.com/user-attachments/assets/2f75f940-45d6-455d-8a46-96a2e38876ab" />

