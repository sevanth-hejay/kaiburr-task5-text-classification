

```markdown
# Text Classification of Consumer Complaints

This project is a **text classification system** that classifies consumer complaints into different product categories using machine learning. It uses a CSV dataset containing consumer complaint narratives and the corresponding product type.

---

## **Project Structure**

```

kaiburr-task5-text-classification/
├── consumer_complaints.csv       # CSV dataset
├── src/
│   ├── train.py                  # Training script
│   ├── preprocessing.py          # Text cleaning and preprocessing
│   └── predict.py (optional)     # Script to predict on new data
└── .venv/                        # Python virtual environment

````

---

## **Prerequisites**

1. **Python 3.9+**  
2. **Virtual Environment** (recommended)

### **Install dependencies**
Activate the virtual environment and install required packages:

```bash
# Activate virtual environment (Windows PowerShell)
.venv\Scripts\activate

# Install packages
pip install pandas scikit-learn joblib
````

---

## **Dataset**

The CSV file `consumer_complaints.csv` must contain **exactly these columns**:

* `product` – The product category (e.g., Credit card, Mortgage)
* `consumer_complaint_narrative` – The text of the complaint

Example rows:

| product     | consumer_complaint_narrative                          |
| ----------- | ----------------------------------------------------- |
| Credit card | I was charged a fee I did not authorize.              |
| Mortgage    | The bank refused to correct an error on my statement. |

---

## **Training the Model**

Run the training script:

```bash
python src/train.py --data consumer_complaints.csv
```

* This script will:

  * Load the CSV dataset
  * Preprocess the text
  * Train a machine learning classifier
  * Save the trained model (if implemented in your script)

---

## **Optional: Predict on New Data**

If you have a `predict.py` script:

```bash
python src/predict.py --model model.pkl --input "Your complaint text here"
```

---

## **Notes**

* Make sure the CSV file is in the correct path when running `train.py`.
* Column names are **case-sensitive**: `product` and `consumer_complaint_narrative`.
* Adjust hyperparameters in `train.py` as needed for better results.

---

## **Author**

**Sevanth Hejay T Nayak**
MCA B Sec 
Kaibur Assignement Purpose Only

```

---

 

Do you want me to do that?
```
