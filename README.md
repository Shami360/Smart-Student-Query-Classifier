# Smart Student Query Classification System

This program reads a student's question and finds its category:
**Admission, Examination, Fees, Attendance, Timetable** or **Scholarships**.
If the question is unrelated, or the program is not confident, it shows **Other / Not sure**.

It understands English, informal English, many typos and some Roman Urdu.

> The dataset is **synthetic**. It was written for this project with the help of an AI assistant and was not collected from real students.

## Run it on Windows

You need an internet connection for Steps 1 and 3. You only do Steps 1 to 3 once.

### Step 1: Install Python

1. Open <https://www.python.org/downloads/release/python-31411/>
2. Scroll down to **Files** and download **Windows installer (64-bit)**.
3. Open the downloaded file. **Tick "Add python.exe to PATH"** at the bottom, then click **Install Now**.

Already have Python 3.12, 3.13, 3.14 or 3.15? Skip this step.

### Step 2: Extract the ZIP

1. Right-click the ZIP file and choose **Extract All**.
2. Choose a short location, such as your Desktop.
3. Open the extracted folder until you see `setup.bat`. Do not run files from inside the ZIP.

### Step 3: Set up

Double-click **`setup.bat`**. It installs the packages, which can take a few minutes. Wait for "Setup finished".

If Windows shows a blue "Windows protected your PC" box, click **More info**, then **Run anyway**.

### Step 4: Start the app

Double-click **`run_app.bat`**. The app opens in your browser. If it does not, go to <http://localhost:8501>.

Keep the black window open while you use the app. Close it to stop the app.

## The same steps by typing commands

Open the project folder, click the address bar, type `cmd` and press Enter. Then type these one at a time:

```
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Other things you can run

Open `cmd` in the project folder and type `.venv\Scripts\activate` first.

| Command | What it does |
|---|---|
| `python predict.py "meri fees kab jama karni hai"` | Classifies one question without the web app |
| `python check_data.py` | Checks the datasets for duplicates |
| `python train.py` | Compares the models, trains the best one and saves it |
| `python evaluate.py` | Tests the saved model on the test set |
| `python -m unittest` | Runs the automatic checks |

The trained model is already included, so you do not have to train before using the app.

## What is in the folder

```
app.py               Streamlit web app
predict.py           Classify a question in the terminal
train.py             Compare models, choose the threshold, save the model
evaluate.py          Final test on the test set
check_data.py        Look for duplicates in the data
setup.bat            Installs everything (Windows)
run_app.bat          Starts the app (Windows)
requirements.txt     Package versions
src/                 Code shared by the scripts
    config.py        File locations and category names
    preprocess.py    Text cleaning
    pipeline.py      TF-IDF features and the three models
    predictor.py     Loads the model and classifies a question
    charts.py        Draws the result charts
data/                Training, validation and test questions
models/              The saved model
results/             Scores, charts and every test prediction
tests/               Automatic checks
docs/                Report, slides and viva questions
```

## Results

Measured on 191 test questions that were not used in training. The test questions are worded differently on purpose, so this is a hard test.

| Measure | Result |
|---|---|
| Accuracy of the complete system, including "Other / Not sure" | 67.5% |
| Macro F1 of the complete system | 0.693 |
| Accuracy on student questions if the model must always pick a category | 78.0% |
| Student questions put in a wrong category | 12 of 150 |
| Student questions answered with "Not sure" | 45 of 150 |
| Unrelated questions correctly rejected | 36 of 41 |

The full numbers are in `results/` and in the report.

## Common problems

| Problem | What to do |
|---|---|
| "Python was not found" | Install Python again and tick **Add python.exe to PATH**. Restart the computer. |
| Packages fail to install | Check the internet connection and run `setup.bat` again. Make sure Python is 64-bit and between 3.12 and 3.15. |
| "Please run setup.bat first" | Run `setup.bat` and wait for "Setup finished". |
| Port 8501 is already in use | The app is already open in another window. Close that window, or use the address shown in the new one. |
| Error about a very long file path | Move the project folder to `C:\` and run `setup.bat` again. |
| "The model file is missing" | Run `python train.py`. |

## Adding your own questions

1. Open `data/train.csv` and add rows with a question and one of the six categories. Keep the file in CSV UTF-8 format.
2. Run `python check_data.py`, then `python train.py`, then `python evaluate.py`.

Do not copy questions from `test.csv` into the training data. The test would then no longer be fair.
