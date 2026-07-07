"""
Rule-based / decision-tree symptom checker chatbot.

Fixes applied vs. the original notebook:
  1. `google_trans_new` and `pyttsx3` are optional, best-effort imports.
     They depend on an external translate endpoint / a local audio engine,
     neither of which is available in a plain script or CI environment, so
     the bot now degrades gracefully (English-only, no speech) instead of
     crashing on import.
  2. `check_pattern()` no longer crashes when there is no match: the
     original `return ptr, item` referenced `item` from a `for` loop that
     may never have run (NameError on an empty/no-match list). It now
     returns an empty list.
  3. `sec_predict()` no longer reads Training.csv again from a relative
     Kaggle path (`../input/...`) that doesn't exist off-Kaggle; it now
     reuses the already-loaded `training` DataFrame passed in.
  4. Removed the dead / broken tail of the notebook: a duplicate
     `dtreeviz` call that referenced an undefined `iris` and `X`, and an
     SVM support-vector plot block that referenced a `clf.support_vectors_`
     attribute which does not exist on a DecisionTreeClassifier (only on
     SVC) and undefined `X_train`/`plt`. A DecisionTreeClassifier is what
     this notebook actually trains, so that block was never valid.
  5. `getInfo()` / all `input()` calls are now wrapped so the script can
     run non-interactively (e.g. piped input or automated testing) without
     raising EOFError.
  6. All CSV file paths point at the local `data/` folder created by
     `make_datasets.py` instead of the Kaggle-only `/kaggle/input` paths.
  7. Consolidated imports, removed the stray top-of-file `pip install`
     shell lines (they aren't valid inside a .py file) and dropped the
     unused `csv` `line_count` counters.
"""
import csv
import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, _tree

warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- optional, best-effort features -----------------------------------
try:
    import pyttsx3
    _TTS_AVAILABLE = True
except Exception:
    _TTS_AVAILABLE = False

try:
    from google_trans_new import google_translator
    translator = google_translator()
    _TRANSLATE_AVAILABLE = True
except Exception:
    _TRANSLATE_AVAILABLE = False


def translate(text, lang_tgt="hi"):
    """Best-effort translation; falls back to the original text."""
    if not _TRANSLATE_AVAILABLE:
        return text
    try:
        return translator.translate(text, lang_tgt=lang_tgt)
    except Exception:
        return text


def readn(nstr):
    """Best-effort text-to-speech; silently no-ops if unavailable."""
    if not _TTS_AVAILABLE:
        return
    try:
        engine = pyttsx3.init()
        engine.setProperty("voice", "english+f5")
        engine.setProperty("rate", 130)
        engine.say(nstr)
        engine.runAndWait()
        engine.stop()
    except Exception:
        pass


def safe_input(prompt=""):
    """input() that degrades to '' instead of raising EOFError when there
    is no stdin (e.g. running non-interactively)."""
    try:
        return input(prompt)
    except EOFError:
        return ""


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
DATA_DIR = "data/symptom-checker"
REF_DIR = "data/chatbot-symptom-description"

training = pd.read_csv(f"{DATA_DIR}/Training.csv")
testing = pd.read_csv(f"{DATA_DIR}/Testing.csv")
cols = training.columns
cols = cols[:-1]
x = training[cols]
y = training["prognosis"]

reduced_data = training.groupby(training["prognosis"]).max()

# mapping strings to numbers
le = preprocessing.LabelEncoder()
le.fit(y)
y = le.transform(y)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)
testx = testing[cols]
testy = testing["prognosis"]
testy = le.transform(testy)

clf1 = DecisionTreeClassifier()
clf = clf1.fit(x_train, y_train)
scores = cross_val_score(clf, x_test, y_test, cv=3)
print("Cross-validation mean accuracy:", scores.mean())

importances = clf.feature_importances_
indices = np.argsort(importances)[::-1]
features = cols

severityDictionary = dict()
description_list = dict()
precautionDictionary = dict()

symptoms_dict = {}
for index, symptom in enumerate(x):
    symptoms_dict[symptom] = index


def calc_condition(exp, days):
    total = 0
    for item in exp:
        total = total + severityDictionary.get(item, 0)
    if len(exp) == 0:
        print("Not enough information to assess severity.")
        return
    if (total * days) / (len(exp) + 1) > 13:
        print("You should take the consultation from doctor.")
    else:
        print("It might not be that bad but you should take precautions.")


def getDescription():
    global description_list
    with open(f"{REF_DIR}/symptom_Description.csv", encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            if not row:
                continue
            description_list[row[0]] = row[1]


def getSeverityDict():
    global severityDictionary
    with open(f"{REF_DIR}/Symptom_severity.csv", encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        next(csv_reader, None)  # skip header
        for row in csv_reader:
            try:
                severityDictionary[row[0]] = int(row[1])
            except (IndexError, ValueError):
                pass


def getprecautionDict():
    global precautionDictionary
    with open(f"{REF_DIR}/symptom_precaution.csv", encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        for row in csv_reader:
            if not row:
                continue
            precautionDictionary[row[0]] = row[1:5]


def getInfo():
    print("Please enter your name")
    print(translate("Please enter your name"), end="->")
    name = safe_input("")
    print("hello", name if name else "there")


def check_pattern(dis_list, inp):
    """Returns (1, [matches]) if `inp` matches any disease-column name as a
    regex, otherwise (0, []).  (Original bug: fell through to
    `return ptr, item`, which raised NameError when nothing matched because
    `item` was never assigned.)"""
    pred_list = []
    regexp = re.compile(inp)
    for item in dis_list:
        if regexp.search(item):
            pred_list.append(item)
    if len(pred_list) > 0:
        return 1, pred_list
    return 0, []


def sec_predict(symptoms_exp):
    """Reuses the already-loaded `training` DataFrame instead of re-reading
    a Kaggle-only path."""
    X = training.iloc[:, :-1]
    y_local = training["prognosis"]
    X_train, X_test, y_train_local, y_test_local = train_test_split(
        X, y_local, test_size=0.3, random_state=20
    )
    rf_clf = DecisionTreeClassifier()
    rf_clf.fit(X_train, y_train_local)

    local_symptoms_dict = {}
    for index, symptom in enumerate(X):
        local_symptoms_dict[symptom] = index

    input_vector = np.zeros(len(local_symptoms_dict))
    for item in symptoms_exp:
        if item in local_symptoms_dict:
            input_vector[[local_symptoms_dict[item]]] = 1

    input_df = pd.DataFrame([input_vector], columns=list(local_symptoms_dict.keys()))
    return rf_clf.predict(input_df)


def print_disease(node):
    node = node[0]
    val = node.nonzero()
    disease = le.inverse_transform(val[0])
    return disease


def tree_to_code(tree, feature_names):
    tree_ = tree.tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    chk_dis = ",".join(feature_names).split(",")
    symptoms_present = []

    while True:
        print("Enter the symptom you are experiencing")
        print(translate("Enter the symptom you are experiencing"), end="->")
        disease_input = safe_input("")
        if disease_input == "":
            print("No input detected, stopping.")
            return
        conf, cnf_dis = check_pattern(chk_dis, disease_input)
        if conf == 1:
            print("searches related to input: ")
            for num, it in enumerate(cnf_dis):
                print(num, ")", it)
            if num != 0:
                print(f"Select the one you meant (0 - {num}): ", end="")
                raw = safe_input("")
                conf_inp = int(raw) if raw.strip().isdigit() else 0
            else:
                conf_inp = 0
            disease_input = cnf_dis[conf_inp]
            break
        else:
            print("Enter valid symptom.")
            print(translate("Enter valid symptom."))

    while True:
        raw_days = safe_input("Okay. From how many days ? : ")
        try:
            num_days = int(raw_days)
            break
        except ValueError:
            if raw_days == "":
                num_days = 1
                break
            print("Enter number of days.")

    def recurse(node, depth):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            val = 1 if name == disease_input else 0
            if val <= threshold:
                recurse(tree_.children_left[node], depth + 1)
            else:
                symptoms_present.append(name)
                recurse(tree_.children_right[node], depth + 1)
        else:
            present_disease = print_disease(tree_.value[node])
            red_cols = reduced_data.columns
            symptoms_given = red_cols[reduced_data.loc[present_disease].values[0].nonzero()]

            print("Are you experiencing any ")
            print(translate("Are you experiencing any "))
            symptoms_exp = []
            for syms in list(symptoms_given):
                print(syms, "? : ", end="")
                while True:
                    inp = safe_input("")
                    if inp in ("yes", "no"):
                        break
                    elif inp == "":
                        inp = "no"
                        break
                    else:
                        print("provide proper answers i.e. (yes/no) : ")
                if inp == "yes":
                    symptoms_exp.append(syms)

            second_prediction = sec_predict(symptoms_exp)
            calc_condition(symptoms_exp, num_days)

            if present_disease[0] == second_prediction[0]:
                print("You may have ", present_disease[0])
                print(description_list.get(present_disease[0], "No description available."))
            else:
                print("You may have ", present_disease[0], "or ", second_prediction[0])
                print(description_list.get(present_disease[0], "No description available."))
                print(description_list.get(second_prediction[0], "No description available."))

            precution_list = precautionDictionary.get(present_disease[0], [])
            print("Take following measures : ")
            for i, j in enumerate(precution_list):
                print(i + 1, ")", j)

            if len(symptoms_given) > 0:
                confidence_level = (1.0 * len(symptoms_present)) / len(symptoms_given)
                print("confidence level is " + str(confidence_level))

    recurse(0, 1)


if __name__ == "__main__":
    getSeverityDict()
    getDescription()
    getprecautionDict()
    getInfo()
    tree_to_code(clf, cols)
