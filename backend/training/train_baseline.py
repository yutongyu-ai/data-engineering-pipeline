import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

# load data
df = pd.read_csv("../data/cleaned_tickets.csv")
# train/validation split
X = df.drop(columns=["ticket_type"])
y = df["ticket_type"]
struct_columns_type = ["product_purchased", "ticket_channel", "ticket_priority"]
struct_columns_priority = ["product_purchased", "ticket_channel"]
X_train_df, X_val_df, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
tfidf = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1,2),
    max_features=5000,
    min_df=3,
    max_df=0.9,
    stop_words="english",
    sublinear_tf=True
)

X_train_text = tfidf.fit_transform(build_text_features(X_train_df))
X_val_text = tfidf.transform(build_text_features(X_val_df))

# 4. Build structured features
X_train_struct, encoder = build_structured_features(struct_columns_type, X_train_df, fit_encoder=True)
X_val_struct = build_structured_features(struct_columns_type, X_val_df, encoder=encoder, fit_encoder=False)

# 5. Combine features
X_train = combine_features(X_train_text, X_train_struct)
X_val = combine_features(X_val_text, X_val_struct)

# 6. Train SVM
clf = LinearSVC(
    C=1,
    class_weight=None,
    max_iter=2000
)

clf.fit(X_train, y_train)

# test: train performance
y_train_pred = clf.predict(X_train)
macro_f1 = f1_score(y_train, y_train_pred, average="macro")
print("Type Train Macro-F1:", macro_f1)
# 7. Validation performance
y_val_pred = clf.predict(X_val)
macro_f1 = f1_score(y_val, y_val_pred, average="macro")
print("Type Validation Macro-F1:", macro_f1)

y = df["ticket_priority"]

X_train_df, X_val_df, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
tfidf = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1,2),
    max_features=5000,
    min_df=3,
    max_df=0.9,
    stop_words="english",
    sublinear_tf=True
)

X_train_text = tfidf.fit_transform(build_text_features(X_train_df))
X_val_text = tfidf.transform(build_text_features(X_val_df))

# 4. Build structured features
X_train_struct, encoder = build_structured_features(struct_columns_priority, X_train_df, fit_encoder=True)
X_val_struct = build_structured_features(struct_columns_priority, X_val_df, encoder=encoder, fit_encoder=False)

# 5. Combine features
X_train = combine_features(X_train_text, X_train_struct)
X_val = combine_features(X_val_text, X_val_struct)

# 6. Train SVM
clf = LinearSVC(
    C=0.01,
    class_weight=None,
    max_iter=5000
)

clf.fit(X_train, y_train)

# test: train performance
y_train_pred = clf.predict(X_train)
macro_f1 = f1_score(y_train, y_train_pred, average="macro")
print("Priority Train Macro-F1:", macro_f1)
# 7. Validation performance
y_val_pred = clf.predict(X_val)
macro_f1 = f1_score(y_val, y_val_pred, average="macro")
print("Priority Validation Macro-F1:", macro_f1)


# 8. Save model, encoder, tfidf
# joblib.dump(clf, "model/ticket_model.pkl")
# joblib.dump(tfidf, "model/tfidf.pkl")
# joblib.dump(encoder, "model/encoder.pkl")
# print("Model saved.")







