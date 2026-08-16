import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split, GridSearchCV   # Train/Test Split
from sklearn.preprocessing import StandardScaler    # Ölçeklendirme
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# Veri setinin okunması:
df = pd.read_csv("ai4i2020.csv")    

# Sütun isimlerinin düzenlenmesi
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print(df.columns.tolist())

# Veri setinin kontrol edilmesi:
print()
print("========== VERİ SETİ BİLGİSİ ==========")
print(df.info())
print()
print("========== VERİ SETİ BOYUTU ==========")
print(df.shape)

print("\n========== İLK 5 SATIR ==========")
print(df.head())

print("\n========== Hedef değişken dağılımı==========")
print(df["machine_failure"].value_counts())
print()
print("========== SAYISAL DEĞİŞKENLER ==========")

sayisal_sutunlar = df.select_dtypes(include=["int64", "float64"]).columns

print(sayisal_sutunlar.tolist())
print()

print("\n========== Duplicate satır sayısı==========")
print(df.duplicated().sum())

print("\n========== EKSİK DEĞERLER KONTROLÜ==========")
print(df.isnull().sum())
print()
#=======================================
# Kategorik değişkenlerin belirlenmesi ve incelenmesi:
#=======================================
kategorik_sutunlar = df.select_dtypes(include=["str", "object"]).columns

print("========== KATEGORİK DEĞİŞKENLER ==========")
print(kategorik_sutunlar.tolist())

for sutun in kategorik_sutunlar:
    print(f"\n========== {sutun} ==========")
    print(df[sutun].value_counts())
print()
#=======================================
# hedef değişkeni (y) ve özelliklerin (X) ayrılması:
#=======================================
# Hedef değişken
y = df["machine_failure"]

# Bağımsız değişkenler
X = df.drop("machine_failure", axis=1)

print("X boyutu:", X.shape) # X boyutu: (10000, 13)     13 özellik
print("y boyutu:", y.shape) # y boyutu: (10000,)    1 hedef
print()

#=======================================
# Kategorik Değişkenlerin Dönüştürülmesi
#=======================================

# product_id ve UDI gibi sütunları kategoriye dönüştürmek yerine çıkaracağız, çünkü bunlar kimlik bilgisi ve modele anlamlı bir özellik sağlamıyor.
df = df.drop(["udi", "product_id"], axis=1) # UDI ve Product ID modelden çıkarıldı

# type sütununa One-Hot Encoding yapalım( Makine öğrenmesi modellerinin çoğu metin/kategorik değerleri doğrudan matematiksel olarak işleyemediği için bunları sayısal forma dönüştürüyoruz)
df = pd.get_dummies(
    df,
    columns=["type"],
    drop_first=True
)
print("========== KATEGORİK DÖNÜŞÜM SONRASI ==========")
print(df.head())

print("\nSütunlar:")
print(df.columns.tolist())
print()
#=======================================
# veri setini makine öğrenmesi için iki parçaya ayırmak:
#=======================================
# Hedef değişken
y = df["machine_failure"]

# Bağımsız değişkenler
X = df.drop("machine_failure", axis=1)

print("X boyutu:", X.shape)
print("y boyutu:", y.shape)

#=======================================
# Veri setini makine öğrenmesi modelinin eğitim ve test aşamaları için ikiye ayırmak:
#=======================================
# Train/Test Split:
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

#=======================================
# SCALING(Ölçekleme)    # bir makine arızası sınıflandırma problemi olduğu için özellikle KNN, SVM ve Logistic Regression modellerinde ölçekleme önemli.
#=======================================
scaler = StandardScaler()   #scaler oluşturuyoruz

# Eğitim verisini ölçekle
X_train_scaled = scaler.fit_transform(X_train)  #Ölçekleme parametrelerini eğitim verisinden öğrenmesi ve eğitim verisini ölçeklemesi için sadece X_train'e fit ediyoruz

# Test verisini ölçekle
X_test_scaled = scaler.transform(X_test)    # X_test'e sadece transform uyguluyoruz Çünkü test verisinin ortalamasını ve standart sapmasını modele öğretmek istemiyoruz.
print()
print("========== SCALING ==========")
print("X_train_scaled boyutu:", X_train_scaled.shape)
print("X_test_scaled boyutu :", X_test_scaled.shape)

#===============
#MODEL OLUŞTURMA
#===============
logistic_model = LogisticRegression(max_iter=1000,random_state=42)

knn_model = KNeighborsClassifier(n_neighbors=5)

dt_model = DecisionTreeClassifier(random_state=42)

rf_model = RandomForestClassifier(n_estimators=100,random_state=42)

svm_model = SVC(random_state=42)

#=======================
# Modellerin eğitilmesi:    # Her model X_train_scaled kullanılarak eğitilecek
#=======================

logistic_model.fit(X_train_scaled, y_train)

knn_model.fit(X_train_scaled, y_train)

dt_model.fit(X_train_scaled, y_train)

rf_model.fit(X_train_scaled, y_train)

svm_model.fit(X_train_scaled, y_train)

#==================
# Tahmin yapılması: 
#==================
# Model eğitiminden sonra test verisini modele veriyoruz
# Burada model henüz görmediği X_test_scaled verisine bakarak machine_failure tahmini yapıyor.

y_pred_logistic = logistic_model.predict(X_test_scaled)

y_pred_knn = knn_model.predict(X_test_scaled)

y_pred_dt = dt_model.predict(X_test_scaled)

y_pred_rf = rf_model.predict(X_test_scaled)

y_pred_svm = svm_model.predict(X_test_scaled)


#===========================================
# Model Performanslarının değerlendirilmesi:
#===========================================
# Farklı metriklerle model performansının değerlendirilme nedeni gerçek bir arızayı kaöırmamak.Bu anlamda en önemli mertik ise "recall"
modeller = {
    "Logistic Regression": y_pred_logistic,
    "KNN": y_pred_knn,
    "Decision Tree": y_pred_dt,
    "Random Forest": y_pred_rf,
    "SVM": y_pred_svm
}

for model_adi, tahmin in modeller.items():

    accuracy = accuracy_score(y_test, tahmin)
    precision = precision_score(y_test, tahmin)
    recall = recall_score(y_test, tahmin)
    f1 = f1_score(y_test, tahmin)

    print(f"\n========== {model_adi} ==========")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

# Karşılaştırma sonuçlarını DataFrame haline getirebiliriz:
sonuclar = []

for model_adi, tahmin in modeller.items():

    sonuclar.append({
        "Model": model_adi,
        "Accuracy": accuracy_score(y_test, tahmin),
        "Precision": precision_score(y_test, tahmin),
        "Recall": recall_score(y_test, tahmin),
        "F1 Score": f1_score(y_test, tahmin)
    })

sonuc_df = pd.DataFrame(sonuclar)

print(sonuc_df.round(4))

"""
F1 Score : 0.9851
                 Model  Accuracy  Precision  Recall  F1 Score
0  Logistic Regression    0.9990     1.0000  0.9706    0.9851
1                  KNN    0.9990     1.0000  0.9706    0.9851
2        Decision Tree    0.9985     0.9851  0.9706    0.9778
3        Random Forest    0.9990     1.0000  0.9706    0.9851
4                  SVM    0.9990     1.0000  0.9706    0.9851
"""
# Accuracy ≈ %99.9 , F1 ≈ %98.5 gibi olağanüstü sonuçlar elde ettiğimizden data leakage ihtimalini kontrol etmeliyiz.
# print(df.columns.tolist())    ile sütun kontrollerini yaptığımızda 
# veri setinde machine_failure hedef değişkeninin yanında TWF, HDF, PWF, OSF, RNF gibi arıza gerçekleştiğini gösteren değişkenlerden yararlanılıyor bu yüzden bu beş değişkenin machine_failure ile nasıl ilişkili olduğunu doğrudan gösterelim:

failure_columns = ["twf", "hdf", "pwf", "osf", "rnf"]

print("========== ARIZA TÜRLERİ ==========")

for col in failure_columns:
    print(f"\n{col}:")
    print(pd.crosstab(df[col], df["machine_failure"]))



"""
========== ARIZA TÜRLERİ ==========

twf:
machine_failure     0    1
twf                       
0                9661  293
1                   0   46

hdf:
machine_failure     0    1
hdf                       
0                9661  224
1                   0  115

pwf:
machine_failure     0    1
pwf                       
0                9661  244
1                   0   95

osf:
machine_failure     0    1
osf                       
0                9661  241
1                   0   98

rnf:
machine_failure     0    1
rnf                       
0                9643  338
1                  18    1

#____________________
 machine_failure
0 → Makine arızalanmadı
1 → Makine arızalandı
#____________________
0 → Bu arıza türü yok
1 → Bu arıza türü var
#____________________

# Örnek olarak:
twf ile machine_failure ilişkisi:
machine_failure     0    1
twf
0                9661  293
1                   0   46

twf = 0 iken,
9661 → machine_failure = 0
293  → machine_failure = 1 yani Yani twf yokken bile bazı makineler başka nedenlerle arızalanmış.

twf = 1 iken,
0 → machine_failure = 0
46 → machine_failure = 1 yani 46 kaydın tamamında Takım aşınması arızası varsa makine arızalıdır. Buradaki ilişki %100.

# hdf ile machine_failure, pwf ile machine_failure, osf ile machine_failure arasındaki ilişkiler de yukarıdakine benzer

"""

# twf, hdf, pwf, osf sütunlarını sadece "hedef değişkenle yüksek korelasyonlu" oldukları için değil, hedefe doğrudan çok güçlü biçimde bağlı arıza göstergeleri oldukları ve erken tahmin senaryosunda bilgi sızıntısı yaratabilecekleri için çıkarıyoruz.
# rnf sütununu ise machine_failure ile güçlü ilişkili olduğu için çıkarıyoruz

#===========================================
# Hedef değişkeni ve X'i yeniden oluşturalım:
#===========================================
# Hedef değişken
y = df["machine_failure"]

# Arıza türlerini X'ten çıkar
X = df.drop(
    ["machine_failure", "twf", "hdf", "pwf", "osf", "rnf"],
    axis=1
)

print("========== X VE Y ==========")
print("X boyutu:", X.shape)
print("y boyutu:", y.shape)

print("\nX sütunları:")
print(X.columns.tolist())

#===================================
# Train/Test Split'i yeniden yapalım
#===================================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

#========================
# Yeniden Scaling yapalım
#========================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

scaler.fit_transform(X_train)

scaler.transform(X_test)    # Test verisine fit yapmıyoruz. Böylece veri sızıntısını önlüyoruz.

#===============================
# Modelleri yeniden oluşturalım:
#===============================
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

knn_model = KNeighborsClassifier(
    n_neighbors=5
)

dt_model = DecisionTreeClassifier(
    random_state=42
)

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

svm_model = SVC(
    random_state=42
)

#============================
# Modelleri yeniden eğitelim:
#============================
logistic_model.fit(X_train_scaled, y_train)

knn_model.fit(X_train_scaled, y_train)

dt_model.fit(X_train_scaled, y_train)

rf_model.fit(X_train_scaled, y_train)

svm_model.fit(X_train_scaled, y_train)

#===========================
# Tahminleri tekrar yapalım:
#===========================
y_pred_logistic = logistic_model.predict(X_test_scaled)

y_pred_knn = knn_model.predict(X_test_scaled)

y_pred_dt = dt_model.predict(X_test_scaled)

y_pred_rf = rf_model.predict(X_test_scaled)

y_pred_svm = svm_model.predict(X_test_scaled)

#===========================
# Modelleri tekrar karşılaştıralım:
#===========================
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

modeller = {
    "Logistic Regression": y_pred_logistic,
    "KNN": y_pred_knn,
    "Decision Tree": y_pred_dt,
    "Random Forest": y_pred_rf,
    "SVM": y_pred_svm
}

sonuclar = []

for model_adi, tahmin in modeller.items():

    sonuclar.append({
        "Model": model_adi,
        "Accuracy": accuracy_score(y_test, tahmin),
        "Precision": precision_score(y_test, tahmin, zero_division=0),
        "Recall": recall_score(y_test, tahmin, zero_division=0),
        "F1 Score": f1_score(y_test, tahmin, zero_division=0)
    })

sonuc_df = pd.DataFrame(sonuclar)

print("========== MODEL KARŞILAŞTIRMASI ==========")
print(sonuc_df.round(4))

"""
========== MODEL KARŞILAŞTIRMASI ==========
                 Model  Accuracy  Precision  Recall  F1 Score
0  Logistic Regression    0.9675     0.6364  0.1029    0.1772
1                  KNN    0.9740     0.8333  0.2941    0.4348
2        Decision Tree    0.9780     0.6818  0.6618    0.6716
3        Random Forest    0.9815     0.8780  0.5294    0.6606
4                  SVM    0.9715     0.8667  0.1912    0.3133

Bu sonuçlara göre aşağıda belirtilen önceliklerimize göre hangi modeli seçmemiz gerektiğini çıkartabiliriz

Öncelik        Model
Accuracy →  Random Forest

Precision → Random Forest

Recall →    Decision Tree

F1 →        Decision Tree

"""
# Arıza durumu olduğu halde modelin arızayı testip edemediği durumların tespiti bizim için kritik.Burada recall daha önemli hale geliyor.
# Recall metriğinde öne çıkan iki modelimiz Decision Tree(0.6618) ve Random Forrest(0.5294)
# Confusing matrix ile hangi modelin kaç tane arızalı makineyi kaçırdığını bulalım,

#===============================
# Decision Tree Confusion Matrix
#===============================

cm_dt = confusion_matrix(y_test, y_pred_dt)
print()
print("========== DECISION TREE CONFUSION MATRIX ==========")
print(cm_dt)

# Grafik
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_dt,
    annot=True,
    fmt="d",
    xticklabels=["Arıza Yok", "Arıza Var"],
    yticklabels=["Arıza Yok", "Arıza Var"]
)

plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Decision Tree - Confusion Matrix")

plt.show()

"""
========== DECISION TREE CONFUSION MATRIX ==========
[[1911   21]
 [  23   45]]
 
 Bu sonuçları açarsak;
 1911 makinede gerçekten arıza yokmuş ve model de "arıza yok" demiş.
 21 makinede gerçekte arıza yokmuş fakat model "arıza var" demiş.
 23 makinede gerçekte arıza varmış fakat model "arıza yok" demiş.False Negative değerini mümkün olduğunca azaltmak istiyoruz.
 45 makinede gerçekten arıza varmış ve model bunu doğru şekilde tespit etmiş.
 Burada Recall.2ın önemi belirginleşiyor.
 Accuracy toplam örnek sayısına göre sadece başarılı olanları esas alarak hesaplandığı, Recall ise yanlış yapılan tahminleri de dikkate alarak hesaplandığı için accuracy'nin tek başına alınması doğru olmaz

 """
#===============================
# Random Forest Confusion Matrix
#===============================

cm_rf = confusion_matrix(y_test, y_pred_rf)
print()
print("========== RANDOM FOREST CONFUSION MATRIX ==========")
print(cm_rf)

# Grafik
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_rf,
    annot=True,
    fmt="d",
    xticklabels=["Arıza Yok", "Arıza Var"],
    yticklabels=["Arıza Yok", "Arıza Var"]
)

plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Random Forest - Confusion Matrix")

plt.show()

"""
========== RANDOM FOREST CONFUSION MATRIX ==========
[[1927    5]
 [  32   36]]

 1927 makinede gerçekten arıza yokmuş ve model de "arıza yok" demiş.
 5 makinede gerçekte arıza yokmuş fakat model "arıza var" demiş.
 32 makinede gerçekte arıza varmış fakat model "arıza yok" demiş.False Negative değerini mümkün olduğunca azaltmak istiyoruz.
 36 makinede gerçekten arıza varmış ve model bunu doğru şekilde tespit etmiş.
 
 Random Forest Sağlam makineleri daha iyi ayırt ediyor ancak arızalı makineleri yakalamak konusunda Decision tree'de daha kötü.
 Burada toplam sağlam makine sayısı daha çok çıktığından accuracy daha yüksek çıkıyor

 """
# Şu anda Decision tree daha kullanışlı görünüyor.
# O zaman Decision Tree'yi GridSearchCV ile optimize edelim.
# Burada amacımız özellikle Recall ve F1 Score'u iyileştirmek.

# Decision Tree ve parametreleri:
dt = DecisionTreeClassifier(
    random_state=42
)

param_grid = {
    "max_depth": [3, 5, 7, 10, None],   # max_depth → ağacın maksimum derinliği
    "min_samples_split": [2, 5, 10, 20],    # min_samples_split → bir düğümün bölünebilmesi için gereken minimum gözlem sayısı
    "min_samples_leaf": [1, 2, 5, 10],  #min_samples_leaf → yaprakta bulunması gereken minimum gözlem sayısı
    "class_weight": [None, "balanced"]  #class_weight="balanced" → azınlık sınıfı olan machine_failure=1 sınıfına daha fazla ağırlık verir.
}
# GridSearchCV
grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=5,
    scoring="recall",   # Bu projede Recall'ı önceliklendiriiyoruz yani en iyi modeli recall'e göre seçiyooruz
    n_jobs=-1
)
# Eğitimi başlatalım: Decision Tree için scaling zorunlu değil,Bu nedenle X_train ve y_train kullanabiliriz,
grid_search.fit(X_train, y_train)

# En iyi parametreleri görelim:
print()
print("========== EN İYİ PARAMETRELER ==========")
print(grid_search.best_params_)
print()
print("\n========== EN İYİ CROSS VALIDATION RECALL ==========")
print(grid_search.best_score_)
"""
========== EN İYİ PARAMETRELER ==========
{'class_weight': 'balanced', 'max_depth': 5, 'min_samples_leaf': 10, 'min_samples_split': 2}


========== EN İYİ CROSS VALIDATION RECALL ==========
0.9261952861952863
"""
#Şimdi bu parametrelerle oluşturulan modeli hiç görmediği test verisinde değerlendirmemiz gerekiyor.
# Önce en iyi modeli alalım:
best_dt = grid_search.best_estimator_
#Sonra test setinde tahmin:
y_pred_dt_tuned = best_dt.predict(X_test)
# Yeni modeli değerlendirelim:
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

accuracy = accuracy_score(y_test, y_pred_dt_tuned)
precision = precision_score(y_test, y_pred_dt_tuned, zero_division=0)
recall = recall_score(y_test, y_pred_dt_tuned, zero_division=0)
f1 = f1_score(y_test, y_pred_dt_tuned, zero_division=0)
print()
print("========== OPTİMİZE DECISION TREE ==========")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))
# Ardından Confusion Matrix:
from sklearn.metrics import confusion_matrix

cm_dt_tuned = confusion_matrix(
    y_test,
    y_pred_dt_tuned
)
print()
print("========== OPTİMİZE DECISION TREE CONFUSION MATRIX ==========")
print(cm_dt_tuned)

print()
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_dt_tuned,
    annot=True,
    fmt="d",
    xticklabels=["Arıza Yok", "Arıza Var"],
    yticklabels=["Arıza Yok", "Arıza Var"]
)

plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Optimize Decision Tree - Confusion Matrix")

plt.show()

"""
========== OPTİMİZE DECISION TREE ==========
Accuracy : 0.929
Precision: 0.3093
Recall   : 0.8824
F1 Score : 0.458

========== OPTİMİZE DECISION TREE CONFUSION MATRIX ==========
[[1798  134]
 [   8   60]]
 
Eski Decision Tree Daha az yanlış alarm ama daha fazla arıza kaçırıyor.

Optimize Decision Tree Daha fazla arızayı yakalıyor ama daha fazla yanlış alarm üretiyor.

Endüstriyel bakım açısından ben şu anda Optimize Decision Tree'yi daha değerli buluyorum,
 çünkü gerçek arızayı kaçırmanın maliyeti genellikle yanlış alarm vermekten daha yüksek olabilir."""



# Şimdi Random Forest'ı GridSearchCV ile optimize edeceğiz. 
# Burada da class_weight="balanced" kullanacağız; ancak bu kez Recall'ı tek başına değil, F1 Score'u optimize ederek daha dengeli bir model arayalım.
# Bu kez F1'i optimize ederek Precision ve Recall arasında daha dengeli bir model arıyoruz.
#============================
#Random Forest + GridSearchCV
#============================

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

param_grid_rf = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "class_weight": [None, "balanced"]
}

grid_search_rf = GridSearchCV(
    estimator=rf,
    param_grid=param_grid_rf,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_search_rf.fit(X_train, y_train)

# En iyi parametreleri görelim:
print()
print("========== RANDOM FOREST EN İYİ PARAMETRELER ==========")
print(grid_search_rf.best_params_)
print()
print("\n========== EN İYİ CROSS VALIDATION F1 ==========")
print(grid_search_rf.best_score_)

"""
========== RANDOM FOREST EN İYİ PARAMETRELER ==========
{'class_weight': 'balanced', 'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}


========== EN İYİ CROSS VALIDATION F1 ==========
0.698777007306419
"""
#Optimize edilmiş Random Forest:
best_rf = grid_search_rf.best_estimator_

y_pred_rf_tuned = best_rf.predict(X_test)

# Test sonuçlarını hesaplayalım:
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

accuracy_rf = accuracy_score(y_test, y_pred_rf_tuned)

precision_rf = precision_score(
    y_test,
    y_pred_rf_tuned,
    zero_division=0
)

recall_rf = recall_score(
    y_test,
    y_pred_rf_tuned,
    zero_division=0
)

f1_rf = f1_score(
    y_test,
    y_pred_rf_tuned,
    zero_division=0
)

print("========== OPTİMİZE RANDOM FOREST ==========")
print("Accuracy :", round(accuracy_rf, 4))
print("Precision:", round(precision_rf, 4))
print("Recall   :", round(recall_rf, 4))
print("F1 Score :", round(f1_rf, 4))

# Confusion Matrix:
from sklearn.metrics import confusion_matrix

cm_rf_tuned = confusion_matrix(
    y_test,
    y_pred_rf_tuned
)

print("========== OPTİMİZE RANDOM FOREST CONFUSION MATRIX ==========")
print(cm_rf_tuned)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_rf_tuned,
    annot=True,
    fmt="d",
    xticklabels=["Arıza Yok", "Arıza Var"],
    yticklabels=["Arıza Yok", "Arıza Var"]
)

plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title("Optimize Random Forest - Confusion Matrix")

plt.show()

"""
========== EN İYİ CROSS VALIDATION F1 ==========
0.698777007306419
========== OPTİMİZE RANDOM FOREST ==========
Accuracy : 0.982
Precision: 0.75
Recall   : 0.7059
F1 Score : 0.7273
========== OPTİMİZE RANDOM FOREST CONFUSION MATRIX ==========
[[1916   16]
 [  20   48]]"""

# Optimize Decision Tree ve Optimize Random Forest tahmin sonuçlarını karşılaştırırsak:
"""
| Metrik    | Optimize Decision Tree | **Optimize Random Forest** |
| --------- | ---------------------: | -------------------------: |
| Accuracy  |                 92,90% |                 **98,20%** |
| Precision |                 30,93% |                 **75,00%** |
| Recall    |             **88,24%** |                     70,59% |
| F1 Score  |                 45,80% |                 **72,73%** |
| FN        |                  **8** |                         20 |
| TP        |                 **60** |                         48 |
| FP        |                    134 |                     **16** |

    Optimize Decision Tree, %88,24 Recall değeriyle gerçek makine arızalarını yakalama konusunda daha başarılı olmuştur.
Test veri setindeki 68 gerçek arızanın 60'ını doğru tespit etmiş ve yalnızca 8 arızayı kaçırmıştır. 
Ancak bunun karşılığında 134 yanlış alarm üretmiş ve Precision değeri %30,93'te kalmıştır.

    Optimize Random Forest ise %98,20 Accuracy, %75 Precision ve %72,73 F1 Score değerleriyle daha dengeli bir performans göstermiştir.
Ayrıca yalnızca 16 yanlış pozitif tahminde bulunmuştur. Bu nedenle model, arızaları tespit etme konusunda Decision Tree kadar agresif olmasa da yanlış alarmları önemli ölçüde azaltmıştır.
"""
"""
Bu proje kapsamında Optimize Random Forest final model olarak seçilmiştir. Bunun temel nedeni, yalnızca Accuracy değerinin yüksek olması değil; Precision, Recall ve F1 Score arasında daha dengeli bir performans göstermesidir.

Bununla birlikte, endüstriyel bakım açısından arıza kaçırmanın maliyeti yanlış alarm vermekten daha yüksek kabul edilirse, Optimize Decision Tree'nin %88,24'lük Recall değeri alternatif olarak değerlendirilebilir.

Dolayısıyla model seçimi yalnızca tek bir başarı metriğine göre değil, iş probleminin öncelikleri ve yanlış tahminlerin oluşturabileceği maliyetler dikkate alınarak yapılmıştır."""

#==================================
# Şimdi Feature Importance yapalım:
#==================================
# Final model olarak seçtiğimiz Optimize Random Forest için Feature Importance yapıyoruz.
# Bu sayede modelin tahmin yaparken hangi bağımsız değişkenlerden daha fazla yararlandığını anlayabileceğiz.
best_rf
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_rf.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("========== FEATURE IMPORTANCE ==========")
print(feature_importance)

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.show()

"""
========== FEATURE IMPORTANCE ==========
                   Feature  Importance
3              torque_[nm]    0.322362
2   rotational_speed_[rpm]    0.286201
4          tool_wear_[min]    0.213284
0      air_temperature_[k]    0.098706
1  process_temperature_[k]    0.063921
5                   type_L    0.009123
6                   type_M    0.006403

Bu sonuçlara göre en önemli üç değişkenin toplamda Torque + rotational speed + tool wear ≈ %82,2 ağırlığa sahip olduğunu görüyoruz.

# Fature Importance bize hangi değişkenlerin daha önemli olduğunu gösterdi.
# Şimdi sıra bu değişkenlerin yüksek olduğu durumda arıza ihtimalinin artıp azaldığını anlamada. Bunun için ise SHAP analizi yapıyoruz
"""

#=============
# SHAP ANALİZİ
#=============
explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_test) # test verisi için SHAP değerlerini hesaplayalım
# Boyut kontrolü:
print(type(shap_values))   #<class 'numpy.ndarray'> , #shap_values bir NumPy array olarak dönmüş
print("SHAP boyutu:", shap_values.shape)    #2000 → Test veri setindeki gözlem sayısı, 7 → Modelde kullanılan özellik sayısı, 2 → İki hedef sınıfı:(0 = Arıza yok,1 = Arıza var)

#Arıza sınıfının SHAP değerlerini alalım:
shap_values_failure = shap_values[:, :, 1]

print("Arıza sınıfı SHAP boyutu:", shap_values_failure.shape)

# İlk SHAP grafiğimizi oluşturalım:
shap.summary_plot(
    shap_values_failure,
    X_test
)
"""
Shap grafiği okuma: 
Dikey eksen Değişkenlerin önem sırasını gösterir.üst sıralardaysa, bunlar model için daha önemlidir.
Yatay eksen SHAP değerini gösterir.
    SHAP < 0 modelin arıza yok tahminini destekleme eğilimini,
    SHAP > 0 modelin arıza var tahminini destekleme eğilimini gösterir.

Renk: Noktaların rengi değişken değerinin düşük veya yüksek olduğunu gösterir.
🔴 Kırmızı → yüksek değişken değeri, 🔵 Mavi → düşük değişken değeri,
Örneğin torque_[nm] için: yüksek değerler pozitif SHAP tarafında yoğunlaşıyorsa:
Yüksek tork değerleri modelin arıza tahminini artırma eğilimindedir.
Eğer tam tersiyse:Düşük tork değerleri arıza tahminini artırma eğilimindedir.

"""
# En önemli üç değişkenin (Torque, rotational speed, tool wear) ayrı ayrı SHAP analizini yapalım:
shap.dependence_plot(
    "torque_[nm]",
    shap_values_failure,
    X_test
)

shap.dependence_plot(
    "tool_wear_[min]",
    shap_values_failure,
    X_test
)

shap.dependence_plot(
    "rotational_speed_[rpm]",
    shap_values_failure,
    X_test
)


"""
1. SHAP Summary Plot — genel sonuç:
İlk grafiğimiz:
torque_[nm]
rotational_speed_[rpm]
tool_wear_[min]
değişkenlerinin model açısından açık ara en önemli üç değişken olduğunu gösteriyor.
Bu sonuç, daha önce bulduğumuz Feature Importance ile uyumlu.
Dolayısıyla modelin kararlarında ağırlıklı olarak mekanik çalışma koşulları ve takım aşınması öne çıkıyor.

2. Torque — en önemli değişken:
X ekseni: torque_[nm]
Y ekseni: Torque'un SHAP değeri.
Grafikte yaklaşık olarak:
20–45 Nm civarında SHAP değerleri çoğunlukla negatif.
45–50 Nm civarında belirgin bir geçiş görülüyor.
50 Nm'nin üzerinde SHAP değerleri hızla pozitif değerlere çıkıyor.

Bunun model açısından yorumu:
Yaklaşık 50 Nm ve üzerindeki yüksek tork değerleri, modelin machine_failure = 1 yani arıza tahminini belirgin biçimde artırma eğilimindedir.
Özellikle 60–70 Nm civarında SHAP değerlerinin yaklaşık +0,2 ile +0,45 seviyelerine çıkması dikkat çekiyor.
Burada önemli bir ayrıntı Grafiğin sağ tarafındaki renk skalası tool_wear_[min].
Yani bu grafik sadece:"Tork önemli."demiyor.
Aynı zamanda tork ile takım aşınması arasında modelin kararlarında bir etkileşim olabileceğine dair ipucu veriyor.

3. Tool Wear — çok belirgin bir eşik etkisi:
X ekseni: tool_wear_[min] Yaklaşık 0–180 dakika arasında SHAP değerleri çoğunlukla negatif bölgede.
Ancak:≈ 190–200 dakika civarından sonra SHAP değerleri hızla yükseliyor.
200 dakikanın üzerinde ise birçok gözlemde:SHAP > 0 oluyor.
Dolayısıyla model açısından: Takım aşınmasının belirli bir seviyenin üzerine çıkması, makine arızası tahminini belirgin biçimde artırmaktadır.
Gerçek hayatta şu şekilde yorumlanabilir:
Takım aşınması kritik seviyeye yaklaştığında, arıza riski açısından daha sıkı takip veya önleyici bakım planlaması düşünülebilir.
Ama yine de "200 dakika kesin arıza sınırıdır" diyemeyiz.

4. Rotational Speed:
rotational_speed_[rpm] ile SHAP arasındaki ilişkiyi görüyoruz.
Özellikle yaklaşık: 1200–1400 rpm aralığında SHAP değerlerinin pozitif olduğu noktalar var.
Yaklaşık:1400–1900 rpm aralığında ise SHAP değerleri büyük ölçüde negatif.
Dolayısıyla model:Özellikle düşük devir hızlarında arıza tahminini artırma eğilimi gösteriyor.
Bununla birlikte bu değişkende torque ve tool wear kadar basit ve tek yönlü bir ilişki yok.
Grafikte farklı bölgelerde dağınık noktalar bulunuyor.Bu nedenle "1400 rpm altında kesin arıza olur." demek yerine,
"Rotational speed değişkeninin model üzerindeki etkisi doğrusal değildir ve özellikle düşük devir bölgelerinde arıza tahminini artıran SHAP değerleri gözlenmiştir" diyebiliriz.


"""