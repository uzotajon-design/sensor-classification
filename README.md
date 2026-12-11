# Sensor ma'lumotlarini mashinali o'qitish yordamida sinflashtirish

"Mashinalar intellekti" fanidan mustaqil ish uchun dastur kodi.

Smartfon akselerometri va giroskopi ma'lumotlari asosida insonning 6 xil harakati
(yurish, zinadan chiqish, zinadan tushish, o'tirish, turish, yotish) 6 ta algoritm bilan sinflashtiriladi:
k-NN, qaror daraxti, Random Forest, logistik regressiya, SVM va MLP.

## Dataset

UCI HAR – Human Activity Recognition Using Smartphones:
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Arxivni yuklab, ichidagi `UCI HAR Dataset` papkasini shu papkaga chiqaring
(dataset hajmi katta bo'lgani uchun repozitoriyga qo'shilmagan).

## Ishga tushirish

```
pip install -r requirements.txt
python sensor_classification.py --data "UCI HAR Dataset" --out results
```

Natijalar `results/` papkasiga yoziladi: `metrics.csv`, `svm_cv.csv`, `report_best.txt` va grafiklar.

## Asosiy natijalar (test to'plami, 9 ta yangi odam)

| Model | 561 ta tayyor belgi, F1 | 93 ta o'z belgimiz, F1 |
|---|---|---|
| Logistik regressiya | 0,954 | 0,907 |
| SVM (RBF) | 0,954 | 0,911 |
| MLP | 0,944 | 0,908 |
| Random Forest | 0,927 | 0,903 |
| k-NN | 0,883 | 0,849 |
| Qaror daraxti | 0,861 | 0,860 |
