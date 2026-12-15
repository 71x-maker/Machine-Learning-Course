## ผลการทดลอง

| Method | Clusters | Noise % | Silhouette | Davies-Bouldin | Purity | ARI | NMI | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K-Means | 5 | 0.00 | 0.1864 | 1.5888 | 0.8277 | 0.1036 | 0.0815 | 0.5190 | 0.3200 | 0.3010 | 0.2787 |
| DBSCAN | 8 | 4.47 | 0.3155 | 0.5470 | 0.8449 | 0.1274 | 0.0784 | 0.7871 | 0.4198 | 0.2173 | 0.2221 |

# การจัดกลุ่มสัญญาณไฟฟ้าหัวใจ (ECG Clustering)

รายวิชา 04-624-201 Machine Learning
ภาควิชาวิศวกรรมคอมพิวเตอร์ คณะวิศวกรรมศาสตร์ มหาวิทยาลัยเทคโนโลยีราชมงคลธัญบุรี
ใบงานที่ 2: Clustering (พื้นฐานการจัดกลุ่มข้อมูล)

- นายธ๊ธัช เลาบุญเสถียร
- 116810400179-1
- sec 1

---

## 1. วัตถุประสงค์

1. เข้าใจหลักการจัดกลุ่มข้อมูลตามความคล้ายคลึงของคุณลักษณะ
2. เตรียมข้อมูลและเขียนโปรแกรมจัดกลุ่มด้วยอัลกอริทึมที่เหมาะสม
3. วิเคราะห์ ประเมินคุณภาพ และอธิบายผลการจัดกลุ่ม

## 2. ข้อมูลที่ใช้

- **ชุดข้อมูล:** [MIT-BIH Arrhythmia Heartbeat (shayanfazeli/heartbeat)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- **ไฟล์ที่ใช้:** `mitbih_train.csv`
- **โครงสร้างข้อมูล:** แต่ละแถวคือจังหวะการเต้นของหัวใจ 1 จังหวะ ประกอบด้วยค่าสัญญาณ ECG 187 จุด และคอลัมน์สุดท้ายเป็นป้ายกำกับ (label) 0 ถึง 4

| Label | ความหมาย | จำนวนในข้อมูลทั้งหมด |
|---|---|---|
| 0 | N: Normal | 72,471 |
| 1 | S: Supraventricular | 2,223 |
| 2 | V: Ventricular | 5,788 |
| 3 | F: Fusion | 641 |
| 4 | Q: Unknown | 6,431 |

ในการทดลองใช้การสุ่มแบบแบ่งชั้น (stratified sample) จำนวน 10,000 แถว เพื่อให้การคำนวณเร็วขึ้น และคงสัดส่วนของแต่ละคลาสไว้

> ข้อมูลนี้ไม่ได้รวมอยู่ใน repository เพราะมีขนาดใหญ่ ให้ดาวน์โหลดจากลิงก์ด้านบนแล้ววางไว้ในโฟลเดอร์ `data/`

## 3. ขั้นตอนการทำงาน

```mermaid
flowchart TD
    A[โหลดข้อมูล mitbih_train.csv] --> B[สุ่มตัวอย่างแบบแบ่งชั้น 10,000 แถว]
    B --> C[ตรวจค่าว่าง และเติมด้วยค่าเฉลี่ย]
    C --> D[ปรับมาตราส่วนด้วย StandardScaler]
    D --> E[Elbow Method และ Silhouette เลือกค่า k]
    D --> F[K-Means จัดกลุ่ม k = 5]
    D --> G[PCA ลดเหลือ 10 มิติ]
    G --> H[เลือก eps จาก k-distance graph]
    H --> I[DBSCAN จัดกลุ่ม]
    F --> J[ประเมินผล]
    I --> J
    J --> K[ตาราง metrics และกราฟ]
```

### รายละเอียดแต่ละขั้น

- **การเตรียมข้อมูล:** ตรวจค่าว่างซึ่งในชุดข้อมูลนี้ไม่พบ จากนั้นใช้ `StandardScaler` เพราะการจัดกลุ่มที่อาศัยระยะห่างไวต่อขนาดของค่า
- **K-Means:** ใช้ `n_clusters = 5` ตามจำนวนคลาสในข้อมูล และเลือกค่า k ด้วย Elbow Method ร่วมกับ Silhouette Score
- **DBSCAN:** ทำงานบนข้อมูลที่ลดมิติด้วย PCA เหลือ 10 มิติ โดยเลือก `eps` จากจุดหักงอของกราฟ k-distance และกำหนด `min_samples = 10`
- **การจับคู่ cluster กับ label:** ใช้ Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) จับคู่แต่ละ cluster กับคลาสจริงที่ตรงที่สุด เพื่อคำนวณ Accuracy, Precision, Recall และ F1-score

## 4. ตัวชี้วัดที่ใช้

| กลุ่ม | ตัวชี้วัด | ใช้ label หรือไม่ | ความหมาย |
|---|---|---|---|
| Internal | Silhouette | ไม่ใช้ | ใกล้ 1 แสดงว่ากลุ่มแยกกันชัด |
| Internal | Davies-Bouldin | ไม่ใช้ | ค่ายิ่งต่ำยิ่งดี |
| External | Purity | ใช้ | สัดส่วนของคลาสที่พบมากที่สุดในแต่ละ cluster |
| External | ARI | ใช้ | ใกล้ 1 แสดงว่าตรงกับ label จริงมาก ใกล้ 0 คือสุ่ม |
| External | NMI | ใช้ | ความสัมพันธ์ระหว่าง cluster กับ label (0 ถึง 1) |
| Classification | Accuracy, Precision, Recall, F1 (macro) | ใช้ | ใช้หลังจับคู่ cluster กับ label แล้ว |

## 5. ผลการทดลอง

| Method | Clusters | Noise % | Silhouette | Davies-Bouldin | Purity | ARI | NMI | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| K-Means | 5 | 0.00 | 0.1864 | 1.5888 | 0.8277 | 0.1036 | 0.0815 | 0.5190 | 0.3200 | 0.3010 | 0.2787 |
| DBSCAN | 8 | 4.47 | 0.3155 | 0.5470 | 0.8449 | 0.1274 | 0.0784 | 0.7871 | 0.4198 | 0.2173 | 0.2221 |

### ผังกราฟ

**Elbow Method และ Silhouette เทียบค่า k**

![Elbow and Silhouette](figures/01_elbow_silhouette.png)

**k-distance graph สำหรับเลือก eps ของ DBSCAN**

![k-distance](figures/02_dbscan_kdistance.png)

**เปรียบเทียบ label จริงกับผลการจัดกลุ่มในพื้นที่ PCA 2 มิติ**

![PCA comparison](figures/03_pca_comparison.png)

**Confusion matrix ของ K-Means หลังจับคู่กับ label**

![Confusion matrix](figures/04_confusion_kmeans.png)

**รูปคลื่น ECG เฉลี่ยของแต่ละ cluster (K-Means)**

![Waveforms](figures/05_kmeans_waveforms.png)

## 6. การวิเคราะห์ผล

- **K-Means** ได้ Macro F1 ที่ 0.2787 สูงกว่า DBSCAN เล็กน้อย แสดงว่าการแบ่งออกเป็น 5 กลุ่มให้ผลที่สม่ำเสมอกว่าเมื่อพิจารณาทุกคลาสเท่า ๆ กัน
- **DBSCAN** ได้ Accuracy สูงถึง 0.7871 แต่ไม่ได้หมายความว่าดีกว่า เพราะข้อมูลประมาณ 82% เป็นคลาส N หากโมเดลจัดส่วนใหญ่ไปอยู่กลุ่มเดียวกับ N จะได้ Accuracy สูงโดยที่แยกคลาสที่หายากไม่ได้ จึงควรใช้ Macro F1 เป็นตัวเปรียบเทียบหลัก
- **Silhouette ของ DBSCAN สูงกว่า K-Means** แต่คำนวณเฉพาะจุดที่ไม่ใช่ noise ในพื้นที่ PCA จึงไม่สามารถเทียบกับ K-Means ได้โดยตรง
- **ARI และ NMI ต่ำทั้งสองวิธี** (ต่ำกว่า 0.13) แสดงว่าการจัดกลุ่มโดยไม่มี label ยังแยกคลาสได้ไม่ชัด เนื่องจากสัญญาณ ECG ของคลาสต่าง ๆ มีรูปร่างคล้ายกันมาก และคลาส S, F ที่มีจำนวนน้อยมากถูกกลืนไปกับกลุ่มใหญ่

## 7. ข้อจำกัด

- ใช้ข้อมูลเพียง 10,000 แถวจากทั้งหมด 87,554 แถวเพื่อลดเวลาในการคำนวณ ผลอาจต่างจากการใช้ข้อมูลทั้งหมด
- ข้อมูลไม่สมดุล คลาส N มีมากกว่าคลาสอื่นมาก ทำให้ตัวชี้วัดบางตัวมีอคติ
- K-Means สมมติว่าแต่ละกลุ่มเป็นทรงกลมและมีขนาดใกล้เคียงกัน ซึ่งไม่ตรงกับลักษณะข้อมูลนี้
- DBSCAN ไวต่อค่า `eps` และ `min_samples` และให้ผลไม่ค่อยเสถียรเมื่อเปลี่ยนค่าเพียงเล็กน้อย
- การจับคู่ cluster กับ label ทำให้ Accuracy และ F1 ขึ้นกับวิธีจับคู่ จึงควรใช้ร่วมกับ ARI และ NMI

## 8. แนวทางการประยุกต์ใช้

- ใช้คัดกรองสัญญาณเบื้องต้นเพื่อแยกจังหวะที่ดูผิดปกติออกจากจังหวะปกติ เพื่อให้แพทย์หรือผู้เชี่ยวชาญตรวจต่อ
- ใช้จัดกลุ่มสัญญาณที่ยังไม่มี label เพื่อช่วยสร้างข้อมูลสำหรับการเรียนรู้แบบมีผู้สอนในอนาคต
- ควรระลึกว่าผลจากงานนี้เป็นการศึกษาเชิงทดลอง ไม่ใช่เครื่องมือวินิจฉัยทางการแพทย์

## 9. โครงสร้างโปรเจกต์

```
ml2clustering/
├── data/              # ข้อมูล CSV จาก Kaggle (ไม่อัปขึ้น GitHub)
├── figures/           # กราฟและตารางผลลัพธ์
│   ├── 01_elbow_silhouette.png
│   ├── 02_dbscan_kdistance.png
│   ├── 03_pca_comparison.png
│   ├── 04_confusion_kmeans.png
│   ├── 05_kmeans_waveforms.png
│   └── results_summary.csv
├── notebooks/         # ไฟล์ทดลอง (ถ้ามี)
├── src/
│   └── clustering.py  # โค้ดหลัก
├── .gitignore
├── requirements.txt
└── README.md
```

## 10. วิธีติดตั้งและรัน

1. Clone repository
   ```bash
   git clone https://github.com/71x-maker/ml2clustering.git
   cd ml2clustering
   ```
2. สร้างและเปิดใช้งาน virtual environment
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```
3. ติดตั้งไลบรารี
   ```bash
   pip install -r requirements.txt
   ```
4. ดาวน์โหลด `mitbih_train.csv` จาก Kaggle แล้ววางไว้ในโฟลเดอร์ `data/`
5. รันโปรแกรม
   ```bash
   python src/clustering.py
   ```
   ผลลัพธ์จะถูกบันทึกในโฟลเดอร์ `figures/`

## 11. สรุป

การจัดกลุ่มสัญญาณ ECG ด้วย K-Means และ DBSCAN สามารถแยกรูปร่างของสัญญาณออกเป็นกลุ่มได้ในระดับหนึ่ง โดย K-Means ให้ Macro F1 สูงกว่าเล็กน้อย ส่วน DBSCAN ให้ Silhouette และ Davies-Bouldin ที่ดีกว่า แต่ค่า ARI และ NMI ของทั้งสองวิธียังต่ำ สะท้อนว่าการจัดกลุ่มแบบไม่มี label ไม่เพียงพอสำหรับการแยกคลาสของ ECG ได้อย่างแม่นยำ การใช้ข้อมูลทั้งหมด หรือใช้วิธีลดมิติและการจัดกลุ่มขั้นสูงกว่านี้ อาจช่วยปรับปรุงผลได้
