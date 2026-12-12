# Літературні кандидати для порівняння

Ці результати не можна напряму прирівнювати до нашої 3-класової класифікації
10-секундних вікон: частина робіт класифікує окремі удари за AAMI, а AFDB-роботи
розв'язують бінарну задачу AF/non-AF. Вони придатні лише як контекст із чітко
вказаним протоколом.

1. Zhang et al., “Interpatient ECG Heartbeat Classification with an Adversarial
   Convolutional Neural Network”, 2021. MIT-BIH, стандартний patient-disjoint
   DS1/DS2; sensitivity SVEB `78.8%`, VEB `92.5%`, precision `90.8%` і
   `94.3%`. DOI:
   [10.1155/2021/9946596](https://doi.org/10.1155/2021/9946596), відкрите
   першоджерело: [PMC8181174](https://pmc.ncbi.nlm.nih.gov/articles/PMC8181174/).

2. Xu et al., “Interpatient ECG Arrhythmia Detection by Residual Attention
   CNN”, 2022. MIT-BIH, inter-patient DS1/DS2; accuracy `98.5%`, F1 класів S/V
   `82.8% / 91.7%`. DOI:
   [10.1155/2022/2323625](https://doi.org/10.1155/2022/2323625), відкрите
   першоджерело: [PMC9012615](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012615/).

3. Farag, “A Tiny Matched Filter-Based CNN for Inter-Patient ECG
   Classification and Arrhythmia Detection at the Edge”, 2023. MIT-BIH,
   inter-patient; середні accuracy/sensitivity/F1 `98.18% / 91.90% / 92.17%`,
   sensitivity SVEB/VEB `85.3% / 96.34%`. DOI:
   [10.3390/s23031365](https://doi.org/10.3390/s23031365), відкрите
   першоджерело: [PMC9919183](https://pmc.ncbi.nlm.nih.gov/articles/PMC9919183/).

4. Oliveira et al., “Inter-patient detection of atrial fibrillation in short
   ECG segments based on LSTM network with multiple input layers”, 2022.
   AFDB, явно inter-patient, 10-секундні сегменти; sensitivity/specificity/
   accuracy `91.53±5.41% / 91.08±4.68% / 90.87±5.10%`. DOI:
   [10.1007/s42600-022-00198-z](https://doi.org/10.1007/s42600-022-00198-z).
   Це найближчий кандидат за довжиною вікна, але задача бінарна й використовує
   RR-ознаки.

5. Mousavi et al., “ECGNET: Learning where to attend for detection of atrial
   fibrillation with deep visual attention”, 2019. AFDB, 5-секундні сегменти;
   sensitivity/specificity/accuracy `99.53% / 99.26% / 99.40%`. DOI:
   [10.1109/BHI.2019.8834637](https://doi.org/10.1109/BHI.2019.8834637),
   відкрите першоджерело:
   [PMC7570949](https://pmc.ncbi.nlm.nih.gov/articles/PMC7570949/).
   У доступному описі не підтверджено patient-disjoint split; позначати як
   **intra-patient або перевірити вручну**, не ставити поруч з inter-patient
   числами без застереження.

6. Oh et al., “Automated diagnosis of arrhythmia using combination of CNN and
   LSTM techniques with variable length heart beats”, 2018. MIT-BIH,
   10-fold CV; accuracy/sensitivity/specificity `98.10% / 97.50% / 98.70%`.
   DOI:
   [10.1016/j.compbiomed.2018.06.002](https://doi.org/10.1016/j.compbiomed.2018.06.002).
   Першоджерело не декларує patient-disjoint folds, тому це
   **intra-patient або перевірити вручну**.

Базовий стандарт patient-disjoint DS1/DS2: de Chazal et al., 2004,
DOI [10.1109/TBME.2004.827359](https://doi.org/10.1109/TBME.2004.827359).
Важливе обмеження для нашого `split_v2`: записи 201/202 належать одному
пацієнту, тому 202 перенесено до train; наш split не можна називати незміненим
класичним DS2.
