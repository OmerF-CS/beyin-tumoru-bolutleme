| Yöntem | Tür | Dice (tümörlü kesit) | IoU (tümörlü kesit) | Dice (tüm kesitler) | Dice (hasta bazlı) | HD95 medyan (px) | Tespit duyarlılık | Tespit özgüllük | Süre (ms/kesit) | Parametre (M) |
|---|---|---|---|---|---|---|---|---|---|---|
| Çok seviyeli Otsu | Klasik (öğrenmesiz) | 0.508 ± 0.421 | 0.451 | 0.208 | 0.256 ± 0.251 | 15.3 | 1.000 | 0.060 | 11.8 | 0.00 |
| K-ortalamalar | Klasik (öğrenmesiz) | 0.547 ± 0.392 | 0.472 | 0.209 | 0.274 ± 0.212 | 14.2 | 1.000 | 0.043 | 25.1 | 0.00 |
| Asimetri + histerezis | Klasik (öğrenmesiz) | 0.604 ± 0.402 | 0.538 | 0.532 | 0.517 ± 0.296 | 7.7 | 0.895 | 0.497 | 16.7 | 0.00 |
| Asimetri + watershed | Klasik (öğrenmesiz) | 0.606 ± 0.407 | 0.545 | 0.535 | 0.510 ± 0.290 | 9.0 | 0.895 | 0.500 | 20.8 | 0.00 |
| Asimetri + Chan–Vese | Klasik (öğrenmesiz) | 0.606 ± 0.404 | 0.542 | 0.535 | 0.522 ± 0.298 | 7.2 | 0.890 | 0.500 | 28.1 | 0.00 |
| Öznitelik + Random Forest | Klasik makine öğrenmesi | 0.712 ± 0.247 | 0.601 | 0.570 | 0.635 ± 0.195 | 9.0 | 0.972 | 0.500 | 70.3 | 0.00 |
| Random Forest + komşu kesit | Klasik ML + hacim son işlemesi | 0.674 ± 0.308 | 0.576 | 0.778 | 0.645 ± 0.247 | 7.8 | 0.867 | 0.829 | 70.9 | 0.00 |
| Asimetri + Chan–Vese + komşu kesit | Klasik + hacim son işlemesi | 0.588 ± 0.416 | 0.528 | 0.704 | 0.558 ± 0.319 | 6.0 | 0.773 | 0.761 | 28.7 | 0.00 |
