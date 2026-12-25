1. Z0a eğitim içermediği için Z_calistir'e beşinci bir aşama olarak eklendi (--stage katlama). Tanımdaki dört aşama (gercek, altorneklem, sure, perm) değişmedi.
   Z_rapor'a da eğitim içermeyen işler için üçüncü bir kip eklendi (--mode kisa; dosya yazmaz).
2. Z0a "tek sınıflı iç kat": iç StratifiedGroupKFold'un test katında tek sınıf bulunması (AUC hesaplanamaz). "Pozitif kişi sayısı" dış test katındaki
   pozitif kişi sayısıdır. Ardışık kimlik: S111'in alfabetik sırasında komşu kişi çiftleri (2200 çift = 110 × 20). Ek olarak kimlik numarası tam 1 farklı
   olan çiftlerin oranı da verildi (betimsel).
3. Z1: işaret zamanları .set dosyasından veri dizisi okunmadan (scipy.io.loadmat, variable_names) alındı. Kayıt tarihi EEG.etc.T0; 135 kişide 01 denetim
   dosyasındaki rec_datetime ile aynı. sub-2019cg'de K3 eksik; SimpleImputer(medyan) eğitim kişilerinin ortancasıyla doldurur.
4. Z1 işlem geçmişi metninin arındırılması: sürücü harfiyle başlayan yollar, .set/.bdf/.fdt/.xyz/.ced/.loc/.mat/.elp/.sfp uzantılı dosya adları, tarih
   (YYYY-AA-GG, GG-AA-YYYY) ve saat (SS:DD[:SS]) kalıpları ile kişinin kendi kimlik numarası (önünde "sub-", arkasında grup eki olabilir) çıkarıldı.
5. Z1 betimsel ekleri (beş süreyle SVM; altı değişken ve beş süreyle LR): sg–cg satırlarında hedef sg2 de skorlandı; T̄ tablo 1'de betimsel olarak verildi.
   Örüntü 1 içindeki betimsel eklerde Y1a'nın kayıtlı dış kat üyelikleri Örüntü 1 kişilerine kısıtlandı; iç katlar kısıtlanmış eğitim kişilerinden
   StratifiedKFold(5, shuffle, M7.SEED + r + 17·f) ile kuruldu.
6. Kişi sıraları: her analizde kaynak kişileri alfabetik. Z3b hedef sırası: önce sg2 (alfabetik), sonra erken kontroller (alfabetik).
   Z2c çekilişleri 66 kontrolün, Z6 çekilişleri 45 sg'nin alfabetik sırasındaki indekslerdir.
7. Z0b permütasyonunda T̄ istatistiği Y'deki gibi: karıştırılmış etiketle eğitilen modelin skorlarıyla, gerçek etiketi cg olan held-out kişiler ile bütün sg2.
8. Z5b'de yanlış sınıflanan kişi sayısının GA'sı aynı bootstrap çekimleriyle ağırlıklı sayımdır. Z5a'da yalnız sg2 çıkarıldığında S̄ değişmez
   (en küçük ve en büyük aynı).
9. Z5c hedef GD'si: TP = duyarlılık × 24, FN = 24 − TP, TN = özgüllük × 66, FP = 66 − TN (bootstrap'ta 24 ve 66 yerine ağırlık toplamları; ikisi eşittir).
   Rastgele atama değeri beklenen sayılardan (TP = FN = 45/2, TN = FP = 66/2) hesaplandı; F1 bu sayılardan.
10. Sıfır dağılımı özetinde "%95": tek yönlü %95'lik (Y raporlarındaki gibi); ek olarak %2,5 ve %97,5 de verildi.
11. Z3b ortak bootstrap'ında dört AUC'den biri hesaplanamadığı için o yinelemede dışarıda kalan kat sayısı raporda yazılıdır.
12. "Z betikleri" commit'inden (2f09d6c) sonraki kod değişiklikleri: Z_rapor'da alt örneklem özetinde 20 tekrarı tamamlanmamış çekilişler atlanır
    (son raporda çekiliş sayısı 100 değilse betik durur); Z_zamanlama'da kimlik arındırma kuralı ve çıktı adı (madde 13); Z_calistir ve Z_rapor'da Z1 dosya yolları
    v2'ye ve ara rapor adı v2'ye çevrildi.
13. Z1 başlık dökümünde ilk çalıştırmadaki kimlik arındırma kuralı, sub-2022cg'nin numarasını EEGLAB sürüm dizesindeki "2022.0" içinde de buldu ve bu kişide
    yapay bir ikinci geçmiş metni oluştu (v1: 2 farklı metin). Kural, ondalık sayının parçası olan numarayı kimlik saymayacak biçimde düzeltildi; çıktılar
    yeni adla yazıldı (Z1_zamanlama_v2_2026-12-25_*: 1 farklı metin). history_id dışındaki bütün sütunlar v1 ile aynı, bu yüzden
    v1 kişi dosyasıyla yapılan gerçek ve alt örneklem çalıştırmaları değişmez. Aynı nedenle ara rapor Z_ara_rapor_v2_2026-12-25.md adıyla yeniden yazıldı
    (Z_ara_rapor_v1_2026-12-24.md'de yalnız başlık dökümü farklı).
