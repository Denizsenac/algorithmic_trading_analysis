# 60 hisselik walk-forward benchmark sonucu

## Deney

- Fiyat verisi beş yıla yakın geçmişten alındı. İlk 252 işlem günü başlangıç eğitimi olarak ayrıldı; sonraki tarihlerde model geçmiş veriyle tekrar eğitilip 1 ve 5 seans sonrasının yönünü tahmin etti.
- 30 BIST ve 30 ABD sembolü hedeflendi. Beş yıllık fiyat geçmişi olmayan ARM, ASTOR.IS ve CEG dışarıda kaldı. Sonuçta 29 BIST ve 28 ABD ticker'ı, toplam 57 ticker test edildi.
- Ridge değil; bu yön testinde Logistic Regression, Random Forest, XGBoost, uyarlamalı XGBoost eşiği ve iki basit baseline karşılaştırıldı.
- `price_only` ve `price_plus_events` aynı tahmin tarihlerinde eşleştirildi. 718.056 fold tahmininde eşleşmeyen satır ve yinelenen satır sayısı sıfır. Hedef tarihler tahmin tarihinden sonra; eğitim etiket kesim tarihi tahmin tarihini aşmıyor.
- Zamanlama denetimi hedef ve eğitim etiketleri için temiz. Ancak geçmiş haber başlıkları sonradan güncel LLM ile sınıflandırıldı; `available_at` geçmiş haberlerde yayın zamanı varsayılıyor. Modelin olay yönü/şiddeti etiketlerini o tarihte gerçekten üretmiş olacağını kanıtlayamayız. Bu yüzden haberli kol keşif amaçlıdır; gerçek zamanlı performans kanıtı sayılmamalı.

## XGBoost ve haber değişkenleri

Balanced accuracy, yukarı ve aşağı yönleri dengeli ölçer. Haberli ve habersiz XGBoost farkı aşağıdaki gibidir; fark yüzde puandır.

| Piyasa | Ufuk | Fiyat-only BA | Fiyat + haber BA | Fark |
|---|---:|---:|---:|---:|
| BIST | 1 seans | 51,10% | 50,49% | -0,62 |
| BIST | 5 seans | 49,06% | 48,71% | -0,36 |
| ABD | 1 seans | 49,96% | 49,97% | +0,00 |
| ABD | 5 seans | 49,82% | 48,26% | -1,56 |

Başlıklarının en az %95'i sınıflanmış 43 ticker'lık altkümede de XGBoost için haber etkisi kararlı bir kazanç göstermedi: BIST 1 seansta -0,66 puan, BIST 5 seansta -0,02 puan, ABD 1 seansta +0,40 puan ve ABD 5 seansta -1,06 puan.

## Ne anlama geliyor?

- Bu deneyde %70 yön başarısı görülmedi. Genel sonuçlar yazı-tura çevresinde; mevcut göstergeler ve eklenen olay özellikleri tutarlı bir tahmin avantajı sağlamıyor.
- Fiyat-only modeller arasında en yüksek dengeli başarı BIST 1 seansta XGBoost ile %51,10; BIST 5 seansta Logistic Regression ile %50,29; ABD 1 seansta uyarlamalı eşikle %50,24 oldu. ABD 5 seansta modeller baselinesi geçemedi.
- Haber özellikleri BIST'te dört ana XGBoost karşılaştırmasının üçünde başarıyı düşürdü; ABD 5 seansta düşüş belirgin. Haberli model şu an “daha doğru” kabul edilemez.

## Veri kapsamı

- `news_events.csv` içinde 60 sembole ait 28.141 başlık var: 19.696'sı sınıflanmış, 8.445'i bekliyor. Sınıflama oranı yaklaşık %70.
- 3.667 aylık Google News RSS penceresinin 720'si 20 sonuç sınırına ulaştı; 6 pencere eksik kapsama işaretli. Arşiv bu yüzden eksiksiz haber geçmişi sayılmaz.
- %95 ve üzeri sınıflanmış başlık oranına sahip test ticker'ı 43: 28 BIST, 15 ABD. Haber altkümesi sonucu bu kapsama göre ayrıca raporlandı.

## Sonraki iyileştirme

Önce bekleyen 8.445 başlığın Gemini sınıflamasını küçük batch'lerle tamamlayıp aynı haber ablation testini yeniden çalıştırmak gerekir. Daha güçlü bir haber testi için sınıflandırıcıyı geçmiş bilgiyi kullanamayacak biçimde yalnızca başlık metniyle ve zaman sıralı bir doğrulama protokolüyle sabitlemek gerekir. Ardından parametre aramasını yalnızca her walk-forward katının eğitim geçmişinde yapmak ve yeni, ayrı bir dönem üzerinde doğrulamak gerekir. Bu sonuçlar daha yüksek doğruluğu garanti etmez; ancak hangi değişkenin gerçekten genellendiğini daha temiz ölçer.

## Çıktılar

- `results/direction_news_60/direction_news_60_summary.csv`: piyasa, ufuk, model ve özellik seti bazlı özet.
- `results/direction_news_60/direction_news_60_feature_delta.csv`: haberli-habersiz metrik farkları.
- `results/direction_news_60/direction_news_60_news_coverage_summary.csv`: en az %95 sınıflama kapsamındaki ticker özeti.
- `results/direction_news_60/direction_news_60_ticker_summary.csv`: ticker bazlı metrikler.
- `results/direction_news_60/direction_news_60_ticker_coverage.csv`: ticker başına başlık ve RSS kapsamı.
- `direction_news_60_oof.csv`: her walk-forward tahmin satırı. 80 MB olduğu için yerel çalışma alanında tutuluyor; küçük özet dosyaları raporla birlikte sürümlenebilir.
