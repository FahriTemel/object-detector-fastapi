# Object Detector FastAPI

Google Colab'da PyTorch ile eğitilen modeli FastAPI ve Docker ile sunan servis.
Yüklenen görüntünün sınıfını (`Faces`, `Motorbikes`, `airplanes`) ve olasılığını JSON olarak döndürür.

## Çalıştırma

```bash
git clone https://github.com/FahriTemel/object-detector-fastapi.git
cd object-detector-fastapi
docker-compose up
```

Servis http://localhost:7001 adresinde açılır. Görüntü bu sayfadaki `POST /predict` bölümünden yüklenebilir.

## Kullanım

```bash
curl -F "file=@ucak.jpg" http://localhost:7001/predict
```

```json
{"predicted_label": "airplanes", "probability": 0.9999}
```

## ARM (Apple Silicon) desteği

Kullanılan `python:3.13-slim` imajının ve PyTorch CPU paketlerinin arm64 sürümleri vardır.
Bu yüzden imaj, ARM tabanlı Mac'te ek ayar gerekmeden doğrudan arm64 olarak kurulur.

## Kaynak

Proje yapısı için [img-classifier-fastapi](https://github.com/ashmibanerjee/img-classifier-fastapi) örnek alındı.
