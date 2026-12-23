from torch.nn import Module


# detector.pth modeli bu sınıf adıyla kaydettiği için
# dosyanın ve sınıfın adı eğitimdekiyle aynı olmalı.
# Katmanlar (baseModel, classifier) dosyanın içinden gelir.
class ObjectDetector(Module):
    def forward(self, x):
        features = self.baseModel(x)
        return self.classifier(features)
