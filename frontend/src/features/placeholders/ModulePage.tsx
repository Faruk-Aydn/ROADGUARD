import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  MapPin,
  Settings,
  Users,
  Wrench,
} from "lucide-react";

import { ModulePlaceholder, type ModulePlaceholderProps } from "../../components/ui/ModulePlaceholder";

export type ModuleKey =
  | "detections"
  | "map"
  | "live-analysis"
  | "maintenance"
  | "reports"
  | "system"
  | "users"
  | "settings";

const MODULE_SPECS: Record<ModuleKey, ModulePlaceholderProps> = {
  detections: {
    title: "Yol Hasarları",
    description: "Tespit edilen çukur ve çatlak kayıtlarının aranması, filtrelenmesi ve incelenmesi",
    plannedPhase: "A6 & A8",
    icon: AlertTriangle,
    requirements: [
      "Hasar türü, öncelik seviyesi, durum ve tarih aralığı filtreleri",
      "Kanıt görseli küçük önizleme ve sayfalama",
      "Hasar Detayı ekranına geçiş ve CSV dışa aktarma",
    ],
  },
  map: {
    title: "Harita",
    description: "GPS koordinatlı hasarların OpenStreetMap üzerinde öncelik renkleriyle gösterimi",
    plannedPhase: "A6 & A9",
    icon: MapPin,
    requirements: [
      "Leaflet + OpenStreetMap katmanı (ODbL atıflı)",
      "Önceliğe göre renkli işaretçiler ve kanıt görselli popup",
      "GPS koordinatı olmayan kayıtlar için ayrı liste (sahte koordinat üretilmez)",
    ],
  },
  "live-analysis": {
    title: "Analizler",
    description: "Kamera, yüklenen video veya açıkça etiketli DEMO video üzerinden gerçek zamanlı analiz",
    plannedPhase: "A4, A5 & A7",
    icon: Activity,
    requirements: [
      "WebSocket üzerinden işlenmiş video karesi ve bounding box akışı",
      "Gerçek ölçülen FPS ve inference latency göstergeleri",
      "Güvenli Başlat / Duraklat / Durdur ve güven eşiği kontrolleri",
    ],
  },
  maintenance: {
    title: "Bakım ve Onarım",
    description: "Bakım planlaması, ekip ataması ve durum geçmişi takibi",
    plannedPhase: "A6 & A8",
    icon: Wrench,
    requirements: [
      "PENDING, PLANNED, COMPLETED, INVALID durum yönetimi",
      "Durum değişikliği ve REVIEW_NOTE inceleme geçmişi",
      "Açıklanabilir karar destek öncelik puanı kırılımı",
    ],
  },
  reports: {
    title: "Raporlar",
    description: "Zaman bazlı hasar trendleri, dağılım grafikleri ve CSV dışa aktarma",
    plannedPhase: "A6 & A9",
    icon: BarChart3,
    requirements: [
      "Tarih aralığına göre hasar türü, öncelik ve bakım tamamlanma istatistikleri",
      "Demo kayıtlarını dahil et/hariç tut filtresi",
      "Karar destek uyarılı CSV dışa aktarma",
    ],
  },
  system: {
    title: "Model Yönetimi",
    description: "YOLO model ağırlıkları, sınıf doğrulaması, donanım metrikleri ve hata kayıtları",
    plannedPhase: "A5, A6 & A9",
    icon: Cpu,
    requirements: [
      "Model yüklenme durumu, SHA256 ve RDD2022 sınıf eşleme tablosu",
      "Ölçülmüş yerel FPS / latency / VRAM değerleri",
      "Sistem hata kayıtları (system_errors) ve kaynak bağlantısı",
    ],
  },
  users: {
    title: "Kullanıcı Yönetimi",
    description: "Sistem yöneticisi ve saha operatörü hesaplarının yönetimi (yalnızca ADMIN)",
    plannedPhase: "A6 & A9",
    icon: Users,
    requirements: [
      "ADMIN / OPERATOR rol atama ve aktiflik durumu kontrolü",
      "Güvenli parola sıfırlama ve hesap oluşturma",
    ],
  },
  settings: {
    title: "Sistem Ayarları",
    description: "Model güven eşiği, kanıt saklama ve merkezi yapılandırma ayarları (yalnızca ADMIN)",
    plannedPhase: "A6 & A9",
    icon: Settings,
    requirements: [
      "Backend app_settings tablosunda saklanan gerçek ayarlar",
      "Varsayılan güven eşiği ve kanıt saklama politikası",
    ],
  },
};

export function ModulePage({ moduleKey }: { moduleKey: ModuleKey }) {
  return <ModulePlaceholder {...MODULE_SPECS[moduleKey]} />;
}
